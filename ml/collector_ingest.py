"""Ingest error reports from the collector flavor (spec 6.2.7) into ml/data/collector/.

Two sources are supported:
1. Local ZIP shared from a friend's phone (`reports-<install>-<stamp>.zip`):
       python ml/collector_ingest.py path/to/reports-ab12cd34-20261210-1830.zip --friend dani --split test
2. Private Supabase Storage bucket `collector-reports` (user 17 Dec 2026):
       python ml/collector_ingest.py --pull [--default-split train] [--keep-remote]
   Reads SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY from the environment or `ml/out/supabase_collector.env`
   (gitignored). Downloads `<install>/<id>.json` (+ `.jpg`), maps `<install>` -> friend via
   `ml/data/collector/installs.json`, and deletes pulled objects from Supabase unless `--keep-remote` is set.
   Optional: rename/assign an install id before pulling:
       python ml/collector_ingest.py --map-install ab12cd34=dani --split test

Each friend's reports stay in one split (train OR test, never both; spec 6.2.5) recorded in
`ml/data/collector/splits.json`. The developer's own install (`dev_1648e67e`) is TEST since 19 Dec 2026 (user): its
FP reports are part of the locked test set (`ml/locked_test.py`); none of them was ever trained on. `ml/data/` is gitignored; nothing here enters git.
"""
import argparse
import collections
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

# COLLECTOR_ROOT overrides the folder (tests).
ROOT = pathlib.Path(os.environ.get("COLLECTOR_ROOT") or pathlib.Path(__file__).resolve().parent / "data" / "collector")
ROUTINE_ROOT = pathlib.Path(os.environ.get("ROUTINE_ROOT") or pathlib.Path(__file__).resolve().parent / "data" / "routine_screens")
SPLITS = ROOT / "splits.json"
INSTALLS = ROOT / "installs.json"
ENV_FILE = pathlib.Path(__file__).resolve().parent / "out" / "supabase_collector.env"
BUCKET = "collector-reports"
ROUTINE_BUCKET = "routine-screens"


def _load_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_json(path: pathlib.Path, data: dict) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def load_splits() -> dict:
    return _load_json(SPLITS)


def load_installs() -> dict:
    return _load_json(INSTALLS)


def _ensure_friend_split(splits: dict, friend: str, split: str | None) -> None:
    if friend not in splits:
        if split is None:
            sys.exit(f"new friend '{friend}': pass --split train or --split test (a friend's reports stay in one split)")
        splits[friend] = split
    elif split is not None and split != splits[friend]:
        sys.exit(f"'{friend}' is already in '{splits[friend]}'; a friend never moves between splits")


def _load_have_ids(out: pathlib.Path) -> set[str]:
    index = out / "index.jsonl"
    if not index.exists():
        return set()
    return {json.loads(l)["id"] for l in index.read_text(encoding="utf-8").splitlines() if l.strip()}


def nude_suspect(rec: dict) -> bool:
    """The rule the phone used until 23 Dec 2026 to drop the image: category nude, or nude score at the gate."""
    return rec.get("category") == "nude" or (rec.get("scores") or {}).get("nude", 0.0) >= rec.get("nude_gate", 0.3)


_GATE = None


def child_gate(data: bytes) -> bool:
    """True if a suspected-nude crop may be kept. Same prompts and strict threshold as v4_prep / phone_train_prep
    (SigLIP child > 0.05 and not clearly without people = drop). Any failure raises, so nothing is saved."""
    global _GATE
    import io
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    if _GATE is None:
        name = "google/siglip-base-patch16-224"
        _GATE = AutoModel.from_pretrained(name, use_safetensors=True).eval(), AutoProcessor.from_pretrained(name)
    model, proc = _GATE
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.no_grad():
        out = model(**proc(text=prompts, images=[Image.open(io.BytesIO(data)).convert("RGB")], padding="max_length",
                           max_length=64, return_tensors="pt"))
    child, _, nobody = out.logits_per_image[0].softmax(0).tolist()
    return not (child > 0.05 and nobody < 0.5)


def dev_saw_no_person(friend: str, rec: dict) -> bool:
    """The developer looked at the crop and reported it as "covered, but nobody is in it" (user, 23 Dec 2026): the child
    gate is skipped, because it drops harmless crops (pencil sketches scored child 0.53). Developer installs only."""
    return friend.startswith("dev_") and rec.get("kind") == "fp" and rec.get("category") == "no_person"


def _store_image(out: pathlib.Path, friend: str, rec: dict, data: bytes) -> None:
    """Write one report crop and set rec["path"]. Suspected nudity (user, 23 Dec 2026) passes the child gate BEFORE it
    touches the disk (one exception: `dev_saw_no_person`) and goes to `nude_suspect/`: PC only, never Gemini/Kaggle/Modal."""
    rec["path"] = None
    sub = ""
    if nude_suspect(rec):
        rec["nude_suspect"] = True
        if dev_saw_no_person(friend, rec):
            rec["child_gate"] = "skipped_no_person"
        else:
            rec["child_gate"] = "passed" if child_gate(data) else "dropped"
        if rec["child_gate"] == "dropped":
            return
        sub = "nude_suspect/"
        (out / sub).mkdir(parents=True, exist_ok=True)
    name = f"{sub}{rec['id']}.jpg"
    (out / name).write_bytes(data)
    rec["path"] = f"collector/{friend}/{name}"


def _append_records(out: pathlib.Path, added: list[dict]) -> None:
    if not added:
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / "index.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        for rec in added:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def ingest(zip_path: pathlib.Path, friend: str, split: str | None) -> None:
    splits = load_splits()
    _ensure_friend_split(splits, friend, split)
    out = ROOT / friend
    out.mkdir(parents=True, exist_ok=True)
    have = _load_have_ids(out)
    added = []
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        for name in sorted(names):
            if not name.endswith(".json") or "/" in name or "\\" in name:
                continue
            rec = json.loads(z.read(name))
            rid = rec.get("id", "")
            if not rid or rid in have or rid != name[:-5]:
                continue
            jpg = rid + ".jpg"
            if rec.get("image") and jpg in names:
                _store_image(out, friend, rec, z.read(jpg))
            else:
                rec["path"] = None
            rec["friend"] = friend
            added.append(rec)
            have.add(rid)
    _append_records(out, added)
    _save_json(SPLITS, splits)
    print(f"{friend} ({splits[friend]}): {len(added)} new reports from {zip_path.name}")
    summary()


def _load_supabase_creds() -> tuple[str, str]:
    env = dict(os.environ)
    if ENV_FILE.exists():
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    url = env.get("SUPABASE_URL", "").rstrip("/")
    key = env.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not url or not key:
        sys.exit(
            f"Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY. Set them in env or in {ENV_FILE}."
        )
    return url, key


class StorageClient:
    """Minimal stdlib client for Supabase Storage REST API (service_role)."""

    def __init__(self, base_url: str, service_key: str, bucket: str = BUCKET):
        self.base = f"{base_url}/storage/v1/object"
        self.bucket = bucket
        self.headers = {
            "Authorization": f"Bearer {service_key}",
            "apikey": service_key,
        }

    def list_objects(self, prefix: str = "", page: int = 1000) -> list[dict]:
        # Paged: one call returns at most `page` entries, and with --keep-remote nothing is deleted, so without
        # paging everything past the first 1000 objects (500 screens) would never be pulled (fixed 19 Dec 2026).
        out: list[dict] = []
        while True:
            body = json.dumps({"prefix": prefix, "limit": page, "offset": len(out),
                               "sortBy": {"column": "name", "order": "asc"}}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base}/list/{self.bucket}",
                data=body,
                headers={**self.headers, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                got = json.loads(resp.read().decode("utf-8"))
            out += got
            if len(got) < page:
                return out

    def download(self, obj_path: str) -> bytes:
        quoted = urllib.parse.quote(obj_path, safe="/")
        req = urllib.request.Request(f"{self.base}/{self.bucket}/{quoted}", headers=self.headers, method="GET")
        for attempt in range(4):  # the server drops a connection now and then (23 Dec 2026)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return resp.read()
            except urllib.error.HTTPError:
                raise
            except OSError:  # URLError, reset connection, timeout
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    def delete(self, paths: list[str]) -> None:
        if not paths:
            return
        body = json.dumps({"prefixes": paths}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/{self.bucket}",
            data=body,
            headers={**self.headers, "Content-Type": "application/json"},
            method="DELETE",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()


def pull_from_supabase(default_split: str, keep_remote: bool, client: StorageClient | None = None) -> int:
    if client is None:
        url, key = _load_supabase_creds()
        client = StorageClient(url, key)

    splits = load_splits()
    installs = load_installs()
    top = client.list_objects("")
    # In Supabase Storage list API, folder entries have id == None.
    folders = sorted(e["name"] for e in top if e.get("id") is None and e.get("name"))
    total_added = 0

    for install in folders:
        friend = installs.get(install)
        if not friend:
            friend = f"dev_{install}"
            installs[install] = friend
        _ensure_friend_split(splits, friend, None if friend in splits else default_split)

        out = ROOT / friend
        out.mkdir(parents=True, exist_ok=True)
        # Reports already copied into a test folder (e.g. dev_fp_test, kept on Supabase with --keep-remote) must
        # never land in a train folder too: treat them as already pulled.
        have = _load_have_ids(out).union(*(_load_have_ids(ROOT / f) for f, s in splits.items() if s == "test" and f != friend))

        entries = client.list_objects(f"{install}/")
        names = {e["name"] for e in entries if e.get("id") is not None and e.get("name")}
        added = []
        to_delete: list[str] = []

        for name in sorted(names):
            if not name.endswith(".json"):
                continue
            rid = name[:-5]
            json_remote = f"{install}/{name}"
            jpg_name = f"{rid}.jpg"
            jpg_remote = f"{install}/{jpg_name}"
            if rid in have:
                to_delete.append(json_remote)
                if jpg_name in names:
                    to_delete.append(jpg_remote)
                continue
            rec = json.loads(client.download(json_remote).decode("utf-8"))
            if rec.get("id") != rid:
                continue
            if rec.get("image") and jpg_name in names:
                _store_image(out, friend, rec, client.download(jpg_remote))
                to_delete.append(jpg_remote)
            else:
                rec["path"] = None
            rec["friend"] = friend
            added.append(rec)
            have.add(rid)
            to_delete.append(json_remote)

        _append_records(out, added)
        if not keep_remote and to_delete:
            # Delete in chunks of 100.
            for i in range(0, len(to_delete), 100):
                client.delete(to_delete[i : i + 100])
        total_added += len(added)
        if added or to_delete:
            action = "kept remote" if keep_remote else f"deleted {len(to_delete)} remote files"
            print(f"{friend} ({splits[friend]}, install={install}): +{len(added)} new ({action})")

    _save_json(INSTALLS, installs)
    _save_json(SPLITS, splits)
    if total_added == 0:
        print("No new reports in Supabase.")
    summary()
    return total_added


def pull_routine_from_supabase(keep_remote: bool, client: StorageClient | None = None) -> int:
    if client is None:
        url, key = _load_supabase_creds()
        client = StorageClient(url, key, bucket=ROUTINE_BUCKET)

    top = client.list_objects("")
    folders = sorted(e["name"] for e in top if e.get("id") is None and e.get("name"))
    total_added = 0

    for install in folders:
        out = ROUTINE_ROOT / install
        out.mkdir(parents=True, exist_ok=True)
        have = _load_have_ids(out)

        entries = client.list_objects(f"{install}/")
        names = {e["name"] for e in entries if e.get("id") is not None and e.get("name")}
        added = []
        saved = 0
        to_delete: list[str] = []

        for name in sorted(names):
            if not name.endswith(".json"):
                continue
            rid = name[:-5]
            json_remote = f"{install}/{name}"
            jpg_name = f"{rid}.jpg"
            jpg_remote = f"{install}/{jpg_name}"
            if rid in have:
                to_delete.append(json_remote)
                if jpg_name in names:
                    to_delete.append(jpg_remote)
                continue
            rec = json.loads(client.download(json_remote).decode("utf-8"))
            if rec.get("id") != rid:
                continue
            # Since 19 Dec 2026 the phone also uploads screens with suspected nudity (user). They go to a
            # separate local folder: never to Gemini/Kaggle/Modal, and the child gate runs before anyone views them.
            gate = rec.get("nude_gate", 1.0)
            suspect = any((r.get("scores") or {}).get("nude", 0.0) >= gate for r in rec.get("regions", []))
            rec["nude_suspect"] = suspect
            if jpg_name in names:
                sub = "nude_suspect/" if suspect else ""
                (out / sub).mkdir(parents=True, exist_ok=True)
                (out / sub / jpg_name).write_bytes(client.download(jpg_remote))
                rec["path"] = f"routine_screens/{install}/{sub}{jpg_name}"
                to_delete.append(jpg_remote)
            else:
                rec["path"] = None
            added.append(rec)
            have.add(rid)
            to_delete.append(json_remote)
            if len(added) - saved >= 20:  # keep what is already here if the connection breaks later
                _append_records(out, added[saved:])
                saved = len(added)

        _append_records(out, added[saved:])
        if not keep_remote and to_delete:
            for i in range(0, len(to_delete), 100):
                client.delete(to_delete[i : i + 100])
        total_added += len(added)
        if added or to_delete:
            action = "kept remote" if keep_remote else f"deleted {len(to_delete)} remote files"
            print(f"routine/{install}: +{len(added)} new screens ({action})")

    if total_added == 0:
        print("No new routine screens in Supabase.")
    return total_added


def summary() -> None:
    splits = load_splits()
    for friend_dir in sorted(p for p in ROOT.glob("*") if p.is_dir()):
        rows = [json.loads(l) for l in (friend_dir / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] \
            if (friend_dir / "index.jsonl").exists() else []
        by = collections.Counter((r["kind"], r["category"]) for r in rows)
        imgs = sum(1 for r in rows if r.get("path"))
        apps = collections.Counter(r["pkg"] for r in rows).most_common(5)
        print(f"\n{friend_dir.name} [{splits.get(friend_dir.name, '?')}]: {len(rows)} reports, {imgs} with image")
        for (kind, cat), n in sorted(by.items()):
            print(f"  {kind:2} {cat:12} {n}")
        if apps:
            print("  apps: " + ", ".join(f"{p} {n}" for p, n in apps))


def _check_friend_name(name: str) -> None:
    if not name or not name.isascii() or not name.replace("_", "").replace("-", "").isalnum():
        sys.exit("--friend: a short ascii name (letters, digits, - or _)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", nargs="?", type=pathlib.Path)
    ap.add_argument("--friend", help="short ascii name for this friend's folder")
    ap.add_argument("--split", choices=["train", "test"], help="required the first time a friend is ingested")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--pull", action="store_true", help="pull queued FP/FN reports from Supabase Storage bucket")
    ap.add_argument("--pull-routine", action="store_true", help="pull routine full-screen captures from routine-screens bucket")
    ap.add_argument("--default-split", choices=["train", "test"], default="train",
                    help="split assigned to newly seen install ids during --pull (default: train)")
    ap.add_argument("--keep-remote", action="store_true", help="do not delete objects from Supabase after --pull")
    ap.add_argument("--map-install", help="bind an install id to a friend name, e.g. ab12cd34=dani")
    a = ap.parse_args()

    if a.map_install:
        if "=" not in a.map_install:
            sys.exit("--map-install expects <install_id>=<friend>, e.g. ab12cd34=dani")
        inst, friend = a.map_install.split("=", 1)
        _check_friend_name(friend)
        installs = load_installs()
        installs[inst.strip()] = friend
        _save_json(INSTALLS, installs)
        if a.split:
            splits = load_splits()
            _ensure_friend_split(splits, friend, a.split)
            _save_json(SPLITS, splits)
        print(f"mapped install {inst.strip()} -> {friend}" + (f" ({a.split})" if a.split else ""))
        if not a.pull and not a.pull_routine:
            return

    if a.pull or a.pull_routine:
        if a.pull:
            pull_from_supabase(a.default_split, a.keep_remote)
        if a.pull_routine:
            pull_routine_from_supabase(a.keep_remote)
        return

    if a.summary or a.zip is None:
        return summary()

    _check_friend_name(a.friend or "")
    ingest(a.zip, a.friend, a.split)


if __name__ == "__main__":
    main()
