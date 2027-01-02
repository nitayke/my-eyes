"""Syncs public ML datasets and test sets to/from Cloudflare R2 (centralized cloud storage).

Reads credentials from ~/.config/r2/env, or from .env.r2 in the repo root (gitignored), KEY=VALUE lines,
NEVER committed to git, NEVER printed:
    R2_ENDPOINT=https://<account_id>.r2.cloudflarestorage.com
    R2_BUCKET=<bucket_name>
    R2_ACCESS_KEY_ID=<key_id>
    R2_SECRET_ACCESS_KEY=<secret>
    R2_SESSION_TOKEN=<token>      (only for temporary keys, which last 7 days at most)
    R2_EXPIRES=2027-01-09T15:00:00Z   (only for temporary keys)

Only public/sanitized datasets may be uploaded (NEVER private chats, friends' collector data,
or unscreened images: folders named "pending" are always skipped).
A test set goes up with push-list, which takes only the files its manifest names. Files of the same size are skipped.

Usage:
    ml/.venv/Scripts/python -I ml/r2_sync.py push ml/data/hf_nsfw_xl/train hf_nsfw_xl/train
    ml/.venv/Scripts/python -I ml/r2_sync.py push-list ml/locked_stress_v2.jsonl stress_v2
    ml/.venv/Scripts/python -I ml/r2_sync.py pull stress_v2 ml/data
    ml/.venv/Scripts/python -I ml/r2_sync.py ls [prefix]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATHS = (os.path.expanduser("~/.config/r2/env"), os.path.join(REPO, ".env.r2"))
KEYS = ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
SKIP_DIRS = {"pending"}  # fetched but not through the child gate yet
FORBIDDEN_FRAGMENTS = ("collector", "routine_screens", "nude_suspect", "tools/build", "tools\\build")


def load_cfg():
    cfg = {}
    path = next((p for p in CFG_PATHS if os.path.exists(p)), None)
    if path:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    for k in KEYS + ("R2_SESSION_TOKEN", "R2_EXPIRES"):
        if os.environ.get(k):
            cfg[k] = os.environ[k]
    missing = [k for k in KEYS if not cfg.get(k)]
    if missing:
        sys.exit(f"Missing R2 config keys ({', '.join(missing)}). Create {' or '.join(CFG_PATHS)} with {', '.join(KEYS)}.")
    exp = cfg.get("R2_EXPIRES")
    if exp and datetime.fromisoformat(exp.replace("Z", "+00:00")) <= datetime.now(timezone.utc):
        sys.exit(f"The temporary R2 key in {path} expired at {exp}. Ask the user for a new one.")
    return cfg


def client(cfg):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=cfg["R2_ENDPOINT"],
        aws_access_key_id=cfg["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=cfg["R2_SECRET_ACCESS_KEY"],
        aws_session_token=cfg.get("R2_SESSION_TOKEN"),
        region_name="auto",
        config=Config(signature_version="s3v4", retries={"max_attempts": 4}),
    )


def list_remote(s3, bucket, prefix):
    existing = {}
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            existing[obj["Key"]] = obj["Size"]
    return existing


def cmd_push(local_dir, remote_prefix, workers=8, allow_private=False):
    norm = local_dir.replace("\\", "/")
    if not allow_private and any(f in norm for f in FORBIDDEN_FRAGMENTS):
        sys.exit(f"Refusing to upload private/PC-only path ({local_dir}) without --allow-private.")
    if not os.path.isdir(local_dir):
        sys.exit(f"Local directory not found: {local_dir}")

    cfg = load_cfg()
    s3 = client(cfg)
    bucket = cfg["R2_BUCKET"]
    prefix = remote_prefix.strip("/")
    existing = list_remote(s3, bucket, prefix + "/" if prefix else "")

    todo = []
    skipped = 0
    for root, dirs, files in os.walk(local_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in files:
            lp = os.path.join(root, fn)
            rel = os.path.relpath(lp, local_dir).replace("\\", "/")
            key = f"{prefix}/{rel}" if prefix else rel
            sz = os.path.getsize(lp)
            if existing.get(key) == sz:
                skipped += 1
                continue
            todo.append((lp, key, sz))

    upload(s3, bucket, prefix, todo, skipped, workers)


def cmd_push_list(manifest, remote_prefix, workers=8):
    """Uploads exactly the files that a manifest's rows name (key = prefix + path under ml/data/) and the manifest.

    Rows outside ml/data/ are left out: those are regions of the user's phone, which stay on the PC.
    """
    rows = [json.loads(line) for line in open(manifest, encoding="utf-8") if line.strip()]
    paths = sorted({r["path"].replace("\\", "/") for r in rows})
    public = [p for p in paths if p.startswith("ml/data/") and ".." not in p and not any(f in p for f in FORBIDDEN_FRAGMENTS)]
    missing = [p for p in public if not os.path.isfile(os.path.join(REPO, p))]
    if missing:
        sys.exit(f"{len(missing)} files of {manifest} are not here, first: {missing[0]}")
    print(f"{len(public)} public files, {len(paths) - len(public)} PC-only files left out", flush=True)

    cfg = load_cfg()
    s3 = client(cfg)
    bucket = cfg["R2_BUCKET"]
    prefix = remote_prefix.strip("/")
    existing = list_remote(s3, bucket, prefix + "/")
    files = [(os.path.join(REPO, p), f"{prefix}/{p[len('ml/data/'):]}") for p in public]
    files.append((manifest, f"{prefix}/{os.path.basename(manifest)}"))
    sized = [(lp, key, os.path.getsize(lp)) for lp, key in files]
    todo = [t for t in sized if existing.get(t[1]) != t[2]]
    upload(s3, bucket, prefix, todo, len(sized) - len(todo), workers)


def upload(s3, bucket, prefix, todo, skipped, workers):
    print(f"R2 push -> s3://{bucket}/{prefix}/ | {len(todo)} to upload, {skipped} already up-to-date", flush=True)
    if not todo:
        return

    uploaded = [0]

    def one(item):
        lp, key, _ = item
        s3.upload_file(lp, bucket, key)
        uploaded[0] += 1
        if uploaded[0] % 100 == 0 or uploaded[0] == len(todo):
            print(f"  uploaded {uploaded[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    print(f"Done: uploaded {uploaded[0]} files to s3://{bucket}/{prefix}/")


def cmd_pull(remote_prefix, local_dir, workers=8):
    cfg = load_cfg()
    s3 = client(cfg)
    bucket = cfg["R2_BUCKET"]
    prefix = remote_prefix.strip("/")
    remote = list_remote(s3, bucket, prefix + "/" if prefix else "")

    todo = []
    skipped = 0
    for key, sz in remote.items():
        rel = key[len(prefix) + 1 :] if prefix and key.startswith(prefix + "/") else key
        lp = os.path.join(local_dir, rel)
        if os.path.exists(lp) and os.path.getsize(lp) == sz:
            skipped += 1
            continue
        todo.append((key, lp))

    print(f"R2 pull <- s3://{bucket}/{prefix}/ | {len(todo)} to download, {skipped} already present", flush=True)
    if not todo:
        return

    done = [0]

    def one(item):
        key, lp = item
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        s3.download_file(bucket, key, lp)
        done[0] += 1
        if done[0] % 100 == 0 or done[0] == len(todo):
            print(f"  downloaded {done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    print(f"Done: downloaded {done[0]} files into {local_dir}")


def cmd_ls(prefix):
    cfg = load_cfg()
    s3 = client(cfg)
    bucket = cfg["R2_BUCKET"]
    objs = list_remote(s3, bucket, prefix.strip("/"))
    total_mb = sum(objs.values()) / 1e6
    print(f"s3://{bucket}/{prefix}: {len(objs)} objects ({total_mb:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("push")
    p1.add_argument("local_dir")
    p1.add_argument("remote_prefix")
    p1.add_argument("--workers", type=int, default=8)
    p1.add_argument("--allow-private", action="store_true")
    p4 = sub.add_parser("push-list")
    p4.add_argument("manifest")
    p4.add_argument("remote_prefix")
    p4.add_argument("--workers", type=int, default=8)
    p2 = sub.add_parser("pull")
    p2.add_argument("remote_prefix")
    p2.add_argument("local_dir")
    p2.add_argument("--workers", type=int, default=8)
    p3 = sub.add_parser("ls")
    p3.add_argument("prefix", nargs="?", default="")
    a = ap.parse_args()
    if a.cmd == "push":
        cmd_push(a.local_dir, a.remote_prefix, a.workers, a.allow_private)
    elif a.cmd == "push-list":
        cmd_push_list(a.manifest, a.remote_prefix, a.workers)
    elif a.cmd == "pull":
        cmd_pull(a.remote_prefix, a.local_dir, a.workers)
    else:
        cmd_ls(a.prefix)


if __name__ == "__main__":
    main()
