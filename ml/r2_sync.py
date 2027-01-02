"""Syncs public ML datasets and test sets to/from Cloudflare R2 (centralized cloud storage).

Reads credentials from ~/.config/r2/env (KEY=VALUE lines, NEVER committed to git, NEVER printed):
    R2_ENDPOINT=https://<account_id>.r2.cloudflarestorage.com
    R2_BUCKET=<bucket_name>
    R2_ACCESS_KEY_ID=<key_id>
    R2_SECRET_ACCESS_KEY=<secret>

Only public/sanitized datasets may be uploaded (NEVER private chats, friends' collector data,
or unscreened images). Every file is checked by size before uploading (skips unchanged files).

Usage:
    ml/.venv/Scripts/python -I ml/r2_sync.py push ml/data/stress_test stress_test
    ml/.venv/Scripts/python -I ml/r2_sync.py push ml/data/hf_nsfw_xl hf_nsfw_xl
    ml/.venv/Scripts/python -I ml/r2_sync.py pull stress_test ml/data/stress_test
    ml/.venv/Scripts/python -I ml/r2_sync.py ls [prefix]
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

CFG_PATH = os.path.expanduser("~/.config/r2/env")
FORBIDDEN_FRAGMENTS = ("collector", "routine_screens", "nude_suspect", "tools/build", "tools\\build")


def load_cfg():
    cfg = {}
    if os.path.exists(CFG_PATH):
        for line in open(CFG_PATH, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
        if os.environ.get(k):
            cfg[k] = os.environ[k]
    missing = [k for k in ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY") if not cfg.get(k)]
    if missing:
        sys.exit(
            f"Missing R2 config keys ({', '.join(missing)}). "
            f"Create {CFG_PATH} with R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY."
        )
    return cfg


def client(cfg):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=cfg["R2_ENDPOINT"],
        aws_access_key_id=cfg["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=cfg["R2_SECRET_ACCESS_KEY"],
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
    for root, _, files in os.walk(local_dir):
        for fn in files:
            lp = os.path.join(root, fn)
            rel = os.path.relpath(lp, local_dir).replace("\\", "/")
            key = f"{prefix}/{rel}" if prefix else rel
            sz = os.path.getsize(lp)
            if existing.get(key) == sz:
                skipped += 1
                continue
            todo.append((lp, key, sz))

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
    p2 = sub.add_parser("pull")
    p2.add_argument("remote_prefix")
    p2.add_argument("local_dir")
    p2.add_argument("--workers", type=int, default=8)
    p3 = sub.add_parser("ls")
    p3.add_argument("prefix", nargs="?", default="")
    a = ap.parse_args()
    if a.cmd == "push":
        cmd_push(a.local_dir, a.remote_prefix, a.workers, a.allow_private)
    elif a.cmd == "pull":
        cmd_pull(a.remote_prefix, a.local_dir, a.workers)
    else:
        cmd_ls(a.prefix)


if __name__ == "__main__":
    main()
