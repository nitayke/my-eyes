"""Gemini Batch API labeling (half price, results within ~24 h) with the visible-skin prompt v2.

Same prompt, schema and output format as ml/label_gemini.py (labels_gemini_v2.jsonl in the image
folder's parent), so dataset.build() reads the results unchanged. Public images only, never the
developer's phone crops. The key comes from GEMINI_API_KEY and is sent as a header, never in a URL.

    ml/.venv/Scripts/python -I ml/gemini_batch.py submit ml/data/active4/img --limit 2000 --max-usd 1
    ml/.venv/Scripts/python -I ml/gemini_batch.py status ml/data/active4/img
    ml/.venv/Scripts/python -I ml/gemini_batch.py collect ml/data/active4/img

State (batch names, chunk files) lives in <dir>/../batch_state.json. Images are split into chunks of
CHUNK requests (one JSONL file each, inline base64 images).
"""
import base64
import glob
import hashlib
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_gemini import PROMPTS, derive_v2  # noqa: E402

BASE = "https://generativelanguage.googleapis.com"
MODEL = os.environ.get("BATCH_MODEL", "gemini-3.5-flash-lite")
USD_PER_IMAGE = 0.0004  # measured ~$0.0008 per image at the standard price; batch is 50%
CHUNK = 3000


def key():
    k = os.environ.get("GEMINI_API_KEY")
    if not k:
        sys.exit("GEMINI_API_KEY is not set")
    return k


def req(method, url, body=None, headers=None, raw=False):
    h = {"x-goog-api-key": key()}
    h.update(headers or {})
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    if data is not None and "Content-Type" not in h:
        h["Content-Type"] = "application/json"
    r = urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h, method=method), timeout=600)
    return r if raw else json.load(r)


def upload(path):
    size = os.path.getsize(path)
    r = req("POST", f"{BASE}/upload/v1beta/files", {"file": {"display_name": os.path.basename(path)}},
            {"X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
             "X-Goog-Upload-Header-Content-Length": str(size), "X-Goog-Upload-Header-Content-Type": "application/jsonl"},
            raw=True)
    up = r.headers["X-Goog-Upload-URL"]
    out = req("POST", up, open(path, "rb").read(),
              {"Content-Length": str(size), "X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize",
               "Content-Type": "application/jsonl"})
    return out["file"]["name"]


def state_path(img_dir):
    return os.path.join(os.path.dirname(os.path.abspath(img_dir)), "batch_state.json")


def submit(img_dir, max_usd, limit=0):
    prompt, schema = PROMPTS[2]
    paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    st = json.load(open(state_path(img_dir))) if os.path.exists(state_path(img_dir)) else {"chunks": []}
    sent = {i for c in st["chunks"] for i in c["ids"]}
    out_f = os.path.join(os.path.dirname(os.path.abspath(img_dir)), "labels_gemini_v2.jsonl")
    if os.path.exists(out_f):
        sent |= {json.loads(l)["id"] for l in open(out_f, encoding="utf-8") if "error" not in json.loads(l)}
    todo = [p for p in paths if os.path.splitext(os.path.basename(p))[0] not in sent]
    if limit:  # a round of `limit` images (ids are random hex, so this is a random subset)
        todo = todo[:limit]
    est = len(todo) * USD_PER_IMAGE
    print(f"{len(paths)} images, {len(todo)} to send with {MODEL}; estimated ${est:.2f} (cap ${max_usd})")
    if est > max_usd:
        sys.exit("over the budget cap: send fewer images")
    gen = {"responseMimeType": "application/json", "responseSchema": schema, "temperature": 0,
           "thinkingConfig": {"thinkingLevel": "low"}}
    for k in range(0, len(todo), CHUNK):
        part = todo[k:k + CHUNK]
        jl = os.path.join(os.path.dirname(os.path.abspath(img_dir)), f"batch_in_{len(st['chunks'])}.jsonl")
        ids = []
        with open(jl, "w", encoding="utf-8", newline="\n") as f:
            for p in part:
                i = os.path.splitext(os.path.basename(p))[0]
                ids.append(i)
                f.write(json.dumps({"key": i, "request": {
                    "contents": [{"role": "user", "parts": [
                        {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(open(p, "rb").read()).decode()}},
                        {"text": prompt}]}],
                    "generationConfig": gen}}) + "\n")
        fname = upload(jl)
        b = req("POST", f"{BASE}/v1beta/models/{MODEL}:batchGenerateContent",
                {"batch": {"display_name": os.path.basename(jl), "input_config": {"file_name": fname}}})
        name = b.get("name") or b.get("metadata", {}).get("name")
        st["chunks"].append(dict(batch=name, input_file=fname, ids=ids, model=MODEL, collected=False))
        json.dump(st, open(state_path(img_dir), "w"), indent=1)
        os.remove(jl)  # the uploaded copy is enough; keep the disk free
        print("submitted", name, len(ids), "images", flush=True)


def get_batch(name):
    b = req("GET", f"{BASE}/v1beta/{name}")
    meta = b.get("metadata", b)
    return b, meta.get("state") or b.get("state"), meta


def status(img_dir):
    st = json.load(open(state_path(img_dir)))
    for c in st["chunks"]:
        _, s, meta = get_batch(c["batch"])
        print(c["batch"], s, "collected" if c["collected"] else "", meta.get("batchStats", ""))


def collect(img_dir):
    st = json.load(open(state_path(img_dir)))
    out_f = os.path.join(os.path.dirname(os.path.abspath(img_dir)), "labels_gemini_v2.jsonl")
    tin = tout = n = 0
    for c in st["chunks"]:
        if c["collected"]:
            continue
        b, s, meta = get_batch(c["batch"])
        if "SUCCEEDED" not in str(s):
            print(c["batch"], s, "- not ready")
            continue
        resp = b.get("response") or meta.get("output") or b.get("output") or {}
        rf = resp.get("responsesFile") or (resp.get("output") or {}).get("responsesFile")
        if not rf:
            print("no responsesFile in", json.dumps(b)[:500])
            continue
        lines = req("GET", f"{BASE}/download/v1beta/{rf}:download?alt=media", raw=True).read().decode().splitlines()
        with open(out_f, "a", encoding="utf-8", newline="\n") as f:
            for line in lines:
                r = json.loads(line)
                i = r.get("key")
                res = r.get("response") or {}
                cands = res.get("candidates") or []
                u = res.get("usageMetadata", {})
                tin += u.get("promptTokenCount", 0)
                tout += u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
                if r.get("error"):
                    out = dict(error=str(r["error"])[:300])
                elif not cands or "content" not in cands[0]:
                    reason = (res.get("promptFeedback") or {}).get("blockReason") or (cands[0].get("finishReason") if cands else "empty")
                    out = dict(blocked=str(reason), drop=True)
                else:
                    try:
                        out = json.loads(cands[0]["content"]["parts"][-1]["text"])
                        out["women"], out["men"] = derive_v2(out)
                        out["drop"] = out.get("minor") != "no"
                    except Exception as e:  # noqa: BLE001
                        out = dict(error="parse " + str(e)[:100])
                p = os.path.join(img_dir, f"{i}.jpg")
                sha = hashlib.sha1(open(p, "rb").read()).hexdigest() if os.path.exists(p) else ""
                out.update(id=i, sha1=sha, model=c["model"], prompt_version=2, batch=True)
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                n += 1
        c["collected"] = True
        json.dump(st, open(state_path(img_dir), "w"), indent=1)
    print(f"collected {n} labels; tokens in={tin} out={tout}")


if __name__ == "__main__":
    cmd, d = sys.argv[1], sys.argv[2]
    if cmd == "submit":
        submit(d, float(sys.argv[sys.argv.index("--max-usd") + 1]) if "--max-usd" in sys.argv else 6.5,
               int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0)
    elif cmd == "status":
        status(d)
    elif cmd == "collect":
        collect(d)
