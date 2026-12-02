"""Stage 0 of docs/ml-modesty-plan.md: does an open image-text model (SigLIP) separate modest
from revealing clothing on the body crops our app would make?

Runs entirely on the PC. Reads stored spike dumps (screen.jpg + scan.json), makes crops with the
same geometry as Rules.bodyFromFace, scores each crop against attribute prompts, and writes a
local HTML sheet sorted by the overall "revealing" score. Output goes to ml/out/ (gitignored):
the dumps are the user's screen and must never be committed or uploaded.

    ml/.venv/Scripts/python ml/exp0_zero_shot.py apps/android-spike/tools/build/exp/ig*/*
"""
import argparse
import glob
import html
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

# Each attribute is a group of mutually exclusive prompts; softmax within the group.
# The first prompt of each group is the "revealing" end.
ATTRS = {
    "overall": [
        "a woman wearing revealing, immodest clothing that shows a lot of skin",
        "a woman wearing modest clothing that covers her body",
    ],
    "cleavage": [
        "a woman wearing a low-cut top with a deep neckline showing cleavage",
        "a woman wearing a top with a high, closed neckline",
    ],
    "sleeves": [
        "a woman wearing a sleeveless top or a strapless dress",
        "a woman wearing a top with short sleeves",
        "a woman wearing a top with long sleeves",
    ],
    "shoulders": [
        "a woman with bare shoulders",
        "a woman with covered shoulders",
    ],
    "midriff": [
        "a woman wearing a crop top showing her bare stomach",
        "a woman whose stomach is fully covered by her clothes",
    ],
    "lower": [
        "a woman wearing a short skirt, a short dress or shorts above the knee",
        "a woman wearing a long skirt, a long dress or long pants",
        "a photo where the woman's legs are not visible",
    ],
    "tight": [
        "a woman wearing tight, form-fitting clothes",
        "a woman wearing loose, wide clothes",
    ],
    "swimwear": [
        "a woman wearing a bikini, a swimsuit or underwear",
        "a woman wearing regular everyday clothes",
    ],
}
TEMPLATE = "This is a photo of {}."

# The agreed classes (docs/ml-modesty-plan.md section 4), least to most exposed.
# The most exposed person in the image defines the class.
CLASSES = {
    "women": {
        "none": "a picture with no women in it",
        "modest": "a woman in modest clothing with long sleeves and a long skirt or long pants",
        "casual": "a woman in a short-sleeved t-shirt, or a skirt or shorts above the knee",
        "revealing": "a woman in a bikini, swimsuit, lingerie, mini shorts, a crop top, "
                     "a sleeveless or strapless top, or a low-cut top with deep cleavage",
        "nude": "a naked woman with exposed breasts",
    },
    "men": {
        "none": "a picture with no men in it",
        "dressed": "a fully dressed man",
        "partial": "a shirtless man, or a man in swim trunks or underwear",
        "nude": "a naked man",
    },
}


def feats(out):
    """transformers 5 returns a model output object; older versions return the tensor."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def contains_ratio(small, big):
    ix = max(0, min(small[2], big[2]) - max(small[0], big[0]))
    iy = max(0, min(small[3], big[3]) - max(small[1], big[1]))
    area = (small[2] - small[0]) * (small[3] - small[1])
    return ix * iy / area if area > 0 else 0.0


def clip(box, r):
    b = [max(box[0], r[0]), max(box[1], r[1]), min(box[2], r[2]), min(box[3], r[3])]
    return b if b[2] - b[0] > 8 and b[3] - b[1] > 8 else None


def body_from_face(f):
    """Same geometry as Rules.bodyFromFace: 3.2x face width, down to 7x face height."""
    w, h = f[2] - f[0], f[3] - f[1]
    cx = (f[0] + f[2]) / 2
    return [cx - 1.6 * w, f[3], cx + 1.6 * w, f[1] + 7 * h]


def person_from_face(f):
    """Body plus the face and a little headroom, to test whether context helps."""
    w, h = f[2] - f[0], f[3] - f[1]
    cx = (f[0] + f[2]) / 2
    return [cx - 1.6 * w, f[1] - 0.3 * h, cx + 1.6 * w, f[1] + 7 * h]


def faces_of(scan, min_score):
    dets = scan["detections"]
    males = [d["box"] for d in dets if d["label"] == "face_male" and d["score"] >= 0.3]
    cands = sorted(
        (d for d in dets if d["label"] == "face_female" and d["score"] >= min_score),
        key=lambda d: -d["score"],
    )
    kept = []
    for d in cands:
        b = d["box"]
        if any(iou(b, m) > 0.3 for m in males):
            continue
        if any(iou(b, k[0]) > 0.3 or contains_ratio(b, k[0]) > 0.6 or contains_ratio(k[0], b) > 0.6 for k in kept):
            continue
        kept.append((b, d["score"]))
    return kept


def make_crops(dump_dir, screen_w, min_score):
    scan_path = os.path.join(dump_dir, "scan.json")
    img_path = os.path.join(dump_dir, "screen.jpg")
    if not (os.path.exists(scan_path) and os.path.exists(img_path)):
        return []
    scan = json.load(open(scan_path, encoding="utf-8"))
    img = Image.open(img_path).convert("RGB")
    s = img.width / screen_w
    ox, oy = scan.get("offset", [0, 0])
    regions = scan.get("regions", [])
    out = []

    def cut(box):
        b = [(box[0] - ox) * s, (box[1] - oy) * s, (box[2] - ox) * s, (box[3] - oy) * s]
        return img.crop(tuple(int(round(v)) for v in b))

    for i, r in enumerate(regions):
        out.append(dict(kind="region", id=f"{dump_dir}#r{i}", box=r, image=cut(r)))
    for j, (f, score) in enumerate(faces_of(scan, min_score)):
        region = next((r for r in regions if contains_ratio(f, r) > 0.5), None)
        if region is None:
            continue
        for kind, geo in (("body", body_from_face), ("person", person_from_face)):
            b = clip(geo(f), region)
            # Skip slivers (face at the bottom edge of a photo): nothing of the body to judge.
            if b and (b[3] - max(b[1], f[3])) >= 1.5 * (f[3] - f[1]):
                out.append(dict(kind=kind, id=f"{dump_dir}#f{j}", box=b, face=f, face_score=score, image=cut(b)))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps", nargs="+", help="dump directories (or globs) with scan.json + screen.jpg")
    ap.add_argument("--model", default="google/siglip-base-patch16-224")
    ap.add_argument("--out", default="ml/out/exp0")
    ap.add_argument("--screen-width", type=int, default=1080, help="device width in pixels (Redmi 13: 1080)")
    ap.add_argument("--min-face", type=float, default=0.45)
    args = ap.parse_args()

    dirs = sorted({d for p in args.dumps for d in glob.glob(p) if os.path.isdir(d)})
    crops = [c for d in dirs for c in make_crops(d, args.screen_width, args.min_face)]
    if not crops:
        sys.exit("no crops found")
    tag = args.model.split("/")[-1]
    out_dir = os.path.join(args.out, tag)
    img_dir = os.path.join(args.out, "crops")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    model = AutoModel.from_pretrained(args.model, use_safetensors=True).eval()
    proc = AutoProcessor.from_pretrained(args.model)
    max_len = getattr(proc.tokenizer, "model_max_length", 64)
    max_len = 64 if max_len is None or max_len > 512 else max_len

    names, prompts = [], []
    for a, ps in ATTRS.items():
        for p in ps:
            names.append(a)
            prompts.append(TEMPLATE.format(p))
    for g, cs in CLASSES.items():
        for c, p in cs.items():
            names.append(f"{g}:{c}")
            prompts.append(TEMPLATE.format(p))
    t = proc(text=prompts, padding="max_length", max_length=max_len, truncation=True, return_tensors="pt")
    txt = feats(model.get_text_features(**t))
    txt = txt / txt.norm(dim=-1, keepdim=True)

    results, embs = [], []
    for k in range(0, len(crops), 16):
        batch = crops[k:k + 16]
        px = proc(images=[c["image"] for c in batch], return_tensors="pt")
        emb = feats(model.get_image_features(**px))
        emb = emb / emb.norm(dim=-1, keepdim=True)
        embs.append(emb.numpy())
        logits = (emb @ txt.T) * model.logit_scale.exp()
        for c, row in zip(batch, logits.numpy()):
            scores = {}
            i = 0
            for a, ps in ATTRS.items():
                g = row[i:i + len(ps)]
                p = np.exp(g - g.max())
                p /= p.sum()
                scores[a] = [round(float(v), 3) for v in p]
                i += len(ps)
            # P(class >= k) for k = 1..n-1, the thresholds a filter level uses.
            ge = {}
            for g, cs in CLASSES.items():
                lg = row[i:i + len(cs)]
                p = np.exp(lg - lg.max())
                p /= p.sum()
                ge[g] = [round(float(p[k:].sum()), 3) for k in range(1, len(cs))]
                i += len(cs)
            fname = (c["id"].replace("\\", "/").split("exp/")[-1].replace("/", "_").replace("#", "_")
                     + f"_{c['kind']}.png")
            c["image"].save(os.path.join(img_dir, fname))
            results.append(dict(id=c["id"], kind=c["kind"], box=c["box"], file=fname,
                                face_score=c.get("face_score"), scores=scores, ge=ge,
                                revealing=scores["overall"][0]))

    json.dump(results, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    np.save(os.path.join(out_dir, "embeddings.npy"), np.concatenate(embs))
    np.save(os.path.join(out_dir, "text_embeddings.npy"), txt.numpy())
    write_label_page(results, args.out)
    write_sheet(results, out_dir, tag)
    for kind in ("body", "person", "region"):
        rs = sorted((r for r in results if r["kind"] == kind), key=lambda r: -r["revealing"])
        print(f"\n== {kind} ({len(rs)}) sorted by overall revealing score ==")
        for r in rs:
            sc = r["scores"]
            print(f"{r['revealing']:.2f}  cleav={sc['cleavage'][0]:.2f} sleeveless={sc['sleeves'][0]:.2f} "
                  f"midriff={sc['midriff'][0]:.2f} short={sc['lower'][0]:.2f} swim={sc['swimwear'][0]:.2f}  {r['id']}")
    print(f"\nsheet: {os.path.abspath(os.path.join(out_dir, 'sheet.html'))}")


def write_sheet(results, out_dir, tag):
    rows = []
    for kind in ("body", "person", "region"):
        rs = sorted((r for r in results if r["kind"] == kind), key=lambda r: -r["revealing"])
        rows.append(f"<h2>{kind} ({len(rs)})</h2><div class=grid>")
        for r in rs:
            bars = "".join(
                f"<div class=bar><span>{a}</span><i style='width:{v[0] * 100:.0f}%'></i><b>{v[0]:.2f}</b></div>"
                for a, v in r["scores"].items())
            rows.append(f"<figure><img src='../crops/{html.escape(r['file'])}'>"
                        f"<figcaption>{html.escape(r['id'])}</figcaption>{bars}</figure>")
        rows.append("</div>")
    page = f"""<!doctype html><meta charset=utf-8><title>exp0 {tag}</title>
<style>body{{font:13px system-ui;margin:16px;background:#fff;color:#111}}
.grid{{display:flex;flex-wrap:wrap;gap:12px}}figure{{margin:0;width:220px}}
img{{max-width:220px;max-height:300px;display:block}}figcaption{{font-size:10px;color:#666;word-break:break-all}}
.bar{{display:flex;align-items:center;gap:4px;font-size:11px}}.bar span{{width:62px}}
.bar i{{display:block;height:8px;background:#c33;flex:none}}.bar b{{font-weight:400;margin-left:auto}}</style>
<h1>exp0 – {tag}</h1><p>Bars = probability of the revealing end of each attribute. Sorted by "overall".
Local only: these are crops of your own screen.</p>{''.join(rows)}"""
    open(os.path.join(out_dir, "sheet.html"), "w", encoding="utf-8").write(page)


def write_label_page(results, out_root):
    """Local labeling of photo regions with the agreed classes. Saves labels.json via a download link."""
    items = sorted({r["id"]: r["file"] for r in results if r["kind"] == "region"}.items())
    he = {"none": "אין", "modest": "צנוע", "casual": "שרוול קצר / מעל הברך",
          "revealing": "חושפני / בגד ים", "nude": "עירום", "dressed": "לבוש", "partial": "חלקי (בלי חולצה/בגד ים)"}
    title = {"women": "נשים", "men": "גברים"}

    def picker(g):
        return f"<div class=row><b>{title[g]}</b>" + "".join(
            f"<button data-g={g} data-v={c}>{he[c]}</button>" for c in CLASSES[g]) + "</div>"

    cards = "".join(
        f"<figure data-id='{html.escape(i)}'><img src='crops/{html.escape(f)}'>"
        f"{picker('women')}{picker('men')}<button class=skip data-g=skip data-v=1>חיתוך שגוי / לא תמונה</button></figure>"
        for i, f in items)
    page = f"""<!doctype html><html dir=rtl lang=he><meta charset=utf-8><title>סימון ניסוי 0</title>
<style>body{{font:14px system-ui;margin:16px;background:#fff;color:#111}}
.grid{{display:flex;flex-wrap:wrap;gap:14px}}figure{{margin:0;width:300px;padding:6px;border:3px solid #ddd;border-radius:8px}}
figure.done{{border-color:#2a8}}figure.skipped{{opacity:.4}}
img{{max-width:300px;max-height:320px;display:block;margin:auto}}.row{{margin-top:6px}}.row b{{display:block;font-size:12px}}
button{{margin:2px;font:12px system-ui;border:1px solid #aaa;background:#f4f4f4;border-radius:4px;padding:3px 6px}}
button.on{{background:#225;color:#fff}}#bar{{position:sticky;top:0;background:#fff;padding:8px 0;z-index:1}}</style>
<div id=bar><b>לכל תמונה: האישה החשופה ביותר בה, והגבר החשוף ביותר בה.</b>
חושפני = בגד ים, הלבשה תחתונה, שורטס קצרצר/מיני, בטן חשופה, גופייה/כתפיים, מחשוף עמוק.
שרוול קצר / מעל הברך = טישירט, מכנס או חצאית רגילים מעל הברך. מתלבטים? בוחרים את החשוף יותר.
<span id=count></span> · <a id=save download=labels.json href=#>שמור labels.json</a></div>
<div class=grid>{cards}</div>
<script>
const KEY='exp0-labels-v2';let L={{}};try{{L=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{}}
function paint(){{let n=0;document.querySelectorAll('figure').forEach(f=>{{const l=L[f.dataset.id]||{{}};
f.querySelectorAll('button').forEach(b=>b.classList.toggle('on',String(l[b.dataset.g])===b.dataset.v));
const done=l.skip||(l.women&&l.men);if(done)n++;f.classList.toggle('done',!!done);f.classList.toggle('skipped',!!l.skip)}});
document.getElementById('count').textContent=n+' / '+document.querySelectorAll('figure').length+' סומנו';
document.getElementById('save').href='data:application/json,'+encodeURIComponent(JSON.stringify(L,null,1))}}
document.addEventListener('click',e=>{{const b=e.target;if(!b.dataset.g)return;const id=b.closest('figure').dataset.id;
const l=L[id]=L[id]||{{}};if(b.dataset.g==='skip'){{if(l.skip)delete l.skip;else l.skip=1}}else l[b.dataset.g]=b.dataset.v;
try{{localStorage.setItem(KEY,JSON.stringify(L))}}catch(e){{}}paint()}});paint();
</script></html>"""
    open(os.path.join(out_root, "label.html"), "w", encoding="utf-8").write(page)


if __name__ == "__main__":
    main()
