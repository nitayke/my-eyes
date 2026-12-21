"""Render the pure Commons images of ml/data/domain_gap inside phone-app layouts (21 Dec 2026, user's request).

Pure public images (maps, vehicles, cartoons, icons, ...) look nothing like what the app classifies: a region cut from a
phone screen with app UI around it. This puts each image into a random layout (feed card, news row, shop grid, story,
map app, chat bubble, article; light/dark), renders it at the phone viewport (412x915 CSS px, DPR 2.625), reads the
image rectangle from the DOM (exact ground truth) and saves a crop with JITTERED margins (never PhotoRegions'
exact crop, ml/CLAUDE.md) at max side 512.

Labels carry over from the source image: the image is always shown WHOLE (never cut) inside the crop.
Split and source are inherited (an image rendered from a test uploader stays test). Output:
ml/data/domain_gap/rendered/<split>/r_<id>_<k>.jpg and ml/data/domain_gap/rendered.jsonl (id, src_id, layout, theme,
type, split, source, path). The pure image stays in meta.jsonl; the Gemini batch labels the PURE image once and the
rendered rows reuse that label (build_gemini_batch.py).

    ml/.venv/Scripts/python -I ml/render_domain_gap.py [--per-image 1] [--seed 0]
"""
import argparse
import io
import json
import os
import random

from PIL import Image

ROOT = "ml/data/domain_gap"
WORDS = ("lorem ipsum dolor sit amet שלום עולם חדשות היום תמונה מבצע חדש מחיר משלוח חינם קנו עכשיו הצטרפו לקבוצה "
         "מזג אוויר תחזית שבועית כתבה מיוחדת עדכון גרסה הורדה").split()


def txt(rnd, n):
    return " ".join(rnd.choice(WORDS) for _ in range(n))


def page(rnd, uri, layout, dark):
    bg, fg, card, sub = ("#111", "#eee", "#1c1c1e", "#999") if dark else ("#fff", "#111", "#f4f4f6", "#666")
    css = (f"body{{margin:0;background:{bg};color:{fg};font:14px sans-serif;width:412px}}"
           f".h{{display:flex;align-items:center;padding:10px;gap:8px}}.av{{width:34px;height:34px;border-radius:50%;"
           f"background:#{rnd.randrange(0x555555, 0xcccccc):06x}}}.sub{{color:{sub};font-size:12px}}"
           f".act{{padding:8px 12px;display:flex;gap:16px}}.ic{{width:22px;height:22px;border-radius:6px;background:{sub}}}"
           f".cap{{padding:4px 12px 16px}}.card{{background:{card};border-radius:12px;margin:10px;overflow:hidden}}"
           f"img#t{{display:block}}.bar{{height:{rnd.randint(40, 56)}px;background:{card};display:flex;align-items:center;"
           f"padding:0 12px;gap:10px}}")
    I = f'<img id="t" src="{uri}"'
    if layout == "feed":
        full = rnd.random() < 0.7
        body = (f'<div class="h"><div class="av"></div><div><b>{txt(rnd, 2)}</b><div class="sub">{txt(rnd, 2)}</div></div></div>'
                f'{I} style="width:{412 if full else 392}px;margin:0 {0 if full else 10}px">'
                f'<div class="act"><div class="ic"></div><div class="ic"></div><div class="ic"></div></div>'
                f'<div class="cap"><b>{rnd.randint(10, 9999)}</b> {txt(rnd, 14)}</div>')
    elif layout == "news":
        rows = "".join(f'<div style="display:flex;gap:10px;padding:10px"><div><b>{txt(rnd, 6)}</b><div class="sub">{txt(rnd, 8)}</div></div>'
                       f'<div style="width:{rnd.randint(90, 130)}px;height:{rnd.randint(70, 100)}px;background:{card};flex:none"></div></div>'
                       for _ in range(rnd.randint(1, 3)))
        w = rnd.randint(110, 170)
        body = (f'{rows}<div style="display:flex;gap:10px;padding:10px"><div style="flex:1"><b>{txt(rnd, 7)}</b>'
                f'<div class="sub">{txt(rnd, 10)}</div></div>{I} style="width:{w}px;flex:none;align-self:flex-start"></div>{rows}')
    elif layout == "shop":
        ph = lambda: f'<div style="width:190px;height:{rnd.randint(150, 230)}px;background:{card};border-radius:8px"></div>'  # noqa: E731
        body = (f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:10px">'
                f'<div>{I} style="width:190px;border-radius:8px"><b>{txt(rnd, 2)}</b><div class="sub">₪{rnd.randint(30, 400)}</div></div>'
                f'<div>{ph()}<b>{txt(rnd, 2)}</b></div><div>{ph()}</div><div>{ph()}</div></div>')
    elif layout == "story":
        body = (f'<div style="position:relative;width:412px;height:880px;background:#000;display:flex;align-items:center">'
                f'{I} style="width:412px;max-height:880px;object-fit:contain">'
                f'<div style="position:absolute;top:12px;left:12px;color:#fff;font-weight:bold">{txt(rnd, 2)}</div>'
                f'<div style="position:absolute;right:10px;bottom:120px;display:grid;gap:18px">'
                f'<div class="ic" style="background:#fff"></div><div class="ic" style="background:#fff"></div>'
                f'<div class="ic" style="background:#fff"></div></div>'
                f'<div style="position:absolute;left:12px;bottom:40px;color:#fff;width:300px">{txt(rnd, 12)}</div></div>')
    elif layout == "mapapp":
        body = (f'<div style="position:relative;width:412px;height:880px;background:#ddd;overflow:hidden">'
                f'{I} style="width:412px;height:880px;object-fit:contain;background:#e8e8e8">'
                f'<div style="position:absolute;top:14px;left:12px;right:12px;height:44px;border-radius:22px;background:#fff;'
                f'box-shadow:0 2px 6px #0006;color:#555;display:flex;align-items:center;padding:0 16px">{txt(rnd, 3)}</div>'
                f'<div style="position:absolute;bottom:0;left:0;right:0;height:150px;background:#fff;border-radius:18px 18px 0 0;'
                f'color:#111;padding:14px"><b>{txt(rnd, 3)}</b><div class="sub">{txt(rnd, 6)}</div></div></div>')
    elif layout == "chat":
        left = rnd.random() < 0.5
        body = (f'<div style="padding:12px;display:flex;flex-direction:column;gap:8px">'
                f'<div style="align-self:{"flex-start" if left else "flex-end"};background:{card};padding:8px 12px;border-radius:14px">{txt(rnd, 5)}</div>'
                f'<div style="align-self:{"flex-start" if left else "flex-end"};background:{card};padding:4px;border-radius:14px">'
                f'{I} style="width:{rnd.randint(220, 300)}px;border-radius:10px"><div class="sub" style="padding:2px 6px">{rnd.randint(8, 23)}:{rnd.randint(10, 59)}</div></div>'
                f'<div style="align-self:flex-start;background:{card};padding:8px 12px;border-radius:14px">{txt(rnd, 4)}</div></div>')
    else:  # article
        body = (f'<div style="padding:14px"><h2 style="margin:0 0 8px">{txt(rnd, 6)}</h2><div class="sub">{txt(rnd, 4)}</div></div>'
                f'{I} style="width:412px"><div style="padding:14px;line-height:1.5">{txt(rnd, 40)}</div>'
                f'<div style="padding:0 14px">{txt(rnd, 30)}</div>')
    return f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"


LAYOUTS = ["feed", "news", "shop", "story", "mapapp", "chat", "article"]
WEIGHT = {"map": ["mapapp", "mapapp", "article", "feed", "chat"], "icon": ["shop", "article", "news", "chat", "story"]}


def main():
    from playwright.sync_api import sync_playwright
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    sc = {r["id"] for r in map(json.loads, open(f"{ROOT}/screen.jsonl", encoding="utf-8"))}
    rows = [r for r in map(json.loads, open(f"{ROOT}/meta.jsonl", encoding="utf-8"))
            if r["kind"] == "commons" and r["id"] in sc and os.path.exists(r["path"])]
    out_rows = []
    tmp = os.path.abspath(f"{ROOT}/_render_tmp")
    os.makedirs(tmp, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--allow-file-access-from-files"])
        ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2.625, is_mobile=True, has_touch=True)
        pg = ctx.new_page()
        for i, r in enumerate(rows):
            for k in range(a.per_image):
                layout = rnd.choice(WEIGHT.get(r["type"], LAYOUTS))
                dark = rnd.random() < 0.3
                f = os.path.join(tmp, "p.html")
                uri = "file:///" + os.path.abspath(r["path"]).replace("\\", "/")
                open(f, "w", encoding="utf-8").write(page(rnd, uri, layout, dark))
                try:
                    pg.goto("file:///" + f.replace("\\", "/"))
                    pg.wait_for_timeout(150)
                    box = pg.evaluate("(()=>{const r=document.getElementById('t').getBoundingClientRect();"
                                      "return [r.left,r.top,r.right,r.bottom]})()")
                    shot = Image.open(io.BytesIO(pg.screenshot(full_page=True))).convert("RGB")
                except Exception as e:  # noqa: BLE001
                    print(r["id"], "failed", str(e)[:60])
                    continue
                s = 2.625
                x0, y0, x1, y1 = [v * s for v in box]
                if x1 - x0 < 60 or y1 - y0 < 60:
                    continue
                W, H = shot.size
                m = lambda: rnd.choice([0, 0, rnd.uniform(5, 40), rnd.uniform(20, 120)]) * s  # noqa: E731
                c = (max(0, x0 - m()), max(0, y0 - m()), min(W, x1 + m()), min(H, y1 + m()))
                im = shot.crop(tuple(int(v) for v in c))
                im.thumbnail((512, 512))
                d = f"{ROOT}/rendered/{r['split']}"
                os.makedirs(d, exist_ok=True)
                pid = f"r_{r['id']}_{k}"
                path = f"{d}/{pid}.jpg"
                im.save(path, quality=88)
                out_rows.append(dict(id=pid, src_id=r["id"], layout=layout, theme="dark" if dark else "light",
                                     type=r["type"], split=r["split"], source=r["source"], path=path))
            if i % 100 == 99:
                print(i + 1, "/", len(rows), flush=True)
        b.close()
    with open(f"{ROOT}/rendered.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for o in out_rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("rendered", len(out_rows))


if __name__ == "__main__":
    main()
