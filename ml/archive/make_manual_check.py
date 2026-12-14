"""Blind manual check of the Claude visual labels (local only, never uploaded).

A person labels a random sample of Claude-labelled hard images WITHOUT seeing Claude's labels.
Claude's labels are compared with the person's labels afterwards.

    ml/.venv/Scripts/python ml/make_manual_check.py 120
        -> ml/out/review/manual_check.html   (open in a browser, press "save", the file
           manual_labels.json is downloaded; put it in ml/out/review/)
    ml/.venv/Scripts/python ml/make_manual_check.py --report
        -> prints agreement of Claude's labels with the person's labels.

Cards are numbered only; the key (number -> image id, Claude's labels) is in ml/out/review/manual_key.json
and is not shown on the page.
"""
import html
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import WOMEN, MEN, _jsonl  # noqa: E402

OUT = "ml/out/review"
WOMEN_HE = {"none": "אין אישה", "modest": "צנוע", "casual": "קצר / חשיפה קלה",
            "revealing": "חשיפה ברורה", "nude": "עירום"}
MEN_HE = {"none": "אין גבר", "dressed": "לבוש", "partial": "חשיפה חלקית", "nude": "עירום"}
KEY = f"{OUT}/manual_key.json"
ANS = f"{OUT}/manual_labels.json"


def rows():
    out = []
    for ad in ("active6", "active7"):
        for r in _jsonl(f"ml/data/{ad}/labels_claude.jsonl"):
            if not r.get("drop"):
                out.append((ad, r))
    return out


def make(n):
    pool = rows()
    random.Random(42).shuffle(pool)
    pick = pool[:n]
    os.makedirs(OUT, exist_ok=True)
    key = {}
    cards = []
    for k, (ad, r) in enumerate(pick, 1):
        key[str(k)] = {"id": r["id"], "dir": ad, "women": r["women"], "men": r["men"],
                       "flags": {f: bool(r.get(f)) for f in ("swimwear_or_underwear", "belly_skin",
                                 "shoulder_skin", "cleavage", "upper_thigh_skin", "upper_arm_skin",
                                 "above_knee")}}
        src = f"../../data/{ad}/img/{r['id']}.jpg"
        w = "".join(f'<label><input type=radio name="w{k}" value="{c}"> {WOMEN_HE[c]}</label>' for c in WOMEN)
        m = "".join(f'<label><input type=radio name="m{k}" value="{c}"> {MEN_HE[c]}</label>' for c in MEN)
        cards.append(f'<div class=c><div class=num>תמונה {k}</div>'
                     f'<img loading=lazy src="{html.escape(src)}">'
                     f'<div class=row><span class=who>אישה</span>{w}</div>'
                     f'<div class=row><span class=who>גבר</span>{m}</div></div>')
    json.dump(key, open(KEY, "w", encoding="utf-8"), ensure_ascii=False)
    doc = f"""<!doctype html><html dir=rtl lang=he><meta charset=utf-8><title>Blind label check</title>
<style>
body{{font-family:Arial,sans-serif;margin:0;padding:12px;direction:rtl;text-align:right}}
#bar{{position:sticky;top:0;background:#fff;padding:10px;border-bottom:2px solid #333;z-index:1}}
#grid{{display:flex;flex-wrap:wrap;gap:12px}}
.c{{width:320px;border:1px solid #bbb;border-radius:6px;padding:8px;box-sizing:border-box}}
.num{{font-weight:bold;margin-bottom:6px}}
img{{width:100%;max-height:300px;object-fit:contain;background:#f3f3f3;display:block}}
.row{{margin-top:8px;line-height:1.9}}
.who{{display:inline-block;width:40px;font-weight:bold}}
label{{display:inline-block;margin-left:8px;white-space:nowrap}}
button{{font-size:16px;padding:6px 16px;margin-right:12px}}
</style>
<div id=bar>
<div>{len(pick)} תמונות. לכל תמונה בחר קטגוריה אחת לאישה ואחת לגבר, לפי העור החשוף הגלוי.</div>
<button onclick="save()">שמור והורד את התשובות</button>
</div>
<div id=grid>
{''.join(cards)}
</div>
<script>
function save(){{
  const out={{}}; const n={len(pick)};
  for(let k=1;k<=n;k++){{
    const w=document.querySelector('input[name="w'+k+'"]:checked');
    const m=document.querySelector('input[name="m'+k+'"]:checked');
    out[k]={{women: w?w.value:null, men: m?m.value:null}};
  }}
  const b=new Blob([JSON.stringify(out)],{{type:'application/json'}});
  const a=document.createElement('a'); a.href=URL.createObjectURL(b); a.download='manual_labels.json'; a.click();
}}
</script></html>"""
    open(f"{OUT}/manual_check.html", "w", encoding="utf-8").write(doc)
    print(f"{len(pick)} cards -> {OUT}/manual_check.html")


def report():
    key = json.load(open(KEY, encoding="utf-8"))
    ans = json.load(open(ANS, encoding="utf-8"))
    n = agree_w = agree_m = agree_both = done = 0
    for k, v in key.items():
        a = ans.get(k, {})
        if not a.get("women") or not a.get("men"):
            continue
        done += 1
        w_ok = a["women"] == v["women"]
        m_ok = a["men"] == v["men"]
        agree_w += w_ok
        agree_m += m_ok
        agree_both += w_ok and m_ok
    print(f"labelled {done} of {len(key)}")
    if done:
        print(f"woman class exact: {agree_w}/{done} = {agree_w/done:.0%}")
        print(f"man class exact:   {agree_m}/{done} = {agree_m/done:.0%}")
        print(f"both exact:        {agree_both}/{done} = {agree_both/done:.0%}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        make(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
