"""Human review of the test labels (local only). Two Gemini models agreeing is the test ground truth,
but the rows they disagree on (the borderline ones) are dropped from the test, and agreeing
models of one family can share mistakes. A person from the audience labels:
  - every disagreement in feed / feed2 / web_test* (~64 rows), and
  - a random sample of agreed rows (default 240), to measure how often agreement is wrong.
No Commons / nudity test images are included.

    ml/.venv/Scripts/python ml/make_review.py            -> ml/out/review/review.html (open in a browser)
Pick the class per photo, press "save" -> human_labels.json, put it in ml/data/human_labels.json.
dataset.feed_test() then uses the human label wherever there is one (including disagreements),
and ml/make_review.py --report prints how often the agreed Gemini label differs from the human one.
"""
import html
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import WOMEN, MEN, _jsonl  # noqa: E402

SETS = ("feed", "feed2", "web_test", "web_test2", "web_test3")
OUT = "ml/out/review"
HUMAN = "ml/data/human_labels.json"


def pairs():
    """(set, id, label A, label B) for every row both models labeled."""
    for name in SETS:
        a = {r["id"]: r for r in _jsonl(f"ml/data/{name}/labels_v2_gemini-3.6-flash.jsonl")}
        b = {r["id"]: r for r in _jsonl(f"ml/data/{name}/labels_v2_gemini-3.7-flash.jsonl")
             or _jsonl(f"ml/data/{name}/labels_v2_gemini-3.5-flash-lite.jsonl")}
        for i in sorted(a):
            if i in b and "women" in a[i] and "women" in b[i]:
                yield name, i, (a[i]["women"], a[i]["men"]), (b[i]["women"], b[i]["men"])


def page(n_agreed):
    rows = list(pairs())
    dis = [r for r in rows if r[2] != r[3]]
    agr = [r for r in rows if r[2] == r[3]]
    random.Random(0).shuffle(agr)
    pick = dis + agr[:n_agreed]
    random.Random(1).shuffle(pick)      # the reviewer must not know which rows are disagreements
    os.makedirs(OUT, exist_ok=True)
    cards = []
    for name, i, _, _ in pick:
        key = f"{name}/{i}"
        src = os.path.relpath(f"ml/data/{name}/img/{i}.jpg", OUT).replace("\\", "/")
        w = "".join(f'<label><input type=radio name="w|{key}" value={c}>{c}</label>' for c in WOMEN)
        m = "".join(f'<label><input type=radio name="m|{key}" value={c}>{c}</label>' for c in MEN)
        st = "".join(f'<label><input type=radio name="s|{key}" value={v}>{t}</label>'
                     for v, t in (("1", "חזק: בגד ים/הלבשה תחתונה/בטן/מחשוף/ירך עליונה"), ("0", "כתפיים בלבד")))
        cards.append(f'<div class=c><img loading=lazy src="{html.escape(src)}"><div>נשים: {w}</div>'
                     f'<div>גברים: {m}</div><div><small>רק אם revealing:</small> {st}</div></div>')
    doc = f"""<!doctype html><html dir=rtl lang=he><meta charset=utf-8><title>Label review</title>
<style>body{{font-family:sans-serif;margin:16px}} .c{{display:inline-block;width:340px;margin:8px;vertical-align:top;
border:1px solid #ccc;padding:6px}} img{{max-width:100%;max-height:360px;display:block}} label{{margin-left:6px}}
#bar{{position:sticky;top:0;background:#fff;padding:8px;border-bottom:1px solid #ccc}}</style>
<div id=bar>{len(pick)} תמונות. סמנו את האישה החשופה ביותר (none = אין אישה) ואת הגבר החשוף ביותר, לפי עור גלוי
(docs/ml-modesty-plan.md סעיף 4). <span id=n></span> · <a id=save download=human_labels.json href=#>שמור</a></div>
{''.join(cards)}
<script>
const KEY='review-labels';let L={{}};try{{L=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{}}
for(const [k,v] of Object.entries(L))for(const el of document.getElementsByName(k))if(el.value===v)el.checked=true;
function upd(){{const ids=new Set(Object.keys(L).map(k=>k.slice(2)));document.getElementById('n').textContent=ids.size+' סומנו';
document.getElementById('save').href='data:application/json,'+encodeURIComponent(JSON.stringify(L));}}
document.addEventListener('change',e=>{{L[e.target.name]=e.target.value;try{{localStorage.setItem(KEY,JSON.stringify(L))}}catch(x){{}}upd()}});upd();
</script></html>"""
    open(f"{OUT}/review.html", "w", encoding="utf-8", newline="\n").write(doc)
    print(f"{len(dis)} disagreements + {min(n_agreed, len(agr))} agreed rows -> {OUT}/review.html")


def human():
    """{"set/id": (women, men, strong 1/0/None)} for rows with both classes picked."""
    if not os.path.exists(HUMAN):
        return {}
    raw = json.load(open(HUMAN, encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        kind, key = k.split("|", 1)
        out.setdefault(key, {})[kind] = v
    return {k: (v["w"], v["m"], int(v["s"]) if "s" in v else None) for k, v in out.items() if "w" in v and "m" in v}


def report():
    H = human()
    agree_wrong = agree_n = 0
    for name, i, a, b in pairs():
        h = H.get(f"{name}/{i}")
        if h and a == b:
            agree_n += 1
            agree_wrong += a != h[:2]
    print(f"human labels: {len(H)}; agreed Gemini rows reviewed {agree_n}, of which the human label differs: {agree_wrong}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        page(int(sys.argv[1]) if len(sys.argv) > 1 else 240)
