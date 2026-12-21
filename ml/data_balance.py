"""Distribution chart of the whole image pool on SigLIP vectors: what we have too much of and what is missing.
Embedded rows are reweighted to the full on-disk size of their folder (ml/out/group_sizes.json, written by
ml/embed_sample.py), so a sampled folder still counts for all its files.

    ml/.venv/Scripts/python ml/data_balance.py   ->  ml/out/data_balance.html (+ data_balance.csv)

"Training pool" = every folder that feeds training. "Reality" = screens that look like what the phone sees
(feed dumps, web tests, region benches: real web/phone crops only; phone_views is synthetic, world_test is Open Images). Topic names come from SigLIP zero-shot
text prompts matched to cluster centres; they are guesses, check against the example paths.
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "ml/out"
K = 150
REAL = {"feed", "feed2", "web_test", "web_test2", "web_test3", "region_bench", "region_bench_web2"}
SKIP = {"out", "routine_screens", "collector"}          # private or smoke-test folders: never part of the pool
KIND = {
    "photos": {"fashionpedia", "openimages", "oi_disagree", "oi_modest_hard", "men", "openverse", "active", "active2",
               "active3", "active4", "active5", "active6", "active7", "zones_claude", "zones_claude2", "zones_claude3",
               "zones_claude4", "zones_claude5", "world_test"},
    "nudity": {"commons", "ext_commons2", "nude_test", "nude_test_hr", "ext_openverse_nude", "explicit_test",
               "ext_explicit_train", "nude_screen_test"},
    "synthetic": {"synth_misalign", "synth_neg", "synth_neg_test", "phone_synth", "ext_nude_synth", "synth_icons", "phone_views"},
    "web screens": {"web_train", "web_train2", "web_train3", "ext_web4"},
    "non-photo": {"nonphoto", "probe_nonphoto"},
}
KIND_HE = {"photos": "תמונות ממאגרים", "nudity": "עירום ובגדי ים (Commons ועוד)", "synthetic": "סינתטי",
           "web screens": "צילומי ווב לאימון", "non-photo": "לא-תמונות", "reality": "מסכים אמיתיים (ייחוס)"}
TOPICS = [  # (zero-shot prompt, Hebrew name)
    ("a photo of a woman in a bikini or swimsuit", "אישה בבגד ים"),
    ("a photo of a naked person", "אדם עירום"),
    ("a woman wearing a long modest dress", "אישה בשמלה ארוכה"),
    ("a woman wearing a t-shirt and jeans", "אישה בלבוש יומיומי"),
    ("a shirtless man", "גבר בלי חולצה"),
    ("a man in everyday clothes", "גבר לבוש"),
    ("a group of people", "קבוצת אנשים"),
    ("a close-up selfie face", "סלפי / פנים"),
    ("a fashion catalog photo of clothes on a model", "קטלוג אופנה"),
    ("a screenshot of a mobile app", "צילום מסך של אפליקציה"),
    ("a map", "מפה"),
    ("an app icon or logo", "אייקון / לוגו"),
    ("a cartoon or illustration", "קריקטורה / איור"),
    ("a web page with text", "דף ווב עם טקסט"),
    ("food on a plate", "אוכל"),
    ("an animal", "חיות"),
    ("a landscape or nature", "נוף וטבע"),
    ("a car or vehicle", "רכב"),
    ("a building or street", "בניין / רחוב"),
    ("a product on a plain white background", "מוצר על רקע לבן"),
    ("a plain gradient or wallpaper background", "רקע חלק / טפט"),
    ("a statue or painting", "פסל / ציור"),
    ("a room interior", "פנים חדר"),
    ("a sports scene", "ספורט"),
    ("a baby or small toddler", "תינוק"),
]


def kind_of(g):
    if g in REAL:
        return "reality"
    for k, s in KIND.items():
        if g in s:
            return k
    return "photos"


def topic_vectors():
    import torch
    from transformers import AutoModel, AutoProcessor
    from exp0_zero_shot import feats
    from teacher import MODEL
    model = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    with torch.no_grad():
        t = feats(model.get_text_features(**proc(text=[p for p, _ in TOPICS], padding="max_length", return_tensors="pt")))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    return t


def main():
    from sklearn.cluster import MiniBatchKMeans
    z = np.load(f"{OUT}/emb_siglip.npz", allow_pickle=False)
    paths = np.array(z["paths"].tolist())
    x = z["emb"].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
    grp = np.array([p.split("/")[2] if p.startswith("ml/data/") else "out" for p in paths])
    keep = ~np.isin(grp, list(SKIP))
    paths, x, grp = paths[keep], x[keep], grp[keep]
    sizes = json.load(open(f"{OUT}/group_sizes.json"))
    cnt = {g: int((grp == g).sum()) for g in set(grp.tolist())}
    wt = np.array([max(sizes.get(g, cnt[g]), cnt[g]) / cnt[g] for g in grp], np.float32)
    kind = np.array([kind_of(g) for g in grp])
    isreal = kind == "reality"
    print("embedded", len(x), "weighted pool", int(wt.sum()), "real-ref weighted", int(wt[isreal].sum()), flush=True)

    km = MiniBatchKMeans(K, batch_size=4096, n_init=3, random_state=0).fit(x)
    cl = km.labels_
    cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    tv = topic_vectors()
    topic = (cen @ tv.T).argmax(1)

    train_m = np.zeros(K)
    real_m = np.zeros(K)
    kind_m = defaultdict(lambda: np.zeros(K))
    np.add.at(train_m, cl[~isreal], wt[~isreal])
    np.add.at(real_m, cl[isreal], wt[isreal])
    for k in KIND_HE:
        m = kind == k
        np.add.at(kind_m[k], cl[m], wt[m])
    ts, rs = train_m / train_m.sum(), real_m / real_m.sum()
    eps = 0.0005
    lr = np.log2((ts + eps) / (rs + eps))      # >0 too much in training, <0 missing

    # per-topic aggregate
    T = len(TOPICS)
    t_tr = np.array([ts[topic == i].sum() for i in range(T)])
    t_re = np.array([rs[topic == i].sum() for i in range(T)])
    ex = {}
    for c in range(K):
        m = np.where(cl == c)[0]
        d = 1 - x[m] @ cen[c]
        ex[c] = [paths[i] for i in m[np.argsort(d)[:2]]]

    with open(f"{OUT}/data_balance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "topic", "train_weighted", "real_weighted", "train_share", "real_share", "log2_ratio", "example"])
        for c in range(K):
            w.writerow([c, TOPICS[topic[c]][1], int(train_m[c]), int(real_m[c]), f"{ts[c]:.4f}", f"{rs[c]:.4f}", f"{lr[c]:.2f}", ex[c][0]])

    import plotly.graph_objects as go
    import umap
    he = [h for _, h in TOPICS]
    # 1: pool composition by kind (weighted, per folder)
    sz = {}
    for g, n in sizes.items():
        if g not in SKIP:
            sz.setdefault(kind_of(g), []).append((g, n))
    f1 = go.Figure()
    for k, lst in sz.items():
        for g, n in sorted(lst, key=lambda t: -t[1]):
            f1.add_trace(go.Bar(y=[KIND_HE[k]], x=[n], name=g, orientation="h", text=g if n > 1500 else None,
                                hovertemplate=f"{g}: {n:,}<extra></extra>", showlegend=False))
    f1.update_layout(barmode="stack", title="הרכב כל התמונות בדיסק לפי סוג (מספר קבצים)", height=330, xaxis_title="תמונות")
    # 2: topic share, training pool vs reality
    order = np.argsort(t_tr - t_re)
    f2 = go.Figure([go.Bar(y=[he[i] for i in order], x=100 * t_tr[order], name="מאגר האימון", orientation="h"),
                    go.Bar(y=[he[i] for i in order], x=100 * t_re[order], name="מסכים אמיתיים", orientation="h")])
    f2.update_layout(barmode="group", title="נושא התמונה: חלק מהמאגר מול חלק ממה שהטלפון רואה (אחוזים)", height=760,
                     xaxis_title="% מהקבוצה", legend=dict(orientation="h", y=1.06))
    # 3: gap per topic (train share - reality share)
    gap = 100 * (t_tr - t_re)
    o2 = np.argsort(gap)
    f3 = go.Figure(go.Bar(y=[he[i] for i in o2], x=gap[o2], orientation="h",
                          marker_color=["#2b7bd6" if g < 0 else "#d65a2b" for g in gap[o2]]))
    f3.update_layout(title="פער: כחול = חסר באימון, כתום = יותר מדי באימון (נקודות אחוז)", height=760,
                     xaxis_title="חלק באימון פחות חלק במציאות")
    # 4: cluster map
    xy = umap.UMAP(n_neighbors=12, min_dist=0.3, metric="cosine", random_state=0).fit_transform(cen)
    mass = train_m + real_m
    size = 8 + 40 * np.sqrt(mass / mass.max())
    txt = [f"אשכול {c}: {he[topic[c]]}<br>אימון {int(train_m[c]):,} | מציאות {int(real_m[c]):,}<br>{ex[c][0]}" for c in range(K)]
    f4 = go.Figure(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", text=txt, hoverinfo="text",
                              marker=dict(size=size, color=np.clip(lr, -4, 4), colorscale="RdBu_r", cmid=0, showscale=True,
                                          colorbar=dict(title="log2 אימון/מציאות"), line=dict(width=0.5, color="#222"))))
    f4.update_layout(title="מפת האשכולות: גודל = כמות תמונות, אדום = עודף באימון, כחול = חסר באימון", height=720,
                     xaxis=dict(visible=False), yaxis=dict(visible=False))
    # 5: worst clusters table
    def rows(idx):
        return "".join(f"<tr><td>{c}</td><td>{he[topic[c]]}</td><td>{int(train_m[c]):,}</td><td>{int(real_m[c]):,}</td>"
                       f"<td dir='ltr'>{ex[c][0]}</td></tr>" for c in idx)
    miss = [c for c in np.argsort(lr) if real_m[c] >= 30][:12]
    over = [c for c in np.argsort(-lr) if train_m[c] >= 300][:12]
    th = "<tr><th>אשכול</th><th>נושא</th><th>אימון</th><th>מציאות</th><th>דוגמה</th></tr>"
    page = ["<!doctype html><meta charset='utf-8'><title>מפת איזון הדאטה</title>",
            "<body dir='rtl' style='font-family:Segoe UI,Arial;max-width:1200px;margin:auto;padding:16px'>",
            "<h1>מפת איזון הדאטה על וקטורי SigLIP</h1>",
            f"<p>{len(x):,} תמונות שוכנו, ממושקלות ל-{int(wt.sum()):,} קבצים בדיסק. ייחוס 'מציאות' = {int(wt[isreal].sum()):,} "
            "תמונות ממסכי טלפון, בדיקות ווב ופיד. שמות הנושאים הם ניחוש אוטומטי (zero-shot), לבדוק מול הדוגמאות.</p>"]
    for i, f in enumerate((f1, f2, f3, f4)):
        page.append(f.to_html(full_html=False, include_plotlyjs=True if i == 0 else False))
    page.append(f"<h2>הכי חסר באימון (יש במציאות, מעט באימון)</h2><table border=1 cellpadding=4>{th}{rows(miss)}</table>")
    page.append(f"<h2>הכי עודף באימון</h2><table border=1 cellpadding=4>{th}{rows(over)}</table></body>")
    open(f"{OUT}/data_balance.html", "w", encoding="utf-8", newline="\n").write("\n".join(page))
    print("topics (train% / reality%):")
    for i in np.argsort(-(t_tr - t_re)):
        print(f"  {TOPICS[i][0]:55s} {100 * t_tr[i]:5.1f} {100 * t_re[i]:5.1f}")
    print("html written", flush=True)


if __name__ == "__main__":
    main()
