"""Two last layers of one trunk on the women of the locked phone regions (level 3): modest women covered at equal shares found, paired. (28 Dec 2026, ml/cut_probe.py.)
    ml/.venv/Scripts/python ml/cut_compare.py ml/out/f36/feats A.pt B.pt"""
import json
import os
import sys

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from phone_errors import C, D, R, TEACH, sig, women  # noqa: E402
from refit_head import hidden  # noqa: E402

rows = [json.loads(v) for v in open("ml/locked_test_v12.jsonl", encoding="utf-8")]
h, at = np.load(sys.argv[1] + "/locked.npz")["h"], np.array(women(rows))
y, dev = np.array([rows[i]["cat"] != "modest_woman" for i in at]), np.array([rows[i]["part"] == "dev" for i in at])


def scores(f):
    net = torch.load(f, map_location="cpu")
    net = net.get("model", net)
    z = hidden(h[at], net) @ net["head.3.weight"].float().numpy().T + net["head.3.bias"].float().numpy()
    return z[:, [C, R]].max(1)


def covered(v, k, f):
    return np.mean(v[k][~y[k]] >= np.quantile(v[k][y[k]], 1 - f))


v, rng = [scores(f) for f in sys.argv[2:4]], np.random.default_rng(0)
for part, m in (("dev", dev), ("test", ~dev), ("all", dev | True)):
    k = np.flatnonzero(m)
    q = [rng.choice(k, len(k)) for _ in range(1000)]
    for f in (.8, .88, .95):
        b = [covered(v[1], u, f) - covered(v[0], u, f) for u in q]
        print(f"{part:4s} found {f:.0%}: {covered(v[0], k, f):.1%} -> {covered(v[1], k, f):.1%}  ({np.percentile(b, 2.5):+.1%} to {np.percentile(b, 97.5):+.1%})")
