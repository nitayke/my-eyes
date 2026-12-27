"""On the rented machine: two teachers under guide v9 (ml/kaggle_ft14/run.py with other runs), one on each GPU. ft19 goes on from the mean of ft8, ft10, ft12 and three times ft17 (the network that teaches f31), ft20 from ft15 (320 px);
three short epochs each, as ft17: a short training from merged weights was far better than a full one from the public weights (RESULTS.md, 26 Dec 2026).
    GUIDE=v9 python teach.py          -> /root/out/teach/ft19, ft20"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GUIDE", "v9")
import ft14_run as m  # noqa: E402  (ml/kaggle_ft14/run.py)

load, workers = m.torch.utils.data.DataLoader, int(os.environ.get("WORKERS", "14"))


def loader(*a, **k):
    k["num_workers"] = workers
    return load(*a, **k)


m.torch.utils.data.DataLoader = loader
m.OUT = os.environ.get("TEACH_OUT", "/root/out/teach")
os.makedirs(m.OUT, exist_ok=True)
m.RUNS = [[("ft19", "google/siglip-base-patch16-224", 224, dict(m.SOUP, start=("ft8", "ft10", "ft12", "ft17", "ft17", "ft17")))],
          [("ft20", "google/siglip2-base-patch16-384", 320, dict(m.SOUP, start=("ft15",)))]]
m.main()
