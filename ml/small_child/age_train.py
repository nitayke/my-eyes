"""Age of a face, for one question: is it surely a small child (0-9)?   python age_train.py CUTS_DIR START.pt OUT.pt [epochs]
Learns the nine ages of FairFace; the score is P(0-2) + P(3-9). Faces only: no picture of an undressed child is needed or used."""
import sys
import time

import cv2
import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from face import AGE_SIZE, CROP

BANDS = {"0-2": (0, 0), "3-9": (1, 1), "10-19": (2, 2), "20+": (3, 8)}


class Net(nn.Module):
    """RGB 0..1 in, P(small child) out in eval mode; the nine ages (logits) while it learns."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.backbone = timm.create_model("mobilenetv4_conv_small", pretrained=False, num_classes=9, drop_rate=.2)

    def forward(self, x):
        y = self.backbone((x - self.mean) / self.std)
        return y if self.training else y.softmax(1)[:, :2].sum(1, keepdim=True)


class Cuts(Dataset):
    def __init__(self, x, y, idx, learn, small=0):
        self.x, self.y, self.idx, self.learn, self.small = x, y, idx, learn, small

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        im, n, s = self.x[i], self.x.shape[1], AGE_SIZE
        zoom, turn, dx, dy, small, flip = s / n * 2.0 / CROP, 0., 0., 0., self.small, False
        if self.learn:
            g = np.random
            zoom *= np.exp(g.uniform(-.2, .2)); dx, dy = g.uniform(-8, 8, 2); flip = g.random() < .5
            turn = g.normal(0, 15) if g.random() < .8 else g.uniform(-100, 100)
            small = int(g.uniform(20, 100)) if g.random() < .5 else 0
        m = cv2.getRotationMatrix2D((n / 2, n / 2), turn, zoom)
        m[:, 2] += s / 2 - n / 2 + np.array([dx, dy])
        im = cv2.warpAffine(im, m, (s, s), flags=cv2.INTER_LINEAR)
        if small:
            im = cv2.resize(cv2.resize(im, (small, small), interpolation=cv2.INTER_AREA), (s, s), interpolation=cv2.INTER_LINEAR)
        if self.learn:
            if flip:
                im = im[:, ::-1]
            im = im.astype(np.float32) * np.random.uniform(.7, 1.3) + np.random.uniform(-20, 20)
            if np.random.random() < .1:
                im = np.repeat(im.mean(2, keepdims=True), 3, 2)
            if np.random.random() < .3:
                im = cv2.imdecode(cv2.imencode(".jpg", im.clip(0, 255).astype(np.uint8), [1, int(np.random.uniform(30, 90))])[1], 1)
        return torch.from_numpy(np.ascontiguousarray(im).astype(np.float32).clip(0, 255).transpose(2, 0, 1) / 255), int(self.y[i])


def scores(net, x, y, small=0):
    net.eval()
    with torch.inference_mode():
        return np.concatenate([net(b)[:, 0].numpy() for b, _ in DataLoader(Cuts(x, y, np.arange(len(y)), False, small), 256, num_workers=1)])


def report(s, y, ts=(.5, .7, .8, .9, .95)):
    for t in ts:
        print(f"  >= {t}: " + ", ".join(f"{b} {100 * (s[(y >= lo) & (y <= hi)] >= t).mean():.2f}%" for b, (lo, hi) in BANDS.items()), flush=True)


if __name__ == "__main__":
    cuts, start, out = sys.argv[1:4]
    epochs = float(sys.argv[4]) if len(sys.argv) > 4 else 5
    torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(3)
    x, y = np.load(f"{cuts}/train_x.npy", mmap_mode="r"), np.load(f"{cuts}/train_y.npy")
    vx, vy = np.load(f"{cuts}/val_x.npy", mmap_mode="r"), np.load(f"{cuts}/val_y.npy")
    net = Net()
    own = net.state_dict()
    old = {k: v for k, v in torch.load(start, map_location="cpu", weights_only=True).items() if k.startswith("backbone.") and k in own and own[k].shape == v.shape}
    net.load_state_dict(old, strict=False)
    nn.init.normal_(net.backbone.classifier.weight, std=.001); nn.init.zeros_(net.backbone.classifier.bias)
    print(len(old), "of", len(own), "tensors from", start, flush=True)
    B = 128
    w = np.where(y <= 1, 2., 1.); w /= w.sum()
    steps = int(epochs * len(y) / B)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.03)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.15)
    ema = {k: v.clone().float() for k, v in net.state_dict().items()}
    dl = iter(DataLoader(Cuts(x, y, np.random.choice(len(y), steps * B, p=w), True), B, num_workers=2, worker_init_fn=lambda i: np.random.seed(i + 1)))
    t0, run = time.time(), 0.
    net.train()
    for k in range(1, steps + 1):
        a, b = next(dl)
        loss = nn.functional.cross_entropy(net(a), b, label_smoothing=.05)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sched.step()
        d = min(.998, k / (k + 20))
        for n, v in net.state_dict().items():
            ema[n].mul_(d).add_(v.float(), alpha=1 - d)
        run += loss.item()
        if k % 100 == 0:
            print(f"{k}/{steps} loss {run / 100:.3f} {time.time() - t0:.0f} s", flush=True); run = 0.
        if k % 1000 == 0 or k == steps:
            torch.save({n: v.to(own[n].dtype) for n, v in ema.items()}, out)
    net.load_state_dict(torch.load(out, weights_only=True))
    for small in (0, 40, 24):
        print("faces of", small or "full", "pixels"); report(scores(net, vx, vy, small), vy)
