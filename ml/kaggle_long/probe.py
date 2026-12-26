"""python probe.py ROWS.json PACKS START.pt, on a T4: which gradients of the long training are not finite, for each part of the loss, compiled and not, and how many of 40 real steps are taken.
Written on 26 Dec 2026, when f31 had skipped every one of 26,000 steps in silence. ml/kaggle_long/f31.py test runs it."""
import io
import json
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

import train_long as tl
import train_student as ts
from train_tpu import Features

rows, packs, start = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
random.Random(0).shuffle(rows)
xs, wh, N = [], [], 256
for r in rows:
    if len(xs) == N:
        break
    if not r.get("img"):
        continue
    f, at, size = r["img"]
    with open(f"{packs}/{f}", "rb") as g:
        g.seek(at)
        im = Image.open(io.BytesIO(g.read(size))).convert("RGB")
    s = ts.SIZE / max(im.size)
    w, h = max(1, round(im.width * s)), max(1, round(im.height * s))
    c = np.zeros((ts.SIZE, ts.SIZE, 3), np.uint8)
    c[:h, :w] = np.asarray(im.resize((w, h)))
    xs.append(torch.from_numpy(c).permute(2, 0, 1))
    wh.append((w, h))
dev = torch.device("cuda:0")
x, wh = (torch.stack(xs).to(dev).float() / 255).to(memory_format=torch.channels_last), torch.tensor(wh, device=dev)
torch.manual_seed(0)
t, tt, y = torch.randn(N, 2304, device=dev), torch.randn(N, 49, 768, device=dev), torch.rand(N, len(ts.TARGETS), device=dev)
print("probe: pictures", tuple(x.shape), torch.__version__, torch.cuda.get_device_name(0), flush=True)


class Amax(tl.Student):
    """As the trainer was until 26 Dec 2026: compiled in float16, the gradient of amax is not finite."""

    def forward(self, x, wh):
        n = self.net
        x = (x - n.mean) / n.std
        if self.black:
            x = x + (torch.rand(len(x), 3, 1, 1, device=x.device, dtype=x.dtype) * 2 - 1) * self.black
        f = n.backbone.forward_features(x)
        h = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
        return n.head(h), h, tl.at_photo(f, wh) if self.patch else None


def fresh(kind):
    net = ts.Net("mv4s", pretrained=False)
    sd = torch.load(start, map_location="cpu", weights_only=False)
    net.load_state_dict(sd)
    net = net.to(dev, memory_format=torch.channels_last).train()
    st = (Amax if "amax" in kind else tl.Student)(net, (1,), 0.05)
    return net, torch.compile(st) if "compiled" in kind else st, Features(net.head[0].in_features, 2304).to(dev), Features(net.head[0].in_features // 2, 768).to(dev)


for kind in ("plain", "compiled", "compiled, amax"):
    t0 = time.time()
    try:
        net, run, feat, tok = fresh(kind)

        def losses():
            with torch.autocast("cuda", dtype=torch.float16):
                z, h, f = run(x, wh)
            return torch.nn.functional.binary_cross_entropy_with_logits(z.float(), y), 10 * feat(h, t), 5 * tok(f.flatten(0, 1), tt.flatten(0, 1))

        for scale in (16384.0, 256.0, 1.0):
            for k, name in enumerate(("outputs", "features", "patches")):
                for m in (net, feat, tok):
                    m.zero_grad(set_to_none=True)
                v = losses()[k]
                (scale * v).backward()
                bad = [n for n, p in net.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
                print(f"probe {kind:15s} scale {scale:7.0f} {name:9s} loss {float(v):7.3f}: {len(bad)} of {len(list(net.parameters()))} gradients not finite", bad[:2], bad[-3:], f"{time.time() - t0:.0f} s", flush=True)
        opt = torch.optim.AdamW([p for m in (net, feat, tok) for p in m.parameters()], lr=5e-4, weight_decay=0.02, fused=True)
        scaler, first = torch.amp.GradScaler(), None
        for k in range(40):
            if k == 10:
                torch.cuda.synchronize()
                t1 = time.time()
            ls = losses()
            first = first or [round(float(v), 3) for v in ls]
            scaler.scale(sum(ls)).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(f"probe {kind:15s} 40 steps: taken {max(int(v['step']) for v in opt.state.values())}, scale {scaler.get_scale():g}, losses {first} -> {[round(float(v), 3) for v in ls]}, {1000 * (time.time() - t1) / 30:.0f} ms a step of {N}", flush=True)
    except Exception as e:  # noqa: BLE001  the next settings still tell something
        print("probe", kind, "failed:", repr(e)[:400], flush=True)
