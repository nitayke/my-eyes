"""One teacher network out of several (25 Dec 2026): the mean of the weights of networks that were fine-tuned from the same public network, with a part of this public network itself in it.
Two such networks (one of each family, SigLIP and SigLIP 2) cover no more than the five separate teachers at the same recall (ml/RESULTS.md) and cost two fifths of the time.

A spec: 'ft11*3+ft13*3+lp2_raw*2'. Names: a fine-tuned teacher (ft11), a public network with the linear layer of ml/probe_teacher.py (lp2: it reads the direction of the vector, key `unit`; alone only), and the same with
a plain layer for the usual length of a vector (lp2_raw: for averages). The layers are in probe_heads.pt; the public weights come from Hugging Face.

    ml/.venv/Scripts/python ml/merge_teachers.py OUT.pt SPEC      # with the teachers' files on this PC (WHERE below)
"""
import os
import sys

import torch

WHERE = {"ft8": "ml/out/ft8/ft_last.pt", "ft10": "ml/out/ft10_kaggle/ft_last.pt", "ft11": "ml/out/ft11_kaggle/ft_last.pt", "ft12": "ml/out/ft12_kaggle/ft12/ft_last.pt", "ft13": "ml/out/ft12_kaggle/ft13/ft_last.pt",
         **{f"ft{k}": f"ml/out/ft14_kaggle/ft{k}/ft_last.pt" for k in range(14, 19)},
         **{f"ft{k}": f"ml/out/ft{k}_vast/ft_last.pt" for k in (19, 20)}}  # guide v9 (28 Dec 2026)
HEADS = "ml/out/ft14_inputs/probe_heads.pt"


def load(path):
    v = torch.load(path, map_location="cpu", mmap=True)
    return dict(v.get("model", v))


def public(name, heads):
    h, raw = torch.load(heads, map_location="cpu")[name.removesuffix("_raw")], name.endswith("_raw")
    file = h.get("file", "")
    if file and os.path.exists(file):  # its picture half, on this PC
        sd = {k: v for k, v in load(file).items() if k.startswith("enc.")}
    else:
        from transformers import SiglipVisionModel
        sd = {f"enc.{k}": v for k, v in SiglipVisionModel.from_pretrained(h["model"]).state_dict().items()}
    sd["head.weight"], sd["head.bias"] = h["weight"] * (h["unit"] / h["usual"] if raw else 1.0), h["bias"]
    if not raw:
        sd["unit"] = torch.tensor(float(h["unit"]))
    return sd


def mean(spec, get):
    """get(name) -> the weights of one network."""
    parts = [(v.split("*")[0], float(v.split("*")[1]) if "*" in v else 1.0) for v in spec.split("+")]
    total, out = sum(w for _, w in parts), {}
    for i, (n, w) in enumerate(parts):
        sd = get(n)
        if len(parts) == 1:
            return {k: v.clone() for k, v in sd.items()}
        if "unit" in sd:
            raise SystemExit(f"{n} reads directions and cannot be averaged with others: {n}_raw")
        if i and set(sd) != set(out):
            raise SystemExit(f"{n}: other weights than the ones before it: {sorted(set(sd) ^ set(out))[:4]}")
        for k, v in sd.items():
            if not v.is_floating_point():
                out[k] = v
            elif i:
                out[k] += v.float() * (w / total)
            else:
                out[k] = v.float() * (w / total)
    return out


def build(spec, get, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(mean(spec, get), path)
    return path


if __name__ == "__main__":
    print(build(sys.argv[2], lambda n: load(WHERE[n]) if n in WHERE else public(n, HEADS), sys.argv[1]), sys.argv[2])
