"""Rebuild a teacher checkpoint from the 4x smaller file of ml/kaggle_q8 (int8 per output row): unpack_q8.py ml/out/ft11_kaggle/ft11_q8.npz ml/out/ft11_kaggle/ft_last.pt"""
import sys

import numpy as np
import torch

src, dst = sys.argv[1:3]
z, sd = np.load(src), {}
for k in z.files:
    if k.endswith("|q"):
        q = z[k]
        sd[k[:-2]] = torch.from_numpy((q.reshape(len(q), -1).astype(np.float32) * z[k[:-2] + "|s"][:, None]).reshape(q.shape))
    elif not k.endswith("|s"):
        sd[k] = torch.from_numpy(np.array(z[k]))
torch.save(sd, dst)
print(len(sd), "tensors ->", dst)
