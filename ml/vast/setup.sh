#!/bin/bash
# On the rented machine, once: programs, folders, the public networks. Ends with "ready".
set -e; export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null; apt-get install -y -qq rsync curl tmux >/dev/null
pip install --break-system-packages -q timm==1.0.30 transformers==5.20.2 pyarrow scipy pillow scikit-learn sentencepiece protobuf 2>&1 | tail -1
mkdir -p /kaggle/input /kaggle/working /root/out /root/app
python - <<'P'
from transformers import AutoModel, AutoProcessor, SiglipVisionModel
for n in ("google/siglip-base-patch16-224", "google/siglip2-base-patch16-224", "google/siglip2-base-patch16-384"): SiglipVisionModel.from_pretrained(n)
AutoModel.from_pretrained("google/siglip-base-patch16-224"); AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0), [bool(torch.randn(9, 9, device=f"cuda:{i}").sum().isfinite()) for i in range(torch.cuda.device_count())])
P
nproc; free -g | sed -n 2p; df -h / | tail -1; echo ready
