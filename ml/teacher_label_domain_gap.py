"""Teacher (ft8) soft labels for ml/data/domain_gap (21 Dec 2026): all pure/web rows and all rendered rows.

Train rows with people use these as their labels (the pipeline distills students from the teacher); rows without people
stay trusted all-zero negatives (negatives.jsonl). Test rows are NEVER labeled by the teacher (independent labels only);
the scores are written for them too, only for the agreement/error analysis. Same preprocessing as phone_view_pack.py
(resize 224, mean/std 0.5). Output: ml/data/domain_gap/teacher_scores.jsonl {id, t: [15 outputs ALL_OUT order]}.

    ml/.venv/Scripts/python -I ml/teacher_label_domain_gap.py
"""
import json
import os

import torch
import torchvision.transforms as T
from PIL import Image
from transformers import SiglipVisionModel

ROOT = "ml/data/domain_gap"
TEACHER = "ml/out/ft8/ft_last.pt"
ALL_OUT = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong",
           "z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up", "z_chest", "z_upper_arm", "z_knee"]


class Net(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.enc = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
        self.head = torch.nn.Linear(self.enc.config.hidden_size, n)

    def forward(self, x):
        return self.head(self.enc(pixel_values=x).pooler_output)


def main():
    rows = [json.loads(l) for l in open(f"{ROOT}/meta.jsonl", encoding="utf-8")]
    scr = {json.loads(l)["id"] for l in open(f"{ROOT}/screen.jsonl", encoding="utf-8")}
    rows = [dict(id=r["id"], path=r["path"]) for r in rows if r["id"] in scr]
    if os.path.exists(f"{ROOT}/rendered.jsonl"):
        rows += [dict(id=r["id"], path=r["path"]) for r in map(json.loads, open(f"{ROOT}/rendered.jsonl", encoding="utf-8"))]
    out = f"{ROOT}/teacher_scores.jsonl"
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    todo = [r for r in rows if r["id"] not in done and os.path.exists(r["path"])]
    print("to score:", len(todo), flush=True)
    sd = torch.load(TEACHER, map_location="cpu")
    sd = sd.get("model", sd)
    net = Net(sd["head.weight"].shape[0])
    net.load_state_dict(sd)
    net.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    with open(out, "a", encoding="utf-8", newline="\n") as f, torch.no_grad():
        for k in range(0, len(todo), 32):
            part = todo[k:k + 32]
            p = torch.sigmoid(net(torch.stack([tf(Image.open(r["path"]).convert("RGB")) for r in part]))).numpy()
            for r, b in zip(part, p):
                f.write(json.dumps(dict(id=r["id"], t=[round(float(v), 4) for v in b[:len(ALL_OUT)]])) + "\n")
            f.flush()
            if k % 320 == 0:
                print(k, "/", len(todo), flush=True)


if __name__ == "__main__":
    main()
