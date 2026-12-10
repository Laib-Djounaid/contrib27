"""Accuracy-vs-compute sweep (the efficiency figure). Cheap: evaluation only, no training.

For every seed:
  trained hard_* / random* checkpoints   -> re-evaluated at keep in KEEPS
  plain 'vit' checkpoint, training-free  -> colour top-k (GPU prior), random top-k, ToMe(r) and lower input resolutions
python scripts/sweep.py --results results --split data/splits/val.csv
"""
import argparse, glob, json, os, re, sys

import torch

sys.path.insert(0, "src")
from c27.evaluate import accuracy, latency, load  # noqa: E402

KEEPS = [0.2, 0.3, 0.4, 0.5, 0.7]
TOME_R = [4, 8, 13, 16]
RES = [112, 160, 192]

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results"); ap.add_argument("--split", default="data/splits/val.csv")
ap.add_argument("--tag", default="val"); ap.add_argument("--lat_iters", type=int, default=50)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_one(ck, override, name):
    out = os.path.join(os.path.dirname(ck), f"sweep_{a.tag}_{name}.json")
    if os.path.exists(out):
        return
    m, c = load(ck, dev, override)
    r = {"override": override, "acc": accuracy(m, c, a.split, dev), "latency": latency(m, c, dev, a.lat_iters)}
    r["acc"].pop("pred"); r["acc"].pop("true")
    json.dump(r, open(out, "w"), indent=1)
    print(name, os.path.dirname(ck), f"acc={r['acc']['acc']:.4f} gmacs={r['latency']['gmacs']:.2f}", flush=True)


for d in sorted(glob.glob(os.path.join(a.results, "*_s*"))):
    name = re.sub(r"_s\d+$", "", os.path.basename(d)); ck = os.path.join(d, "best.pt")
    if not os.path.exists(ck):
        continue
    mode = json.load(open(os.path.join(d, "train.json")))["run"]["mode"]
    if mode in ("hard", "random"):
        for k in KEEPS:
            run_one(ck, {"keep": k}, f"keep{int(k*100)}")
    if name == "vit":  # training-free plug-ins on the plain fine-tuned ViT
        for k in KEEPS:
            run_one(ck, {"mode": "hard", "prior": "colour", "keep": k}, f"tf_colour{int(k*100)}")
            run_one(ck, {"mode": "random", "keep": k}, f"tf_random{int(k*100)}")
        for r in TOME_R:
            run_one(ck, {"mode": "tome", "tome_r": r}, f"tf_tome{r}")
        for s in RES:
            run_one(ck, {"img_size": s}, f"tf_res{s}")
print("done")
