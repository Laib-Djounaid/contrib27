"""Evaluate a checkpoint.

python -m c27.evaluate --ckpt results/hard_cs_s0/best.pt --split data/splits/val.csv
python -m c27.evaluate --ckpt ... --split data/splits/plantdoc_test.csv --sealed   (only after prereg/LOCK exists)
python -m c27.evaluate --ckpt ... --lesion data/splits/plantseg.csv              (attention inside lesion)
python -m c27.evaluate --ckpt ... --latency
"""
import argparse
import csv
import hashlib
import os
import time

import numpy as np
import torch
from PIL import Image

from .data import PlantSet, read_split, _center
from .flops import model_gmacs
from .model import GuidedViT
from .priors import compute_priors
from .utils import dump

PREREG, LOCK = "prereg/PREREGISTRATION.md", "prereg/LOCK"


def check_seal():
    if not os.path.exists(LOCK):
        raise SystemExit("Sealed set refused: run scripts/lock_prereg.py first (freezes the pre-registration).")
    h = hashlib.sha256(open(PREREG, "rb").read()).hexdigest()
    if open(LOCK).read().split()[0] != h:
        raise SystemExit("PREREGISTRATION.md changed after locking: sealed set refused.")
    with open("prereg/openings.log", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


def load(ckpt, dev):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    r, cfg = c["run"], c["cfg"]
    m = GuidedViT(cfg["arch"], len(c["classes"]), False, r["mode"], r.get("prior", "colour_shape"),
                  r.get("keep", 1.0), r.get("lam", 1.0), r.get("evit_layer", 3), r.get("eps", 0.1))
    m.load_state_dict(c["model"]); return m.to(dev).eval(), c


@torch.no_grad()
def accuracy(m, c, split, dev, label_map=None):
    items = read_split(split)
    if label_map:  # evaluate only on classes shared with training
        items = [(p, label_map[l]) for p, l in items if l in label_map]
    cfg, r = c["cfg"], c["run"]
    ds = PlantSet(items, c["classes"], False, cfg["img_size"], mask_background=r.get("mask_background", False), kb=cfg.get("kb"))
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], num_workers=cfg["workers"])
    ys, ps = [], []
    for x, p, y in dl:
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            ps.append(m(x.to(dev), p.to(dev)).argmax(1).cpu()); ys.append(y)
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    f1 = [2 * ((p == k) & (y == k)).sum() / max((p == k).sum() + (y == k).sum(), 1) for k in np.unique(y)]
    return {"n": len(y), "acc": float((y == p).mean()), "macro_f1": float(np.mean(f1)), "pred": p.tolist(), "true": y.tolist()}


@torch.no_grad()
def lesion_share(m, c, csv_path, dev):
    """CSV columns path,mask. Full-token modes: share of CLS attention on lesion patches.
    Token-selection modes (hard/random): share of kept patches touching the lesion."""
    cfg, r, out = c["cfg"], c["run"], []
    for row in csv.DictReader(open(csv_path, encoding="utf-8")):
        img = np.asarray(_center(Image.open(row["path"]).convert("RGB"), cfg["img_size"]))
        msk = np.asarray(_center(Image.open(row["mask"]).convert("L"), cfg["img_size"])) > 0
        g = cfg["img_size"] // 16
        lp = torch.from_numpy(msk.reshape(g, 16, g, 16).mean((1, 3)).flatten() > 0)
        pri = compute_priors(img, 16, cfg.get("kb"))
        from .data import PRIOR_ORDER, MEAN, STD
        p = torch.from_numpy(np.stack([pri[k] for k in PRIOR_ORDER]))[None].to(dev)
        x = torch.from_numpy(((img / 255.0 - MEAN) / STD).transpose(2, 0, 1).astype(np.float32))[None].to(dev)
        if r["mode"] in ("hard", "random"):
            n = lp.numel(); k = m._k(n)
            sc = p[0, m.pidx].flatten() if r["mode"] == "hard" else torch.rand(n, device=dev)
            idx = sc.topk(k).indices.cpu()
            out.append({"kept_in_lesion": float(lp[idx].float().mean()), "lesion_recall": float(lp[idx].sum() / max(lp.sum(), 1))})
        elif r["mode"] != "evit":
            a = m.attention_maps(x, p)[0].cpu()
            out.append({"attn_in_lesion": float(a[lp].sum() / a.sum()), "lesion_area": float(lp.float().mean())})
    keys = out[0].keys() if out else []
    return {k: float(np.mean([o[k] for o in out])) for k in keys} | {"n": len(out)}


@torch.no_grad()
def latency(m, c, dev, iters=200):
    s = c["cfg"]["img_size"]; img = (np.random.rand(s, s, 3) * 255).astype(np.uint8)
    t = []
    for _ in range(50):
        t0 = time.perf_counter(); compute_priors(img); t.append(time.perf_counter() - t0)
    from .data import PRIOR_ORDER
    pri = compute_priors(img); p = torch.from_numpy(np.stack([pri[k] for k in PRIOR_ORDER]))[None].to(dev)
    x = torch.randn(1, 3, s, s, device=dev); lat = []
    for i in range(iters + 20):
        if dev.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); m(x, p)
        if dev.type == "cuda": torch.cuda.synchronize()
        if i >= 20: lat.append(time.perf_counter() - t0)
    return {"model_ms_median": 1e3 * float(np.median(lat)), "model_ms_p95": 1e3 * float(np.percentile(lat, 95)),
            "prior_cpu_ms_median": 1e3 * float(np.median(t)), "gmacs": model_gmacs(m, len(c["classes"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split"); ap.add_argument("--label_map")
    ap.add_argument("--lesion"); ap.add_argument("--latency", action="store_true")
    ap.add_argument("--sealed", action="store_true")
    ap.add_argument("--name", default="eval")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.sealed: check_seal()
    m, c = load(a.ckpt, dev); res = {"ckpt": a.ckpt}
    if a.split:
        lm = dict(r.split(",", 1)[::-1] for r in open(a.label_map, encoding="utf-8").read().splitlines()[1:]) if a.label_map else None
        res["acc"] = accuracy(m, c, a.split, dev, lm)
    if a.lesion: res["lesion"] = lesion_share(m, c, a.lesion, dev)
    if a.latency: res["latency"] = latency(m, c, dev)
    dump(res, os.path.join(os.path.dirname(a.ckpt), f"{a.name}.json"))
    print({k: (v if k != "acc" else {kk: vv for kk, vv in v.items() if kk not in ("pred", "true")}) for k, v in res.items()})


if __name__ == "__main__":
    main()
