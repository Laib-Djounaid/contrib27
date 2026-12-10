"""Heat-map figures: does attention land on the lesion?

One row per image:  image | lesion mask (if any) | symptom prior (+ dominant rule) | one panel per checkpoint.
Full-token models (vit, soft, gate, perhead, bgmask): attention rollout overlaid as a heat map.
Token-selection models (hard, random): kept patches shown, discarded patches greyed out.

python scripts/make_heatmaps.py --ckpts results/vit_s0/best.pt results/soft_cs_s0/best.pt results/hard_cs_s0/best.pt \
       --csv data/splits/plantseg.csv --n 12 --out figures/heatmaps
(--csv can also be a path,label split such as data/splits/val.csv: the mask column is then skipped)
"""
import argparse, csv, os, random, sys

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "src")
from c27.data import MEAN, PRIOR_ORDER, STD, _center  # noqa: E402
from c27.evaluate import load  # noqa: E402
from c27.priors import SHAPE_RULES, compute_priors  # noqa: E402
from c27.viz import overlay  # noqa: E402

S = 224


def heat(img, m):
    m = cv2.resize((m - m.min()) / (m.max() - m.min() + 1e-8), (S, S), interpolation=cv2.INTER_CUBIC)
    return overlay(img, m)  # single-hue sequential ramp (no rainbow)


def kept(img, idx, g):
    keep = np.zeros(g * g, bool); keep[idx] = True
    m = cv2.resize(keep.reshape(g, g).astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)[..., None]
    grey = (0.3 * img.mean(-1, keepdims=True) + 140).astype(np.uint8).repeat(3, -1)
    out = np.where(m, img, grey)
    for k in range(1, g):  # patch grid
        out[:, k * S // g] = out[:, k * S // g] // 2 + 60; out[k * S // g] = out[k * S // g] // 2 + 60
    return out


def label(panel, text):
    p = np.full((S + 22, S, 3), 255, np.uint8); p[22:] = panel
    cv2.putText(p, text[:30], (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True); ap.add_argument("--csv", required=True)
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="figures/heatmaps")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load(c, dev) for c in a.ckpts]
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    random.Random(a.seed).shuffle(rows); rows = rows[:a.n]
    g = S // 16; grid = []; share = {c: [] for c in a.ckpts}
    for r in rows:
        img = np.asarray(_center(Image.open(r["path"]).convert("RGB"), S))
        pri = compute_priors(img, 16, models[0][1]["cfg"].get("kb"))
        p = torch.from_numpy(np.stack([pri[k] for k in PRIOR_ORDER]))[None].to(dev)
        x = torch.from_numpy(((img / 255.0 - MEAN) / STD).transpose(2, 0, 1).astype(np.float32))[None].to(dev)
        dom = max(SHAPE_RULES, key=lambda k: pri[k].sum())
        panels = [label(img, os.path.basename(os.path.dirname(r["path"])) or "image")]
        lp = None
        if "mask" in r:
            msk = np.asarray(_center(Image.open(r["mask"]).convert("L"), S)) > 0
            lp = msk.reshape(g, 16, g, 16).mean((1, 3)).flatten() > 0
            ov = (0.35 * img + 0.65 * 255).astype(np.uint8); ov[msk] = img[msk]  # lesion kept, rest faded
            panels.append(label(ov, "lesion annotee (PlantSeg)"))
        panels.append(label(heat(img, pri["colour_shape"]), f"prior | regle: {dom if pri[dom].sum() > 0 else 'aucune'}"))
        for c, (m, ck) in zip(a.ckpts, models):
            name = os.path.basename(os.path.dirname(c)); mode = ck["run"]["mode"]
            if mode in ("hard", "random"):
                idx = m.kept_patches(x, p)[0].cpu().numpy(); panels.append(label(kept(img, idx, g), f"{name} (gardes)"))
                if lp is not None: share[c].append(lp[idx].mean())
            elif mode in ("evit", "tome") or ck["run"].get("img_size", S) != S:  # no per-patch map at 224
                continue
            else:
                att = m.attention_rollout(x, p)[0].cpu().numpy()
                panels.append(label(heat(img, att.reshape(g, g)), f"{name} (attention)"))
                if lp is not None: share[c].append(att[lp].sum() / att.sum())
        row = np.concatenate([np.pad(q, ((0, 0), (0, 4), (0, 0)), constant_values=255) for q in panels], 1)
        grid.append(row); Image.fromarray(row).save(os.path.join(a.out, f"{len(grid):02d}.png"))
    Image.fromarray(np.concatenate(grid, 0)).save(os.path.join(a.out, "grid.png"))
    for c, v in share.items():
        if v: print(f"{c}: part dans la lesion = {np.mean(v):.3f} (n={len(v)})")
    print("figures ->", a.out)


if __name__ == "__main__":
    main()
