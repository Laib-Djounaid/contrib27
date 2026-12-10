"""Training-free diagnostic of the symptom priors against PlantSeg lesion masks (plantseg_dev only, never the sealed part).

For every prior: share of the prior mass inside the lesion, lesion recall when keeping the top 50% / 30% patches,
compared with chance (= lesion area / keep rate). Per disease too. Also writes an example figure (rule maps).

python scripts/prior_quality.py --csv data/splits/plantseg_dev.csv --out figures/priors
"""
import argparse, csv, os, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, "src")
from c27.data import _center  # noqa: E402
from c27.priors import compute_priors  # noqa: E402
from c27.viz import overlay  # noqa: E402

PRI = ["colour", "anomaly", "shape", "colour_shape", "spindle", "circular", "angular", "rings"]
S, G = 224, 14


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", default="data/splits/plantseg_dev.csv")
    ap.add_argument("--out", default="figures/priors"); ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--examples", nargs="*", default=["tomato early blight", "tomato septoria leaf spot", "corn northern leaf blight",
                                                     "bell pepper bacterial spot", "squash powdery mildew", "tomato mosaic virus"])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    if a.max: rows = rows[:a.max]
    stat = defaultdict(lambda: defaultdict(list)); ex = {}
    for r in rows:
        img = np.asarray(_center(Image.open(r["path"]).convert("RGB"), S))
        msk = np.asarray(_center(Image.open(r["mask"]).convert("L"), S)) > 0
        lp = msk.reshape(G, 16, G, 16).mean((1, 3)).flatten() > 0
        if lp.sum() == 0: continue
        p = compute_priors(img)
        for dz in ("ALL", r.get("disease", "?")):
            stat[dz]["area"].append(lp.mean())
            for k in PRI:
                m = p[k].flatten()
                stat[dz][k + "|mass"].append(m[lp].sum() / m.sum() if m.sum() > 0 else np.nan)
                for keep in (0.5, 0.3):
                    idx = np.argsort(-(m + 1e-6 * np.random.rand(m.size)))[: int(np.ceil(keep * m.size))]
                    stat[dz][f"{k}|rec{int(keep*100)}"].append(lp[idx].sum() / lp.sum())
        d = r.get("disease")
        if d in a.examples and d not in ex: ex[d] = (img, msk, p)
    # table
    lines = ["| a priori | masse dans la lésion | rappel lésion @50% | rappel @30% |", "|---|---|---|---|"]
    A = stat["ALL"]; area = np.mean(A["area"])
    lines.append(f"| hasard | {100*area:.1f} | 50.0 | 30.0 |")
    for k in PRI:
        lines.append(f"| {k} | {100*np.nanmean(A[k+'|mass']):.1f} | {100*np.mean(A[k+'|rec50']):.1f} | {100*np.mean(A[k+'|rec30']):.1f} |")
    lines += ["", "Par maladie (rappel @50%) :", "", "| maladie | n | " + " | ".join(PRI[:4]) + " |", "|---|---|" + "---|" * 4]
    for dz in sorted(k for k in stat if k != "ALL"):
        lines.append(f"| {dz} | {len(stat[dz]['area'])} | " + " | ".join(f"{100*np.mean(stat[dz][k+'|rec50']):.0f}" for k in PRI[:4]) + " |")
    md = "\n".join(lines); open(os.path.join(a.out, "prior_quality.md"), "w", encoding="utf-8").write(md + "\n"); print(md)
    # example figure: image | lesion | rule maps
    if ex:
        cols = ["image", "lésion annotée"] + PRI[:2] + PRI[4:] + ["colour_shape"]
        fig, axs = plt.subplots(len(ex), len(cols), figsize=(1.3 * len(cols), 1.4 * len(ex)), squeeze=False)
        for i, (d, (img, msk, p)) in enumerate(ex.items()):
            faded = (0.35 * img + 0.65 * 255).astype(np.uint8); faded[msk] = img[msk]
            panels = [img, faded] + [overlay(img, np.kron(p[k], np.ones((16, 16)))) for k in cols[2:]]
            for j, (ax, pan) in enumerate(zip(axs[i], panels)):
                ax.imshow(pan); ax.set_xticks([]); ax.set_yticks([])
                if i == 0: ax.set_title(cols[j], fontsize=7)
            axs[i][0].set_ylabel(d, fontsize=6.5)
        fig.tight_layout()
        for e in ("pdf", "png"): fig.savefig(os.path.join(a.out, f"F0_regles.{e}"), dpi=200, bbox_inches="tight")
    print("->", a.out)


if __name__ == "__main__":
    main()
