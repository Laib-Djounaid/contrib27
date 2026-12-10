"""Summarise results/: mean +- sd over seeds, and paired bootstrap CI of accuracy difference vs the 'vit' baseline.

python scripts/aggregate.py --results results --split val      (or --split sealed)
"""
import argparse, glob, json, os, re
from collections import defaultdict

import sys

import numpy as np
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); ap.add_argument("--split", default="val")
ap.add_argument("--baseline", default="vit"); ap.add_argument("--B", type=int, default=2000)
a = ap.parse_args()
R = defaultdict(list)
for d in sorted(glob.glob(os.path.join(a.results, "*_s*"))):
    name, seed = re.match(r"(.+)_s(\d+)$", os.path.basename(d)).groups()
    e = {}
    for k in (a.split, "val", "lesion"):
        f = os.path.join(d, f"{k}.json")
        if os.path.exists(f): e[k] = json.load(open(f, encoding="utf-8"))
    if a.split in e: R[name].append(e)


def correct(runs):  # per-image correctness averaged over seeds
    return np.mean([np.array(r[a.split]["acc"]["pred"]) == np.array(r[a.split]["acc"]["true"]) for r in runs], 0)


base = correct(R[a.baseline]) if a.baseline in R else None
rng = np.random.default_rng(0); rows = []
for name, runs in sorted(R.items()):
    acc = [r[a.split]["acc"]["acc"] for r in runs]; f1 = [r[a.split]["acc"]["macro_f1"] for r in runs]
    lat = runs[0].get("val", {}).get("latency", {})
    les = runs[0].get("lesion", {}).get("lesion", {})
    row = {"run": name, "seeds": len(runs), "acc": f"{100*np.mean(acc):.2f} ± {100*np.std(acc):.2f}",
           "macroF1": f"{100*np.mean(f1):.2f}", "GMACs": f"{lat.get('gmacs', float('nan')):.2f}",
           "ms_med": f"{lat.get('model_ms_median', float('nan')):.2f}", "ms_p95": f"{lat.get('model_ms_p95', float('nan')):.2f}",
           "prior_ms": f"{lat.get('prior_cpu_ms_median', float('nan')):.1f}",
           "lesion": ", ".join(f"{k}={v:.3f}" for k, v in les.items() if k != "n")}
    if base is not None and name != a.baseline:
        c = correct(runs); n = len(c); diff = c - base
        bs = [diff[rng.integers(0, n, n)].mean() for _ in range(a.B)]
        row["Δacc vs " + a.baseline] = f"{100*diff.mean():+.2f} [{100*np.percentile(bs, 2.5):+.2f}, {100*np.percentile(bs, 97.5):+.2f}]"
    rows.append(row)
cols = list(dict.fromkeys(k for r in rows for k in r))
md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows)
open(os.path.join(a.results, f"summary_{a.split}.md"), "w", encoding="utf-8").write(md + "\n")
print(md)
