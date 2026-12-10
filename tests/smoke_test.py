"""CPU smoke test on synthetic leaves (no download, no pretrained weights): every mode trains 2 steps and evaluates.

python tests/smoke_test.py
"""
import csv, os, subprocess, sys

import numpy as np
from PIL import Image, ImageDraw

D = "data/splits_smoke"; IMGD = os.path.join(D, "img")
os.makedirs(IMGD, exist_ok=True)
rng = np.random.default_rng(0); classes = ["A___spindle", "B___circular"]; rows = []; seg = []
for i in range(16):
    c = i % 2
    im = Image.new("RGB", (256, 256), (200, 200, 190)); dr = ImageDraw.Draw(im)
    dr.ellipse((30, 50, 226, 206), fill=(40, 140, 40))
    m = Image.new("L", (256, 256), 0); dm = ImageDraw.Draw(m)
    for _ in range(3):
        x, y = rng.integers(70, 180, 2)
        box = (x - 18, y - 5, x + 18, y + 5) if c == 0 else (x - 8, y - 8, x + 8, y + 8)
        dr.ellipse(box, fill=(120, 80, 30)); dm.ellipse(box, fill=255)
    p = os.path.join(IMGD, f"{i}.png"); im.save(p); m.save(p.replace(".png", "_m.png"))
    rows.append((p, classes[c])); seg.append((p, p.replace(".png", "_m.png")))
for n in ("train", "val", "plantdoc_test"):
    with open(os.path.join(D, f"{n}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(("path", "label")); w.writerows(rows)
with open(os.path.join(D, "plantseg.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(("path", "mask")); w.writerows(seg)
open(os.path.join(D, "classes.txt"), "w").write("\n".join(classes) + "\n")
r = subprocess.run([sys.executable, "scripts/run_plan.py", "--config", "configs/smoke.yaml", "--out", "results_smoke", "--max_steps", "2"])
r2 = subprocess.run([sys.executable, "scripts/aggregate.py", "--results", "results_smoke", "--split", "val"])
print("SMOKE TEST", "OK" if r.returncode == 0 and r2.returncode == 0 else "FAILED")
sys.exit(r.returncode or r2.returncode)
