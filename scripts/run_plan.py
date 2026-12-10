"""Run every (run, seed) of a config, then evaluate on val + latency. Skips what is already done (resume-safe).

python scripts/run_plan.py --config configs/plan_reduit.yaml
python scripts/run_plan.py --config configs/plan_reduit.yaml --sealed     # ONCE, after scripts/lock_prereg.py
"""
import argparse, os, subprocess, sys

sys.path.insert(0, "src")
from c27.utils import load_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--out", default="results")
ap.add_argument("--sealed", action="store_true"); ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--only", nargs="*")
a = ap.parse_args()
cfg = load_cfg(a.config); sd = cfg["splits_dir"]
env = {**os.environ, "PYTHONPATH": os.pathsep.join(["src"] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))}
py = [sys.executable, "-m"]
for seed in cfg.get("seeds", [0]):
    for r in cfg["runs"]:
        if a.only and r["name"] not in a.only: continue
        d = os.path.join(a.out, f"{r['name']}_s{seed}"); ck = os.path.join(d, "best.pt")
        if not os.path.exists(os.path.join(d, "train.json")):
            subprocess.run(py + ["c27.train", "--config", a.config, "--run", r["name"], "--seed", str(seed), "--out", a.out,
                                 "--max_steps", str(a.max_steps)], check=True, env=env)
        if not os.path.exists(os.path.join(d, "val.json")):
            subprocess.run(py + ["c27.evaluate", "--ckpt", ck, "--split", f"{sd}/val.csv", "--latency", "--name", "val"], check=True, env=env)
        if os.path.exists(f"{sd}/plantseg.csv") and not os.path.exists(os.path.join(d, "lesion.json")):
            subprocess.run(py + ["c27.evaluate", "--ckpt", ck, "--lesion", f"{sd}/plantseg.csv", "--name", "lesion"], check=True, env=env)
        if a.sealed and not os.path.exists(os.path.join(d, "sealed.json")):
            subprocess.run(py + ["c27.evaluate", "--ckpt", ck, "--split", f"{sd}/plantdoc_test.csv", "--sealed", "--name", "sealed"], check=True, env=env)
        if a.sealed and os.path.exists(f"{sd}/plantseg_ood.csv") and not os.path.exists(os.path.join(d, "sealed_plantseg.json")):
            subprocess.run(py + ["c27.evaluate", "--ckpt", ck, "--split", f"{sd}/plantseg_ood.csv", "--sealed", "--name", "sealed_plantseg"], check=True, env=env)
print("done")
