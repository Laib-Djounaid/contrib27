"""Train one run of the plan.  python -m c27.train --config configs/plan_reduit.yaml --run hard_cs --seed 0"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from .data import PlantSet, read_split
from .flops import model_gmacs
from .model import GuidedViT
from .utils import dump, load_cfg, seed_all


def get_run(cfg, name):
    for r in cfg["runs"]:
        if r["name"] == name:
            return {**cfg.get("run_defaults", {}), **r}
    raise SystemExit(f"run '{name}' not in config")


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); ok = n = 0
    for x, p, y in loader:
        x, p, y = x.to(dev, non_blocking=True), p.to(dev), y.to(dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            ok += (model(x, p).argmax(1) == y).sum().item()
        n += len(y)
    return ok / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test only")
    a = ap.parse_args()
    cfg, run = load_cfg(a.config), None
    run = get_run(cfg, a.run)
    seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = cfg["splits_dir"]
    classes = [c.strip() for c in open(os.path.join(sd, "classes.txt"), encoding="utf-8") if c.strip()]
    mk = dict(classes=classes, size=cfg["img_size"], mask_background=run.get("mask_background", False), kb=cfg.get("kb"))
    tr = PlantSet(read_split(os.path.join(sd, "train.csv")), train=True, seed=a.seed, **mk)
    va = PlantSet(read_split(os.path.join(sd, "val.csv")), train=False, **mk)
    dl = dict(batch_size=cfg["batch_size"], num_workers=cfg["workers"], pin_memory=True, persistent_workers=cfg["workers"] > 0)
    trl = torch.utils.data.DataLoader(tr, shuffle=True, drop_last=True, **dl)
    val = torch.utils.data.DataLoader(va, shuffle=False, **dl)
    model = GuidedViT(cfg["arch"], len(classes), cfg.get("pretrained", True), run["mode"], run.get("prior", "colour_shape"),
                      run.get("keep", 1.0), run.get("lam", 1.0), run.get("evit_layer", 3), run.get("eps", 0.1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    total = cfg["epochs"] * len(trl); warm = int(cfg.get("warmup_frac", 0.05) * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    tag = f"{a.run}_s{a.seed}"; odir = os.path.join(a.out, tag); os.makedirs(odir, exist_ok=True)
    log, best, step, t0 = [], -1.0, 0, time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        for x, p, y in trl:
            x, p, y = x.to(dev, non_blocking=True), p.to(dev), y.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(model(x, p), y, label_smoothing=cfg.get("label_smoothing", 0.1))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        acc = evaluate(model, val, dev)
        log.append({"epoch": ep, "loss": loss.item(), "val_acc": acc, "min": (time.time() - t0) / 60})
        print(json.dumps(log[-1]), flush=True)
        if acc > best:
            best = acc; torch.save({"model": model.state_dict(), "run": run, "classes": classes, "cfg": cfg}, os.path.join(odir, "best.pt"))
        if a.max_steps and step >= a.max_steps:
            break
    dump({"run": run, "seed": a.seed, "best_val_acc": best, "gmacs": model_gmacs(model, len(classes)), "log": log,
          "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}, os.path.join(odir, "train.json"))


if __name__ == "__main__":
    main()
