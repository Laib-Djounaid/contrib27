"""All result figures + LaTeX tables of the article, from results/ (after run_plan.py).

python scripts/make_figures.py --split val            (development)
python scripts/make_figures.py --split sealed         (PlantDoc, after unsealing)
python scripts/make_figures.py --split sealed_plantseg
-> figures/<split>/{F1_pareto,F2_ablation,F3_par_classe,F4_lesion,F5_courbes}.{pdf,png} + tables/<split>_main.tex

Every figure has a table twin (tables/) and direct labels; colours = prior family, marker = injection mode.
"""
import argparse, glob, json, os, re, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "src")
from c27.viz import CONTROL, MODE_LABEL, MODE_MARKER, PRIOR_COLOR, PRIOR_LABEL, family, style  # noqa: E402

FAILURE = ("powdery_mildew", "mosaic", "yellow_leaf_curl")  # no discrete brown lesion -> H3/H4
ABL_PRIORS = ["colour", "shape", "colour_shape", "anomaly"]
ABL_RUNS = {("hard", "colour"): "hard_colour", ("hard", "shape"): "hard_shape", ("hard", "colour_shape"): "hard_cs",
            ("hard", "anomaly"): "hard_anom", ("soft", "colour"): "soft_colour", ("soft", "shape"): "soft_shape",
            ("soft", "colour_shape"): "soft_cs", ("soft", "anomaly"): "soft_anom"}


def load(results, split):
    R = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(results, "*_s*"))):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, "train.json")):
            continue
        e = {"train": json.load(open(os.path.join(d, "train.json"), encoding="utf-8"))}
        for k in (split, "val", "lesion"):
            f = os.path.join(d, f"{k}.json")
            if os.path.exists(f):
                e[k] = json.load(open(f, encoding="utf-8"))
        R[m.group(1)].append(e)
    return R


def correct(runs, split):
    return np.mean([np.array(r[split]["acc"]["pred"]) == np.array(r[split]["acc"]["true"]) for r in runs if split in r], 0)


def boot(diff, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(diff)
    bs = [diff[rng.integers(0, n, n)].mean() for _ in range(B)]
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--split", default="val")
    ap.add_argument("--classes", default=None, help="classes.txt (default: <splits_dir>/classes.txt from the checkpoint config)")
    ap.add_argument("--out", default="figures"); ap.add_argument("--tables", default="tables")
    ap.add_argument("--sweep_tag", default="val")
    a = ap.parse_args()
    R = load(a.results, a.split)
    R = {k: v for k, v in R.items() if any(a.split in r for r in v)}
    if not R:
        raise SystemExit(f"no '{a.split}.json' found in {a.results}")
    out = os.path.join(a.out, a.split); os.makedirs(out, exist_ok=True); os.makedirs(a.tables, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    info = {k: v[0]["train"]["run"] for k, v in R.items()}
    acc = {k: np.array([r[a.split]["acc"]["acc"] for r in v if a.split in r]) * 100 for k, v in R.items()}
    base = correct(R["vit"], a.split) if "vit" in R else None
    delta = {k: [x * 100 for x in boot(correct(v, a.split) - base)] for k, v in R.items() if base is not None and k != "vit"}
    gm = {k: v[0]["train"].get("gmacs", np.nan) for k, v in R.items()}

    # F1: accuracy vs compute (one axis each; no dual axis)
    fig, ax = plt.subplots(figsize=(5.2, 3.6)); style(ax)
    for k in R:
        fam, mode = family(info[k])
        c = CONTROL if fam == "control" else PRIOR_COLOR[fam]
        ax.errorbar(gm[k], acc[k].mean(), yerr=acc[k].std(), fmt=MODE_MARKER.get(mode, "s"), color=c, ms=7,
                    mec="white", mew=1, elinewidth=1, capsize=0)
    groups = defaultdict(list)  # one label per location: coincident runs share it
    yr = max(1e-9, max(v.mean() for v in acc.values()) - min(v.mean() for v in acc.values()))
    for k in R:
        groups[(round(gm[k], 2), round(acc[k].mean() / (0.02 * yr)))].append(k)
    for ks in groups.values():
        ax.annotate(", ".join(sorted(ks)), (gm[ks[0]], acc[ks[0]].mean()), xytext=(6, 4), textcoords="offset points", fontsize=6.5, color="#333333")
    ax.set_xlabel("GMACs par image (analytique)"); ax.set_ylabel(f"Précision top-1 (%) — {a.split}")
    h = [plt.Line2D([], [], color=PRIOR_COLOR[p], marker="o", ls="", label=PRIOR_LABEL[p]) for p in ABL_PRIORS]
    h += [plt.Line2D([], [], color=CONTROL, marker="s", ls="", label="contrôles")]
    h += [plt.Line2D([], [], color="#555555", marker=MODE_MARKER[m], ls="", mfc="none", label=MODE_LABEL[m]) for m in ("hard", "soft", "random", "evit")]
    ax.legend(handles=h, fontsize=6.5, frameon=False, loc="best", ncol=2)
    save(fig, out, "F1_pareto")

    # F2: ablation colour / shape / colour x shape / anomaly, hard vs soft, delta vs plain ViT with 95% CI
    if delta:
        fig, ax = plt.subplots(figsize=(5.2, 3.2)); style(ax)
        x = np.arange(len(ABL_PRIORS)); w = 0.36
        for j, mode in enumerate(("hard", "soft")):
            for i, p in enumerate(ABL_PRIORS):
                k = ABL_RUNS[(mode, p)]
                if k not in delta:
                    continue
                d, lo, hi = delta[k]
                xi = x[i] + (j - 0.5) * (w + 0.02)
                ax.bar(xi, d, w, color=PRIOR_COLOR[p], hatch="////" if mode == "hard" else None, edgecolor="white", linewidth=0)
                ax.errorbar(xi, d, yerr=[[d - lo], [hi - d]], color="#333333", elinewidth=1, capsize=2)
        ax.axhline(0, color="#333333", lw=0.8)
        refs = []
        for ref, ls, lab in (("random50", "--", "contrôle : hasard 50 %"), ("bgmask", ":", "contrôle : suppression du fond")):
            if ref in delta:
                ax.axhline(delta[ref][0], color=CONTROL, ls=ls, lw=1)
                refs.append(plt.Line2D([], [], color=CONTROL, ls=ls, lw=1, label=lab))
        ax.set_xticks(x, [PRIOR_LABEL[p].replace(" ", chr(10), 1) for p in ABL_PRIORS])
        ax.set_ylabel("Δ précision vs ViT (points, IC 95 %)")
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#bbbbbb", hatch="////", ec="white", label="dur (50 % des patches)"),
                           plt.Rectangle((0, 0), 1, 1, fc="#bbbbbb", label="doux (biais d'attention)")] + refs, fontsize=7, frameon=False)
        save(fig, out, "F2_ablation")

    # F3: per-class delta vs ViT (where does the prior help / hurt?), failure classes flagged
    cls_path = a.classes or os.path.join(R["vit"][0]["train"].get("splits_dir", "data/splits") if "vit" in R else "data/splits", "classes.txt")
    if base is not None and os.path.exists(cls_path):
        classes = [c.strip() for c in open(cls_path, encoding="utf-8") if c.strip()]
        y = np.array(R["vit"][0][a.split]["acc"]["true"])
        show = [k for k in ("soft_colour", "soft_cs", "soft_anom") if k in R]
        ks = [c for c in np.unique(y) if (y == c).sum() >= 5]
        if show and ks:
            dpc = {k: {c: 100 * (correct(R[k], a.split)[y == c].mean() - base[y == c].mean()) for c in ks} for k in show}
            order = sorted(ks, key=lambda c: dpc[show[-1]][c])
            fig, ax = plt.subplots(figsize=(5.4, 0.22 * len(order) + 1)); style(ax)
            fam_of = {k: family(info[k])[0] for k in show}
            for j, k in enumerate(show):
                ax.scatter([dpc[k][c] for c in order], np.arange(len(order)) + (j - 1) * 0.22, s=14,
                           color=PRIOR_COLOR[fam_of[k]], label=f"{k} ({PRIOR_LABEL[fam_of[k]]})", zorder=3)
            labs = []
            for c in order:
                nm = classes[c].replace("___", " · ").replace("_", " ")
                labs.append(("▲ " if any(f in classes[c].lower() for f in FAILURE) else "") + f"{nm} (n={(y == c).sum()})")
            ax.set_yticks(np.arange(len(order)), labs, fontsize=6.5)
            ax.axvline(0, color="#333333", lw=0.8)
            ax.set_xlabel("Δ précision par classe vs ViT (points)  —  ▲ = maladie sans lésion brune nette")
            ax.legend(fontsize=6.5, frameon=False, loc="lower right")
            save(fig, out, "F3_par_classe")

    # F4: where does attention go? (from lesion.json; PlantSeg masks)
    L = {k: [r["lesion"]["lesion"] for r in v if "lesion" in r and r["lesion"].get("lesion", {}).get("n", 0)] for k, v in R.items()}
    full = [k for k in L if L[k] and "attn_in_lesion" in L[k][0]]
    sel = [k for k in L if L[k] and "lesion_recall" in L[k][0]]
    if full or sel:
        fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8), gridspec_kw={"width_ratios": [max(len(full), 1), max(len(sel), 1)]})
        for ax, ks, key, ttl in ((axs[0], full, "attn_in_lesion", "Part de l'attention (rollout) dans la lésion"),
                                 (axs[1], sel, "lesion_recall", "Part de la lésion couverte par les patches gardés")):
            style(ax)
            for i, k in enumerate(ks):
                f = family(info[k])[0]; v = np.array([e[key] for e in L[k]]) * 100
                ax.bar(i, v.mean(), 0.7, color=CONTROL if f == "control" else PRIOR_COLOR[f], edgecolor="white")
                ax.text(i, v.mean(), f"{v.mean():.0f}", ha="center", va="bottom", fontsize=6.5, color="#333333")
            if ks and key == "attn_in_lesion":
                area = 100 * np.mean([e["lesion_area"] for k in ks for e in L[k]])
                ax.axhline(area, color=CONTROL, ls="--", lw=1); ax.text(len(ks) - 0.5, area, " surface de la lésion\n (= attention uniforme)", fontsize=6, va="bottom", ha="right", color="#444444")
            ax.set_xticks(range(len(ks)), ks, rotation=35, ha="right"); ax.set_ylabel("%"); ax.set_title(ttl, fontsize=8)
        save(fig, out, "F4_lesion")

    # F5: training curves (small multiples, appendix)
    ks = sorted(R); n = len(ks); cols = 5; rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(7.2, 1.5 * rows), sharex=True, sharey=True, squeeze=False)
    for ax, k in zip(axs.flat, ks):
        style(ax)
        for r in R[k]:
            lg = r["train"]["log"]; ax.plot([e["epoch"] + 1 for e in lg], [100 * e["val_acc"] for e in lg], color="#257de0", lw=1.2)
        ax.set_title(k, fontsize=7)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.supxlabel("époque", fontsize=8); fig.supylabel("précision val (%)", fontsize=8)
    save(fig, out, "F5_courbes")


    # F6: THE efficiency figure - accuracy vs compute and vs end-to-end latency (sweep.py outputs), ours in blue, competitors grey
    pts = defaultdict(list)
    for d in glob.glob(os.path.join(a.results, "*_s*")):
        run = re.sub(r"_s\d+$", "", os.path.basename(d))
        for f in glob.glob(os.path.join(d, f"sweep_{a.sweep_tag}_*.json")):
            tag = os.path.basename(f)[len(f"sweep_{a.sweep_tag}_"):-5]; j = json.load(open(f))
            fam = {"tf_colour": "couleur, sans réentraînement", "tf_random": "hasard, sans réentraînement", "tf_tome": "ToMe, sans réentraînement",
                   "tf_res": "résolution réduite, sans réentraînement"}.get(re.sub(r"\d+$", "", tag))
            if fam is None:
                fam = "couleur, entraîné" if run.startswith("hard_colour") else ("hasard, entraîné" if run.startswith("random") else None)
            if fam:
                pts[(fam, tag)].append((j["latency"]["gmacs"], 100 * j["acc"]["acc"], j["latency"]["end_to_end_ms"]))
    for k in ("vit", "lowres160", "lowres128", "evit50", "tome16"):
        for r in R.get(k, []):
            if "val" in r and "latency" in r["val"]:
                pts[(k, "point")].append((r["val"]["latency"]["gmacs"], 100 * r["val"]["acc"]["acc"], r["val"]["latency"]["end_to_end_ms"]))
    if pts:
        fams = sorted({f for f, _ in pts})
        # identity: ours = blue; competitors = grey shades + distinct markers (secondary encoding), labels repelled
        MK = {"couleur": "o", "hasard": "X", "ToMe": "v", "résolution": "s", "lowres": "s", "evit": "P", "tome": "v", "vit": "*"}
        GR = {"hasard": "#5a5a5a", "ToMe": "#8a8a8a", "tome": "#8a8a8a", "résolution": "#a8a8a8", "lowres": "#a8a8a8", "evit": "#5a5a5a", "vit": "#333333"}
        key = lambda f: next((k for k in MK if f.startswith(k)), "vit")
        fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
        for ax, xi, xl in ((axs[0], 0, "GMACs par image"), (axs[1], 2, "latence bout-en-bout (ms, batch 1)")):
            style(ax); labels = []
            for fam in fams:
                xs = np.array(sorted([np.mean([q[xi] for q in v]), np.mean([q[1] for q in v])] for (f, _), v in pts.items() if f == fam))
                ours = fam.startswith("couleur"); k = key(fam)
                col = PRIOR_COLOR["colour"] if ours else GR.get(k, CONTROL)
                ls = "--" if "sans" in fam else "-"
                ax.plot(xs[:, 0], xs[:, 1], ls=ls if len(xs) > 1 else "", color=col, lw=2.2 if ours else 1.2,
                        marker=MK[k], ms=6 if len(xs) == 1 else 4, mec="white", mew=0.6)
                labels.append([xs[-1, 0], xs[-1, 1], fam, col])
            lo, hi = ax.get_ylim(); yr = hi - lo
            labels.sort(key=lambda l: l[1])
            for n_ in range(1, len(labels)):  # vertical repel: at least 6 % of the axis height between labels
                labels[n_][1] = max(labels[n_][1], labels[n_ - 1][1] + 0.06 * yr)
            xmax = max(l[0] for l in labels)
            for x0, y0, fam, col in labels:
                ax.annotate(fam, (xmax, y0), xytext=(8, 0), textcoords="offset points", fontsize=6, color="#333333", va="center")
            ax.set_xlabel(xl); ax.set_ylabel("précision top-1 (%)")
            ax.margins(x=0.02)
        fig.suptitle("Bleu = a priori couleur (le nôtre) ; gris = concurrents. Trait plein = entraîné, tirets = sans réentraînement", fontsize=7)
        fig.subplots_adjust(wspace=0.9)
        save(fig, out, "F6_efficacite")

    # table twin of F1/F2/F4
    rows_tex = []
    for k in sorted(R, key=lambda k: (family(info[k])[0] != "control", k)):
        v = R[k][0].get("val", {}).get("latency", {})
        d = delta.get(k); les = L.get(k) and L[k][0]
        lv = (les.get("attn_in_lesion", les.get("lesion_recall")) * 100) if les else np.nan
        rows_tex.append(f"{k.replace('_', chr(92) + '_')} & {acc[k].mean():.2f} $\\pm$ {acc[k].std():.2f} & "
                        + (f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]" if d else "---")
                        + f" & {gm[k]:.2f} & {v.get('model_ms_median', np.nan):.1f} / {v.get('model_ms_p95', np.nan):.1f} & {v.get('prior_cpu_ms_median', np.nan):.1f} & {lv:.0f} \\\\")
    tex = ("\\begin{tabular}{lrrrrrr}\n\\toprule\nRun & Préc. (\\%) & $\\Delta$ vs ViT [IC 95\\%] & GMACs & ms méd./p95 & a priori (ms CPU) & lésion (\\%) \\\\\n\\midrule\n"
           + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(a.tables, f"{a.split}_main.tex"), "w", encoding="utf-8").write(tex)
    print("figures ->", out, "| table ->", os.path.join(a.tables, f"{a.split}_main.tex"))


if __name__ == "__main__":
    main()
