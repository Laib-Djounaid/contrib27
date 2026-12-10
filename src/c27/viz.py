"""Shared figure style. Categorical slots validated (dataviz validator, light mode): blue, orange, aqua, yellow.
Contrast of slots 2-4 < 3:1 on white -> every figure carries direct labels and a table twin (tables/*.tex)."""
import numpy as np

PRIOR_COLOR = {"colour": "#257de0", "shape": "#f47230", "colour_shape": "#00b894", "anomaly": "#f2a600"}
CONTROL = "#7a7a7a"
PRIOR_LABEL = {"colour": "couleur (règle)", "shape": "forme", "colour_shape": "couleur × forme", "anomaly": "anomalie de couleur"}
MODE_MARKER = {"none": "s", "random": "X", "evit": "P", "hard": "^", "soft": "o", "gate": "D", "perhead": "*"}
MODE_LABEL = {"none": "aucun", "random": "hasard", "evit": "EViT (appris)", "hard": "dur (top-k)", "soft": "doux (biais)",
              "gate": "porte apprise", "perhead": "une règle / tête"}
# sequential single-hue ramp (blue 100 -> 700) for heat maps: light = low, dark = high
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


def _rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def lut():
    """256x3 uint8 LUT interpolated on BLUE_RAMP."""
    pts = np.array([_rgb(h) for h in BLUE_RAMP], float)
    x = np.linspace(0, 1, len(pts)); t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, x, pts[:, c]) for c in range(3)], 1).astype(np.uint8)


def overlay(img, m, alpha=0.75):
    """Blend a [0,1] map over an RGB uint8 image: transparent where m=0, ramp colour where high."""
    m = np.clip(m, 0, 1)[..., None]
    col = lut()[(m[..., 0] * 255).astype(np.uint8)].astype(np.float32)
    return ((1 - alpha * m) * img + alpha * m * col).astype(np.uint8)


def family(run):
    if run.get("mask_background"):
        return "control", "bgmask"
    if run["mode"] in ("none", "random", "evit"):
        return "control", run["mode"]
    return (run.get("prior", "colour_shape") if run["mode"] != "perhead" else "colour_shape"), run["mode"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#9c9c9c"); ax.spines["bottom"].set_color("#9c9c9c")
    ax.tick_params(colors="#444444", labelsize=8)
    ax.grid(True, color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
