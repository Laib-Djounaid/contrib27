"""Training-free symptom priors: colour and shape rules compiled into per-patch prior maps.

Input: an RGB uint8 image (H, W, 3), already resized/augmented exactly as fed to the ViT.
Output: dict name -> float32 array (G, G) in [0, 1], G = H // patch (14 for 224 / 16).

Rules (see kb/symptom_rules.yaml for the thresholds and their sources):
  colour        fraction of non-green, non-background pixels inside the leaf (lesion candidates)
  spindle       elongated, convex lesion components (diamond / spindle, e.g. rice blast)
  circular      compact round spots (e.g. Septoria-type spots)
  angular       polygonal lesions with straight edges (vein-limited angular spots)
  rings         concentric light/dark alternation from the component centre (target spot, early blight)
  shape         max over the four shape rules
  colour_shape  colour * (0.5 + 0.5 * shape), renormalised
No label is used at any point: priors are class-agnostic.
"""
from __future__ import annotations

import cv2
import numpy as np

SHAPE_RULES = ("spindle", "circular", "angular", "rings")
ALL_PRIORS = ("colour",) + SHAPE_RULES + ("shape", "colour_shape", "anomaly")

DEFAULT_KB = {
    "exg_green": 0.05,      # normalised ExG above this AND hue in green_hue = healthy green tissue
    "green_hue": (33, 95),
    "red_hue_wrap": 160,    # hue > 160 (magenta-red) also counts as non-green
    "near_green_px": 31,    # lesion pixels must lie within this window of green tissue  # OpenCV hue (0-179): yellow (chlorosis) < 33 < green < 95 ; brown/orange/yellow are NOT green
    "min_sat": 0.15,        # HSV saturation below this and very bright/dark = background candidate
    "min_area_frac": 0.0004,
    "max_area_frac": 0.25,
    "spindle_elong": 2.0, "spindle_solidity": 0.80,
    "circular_circ": 0.70,
    "angular_vertices": (4, 8), "angular_solidity": 0.85, "round_min": 0.70,  # roundness = area / min enclosing circle (square 0.64, disc 1)
    "rings_min_changes": 2, "rings_n": 5,
    "anomaly_z": 3.0,       # colour anomaly saturates at 3 robust SD (MAD) from this leaf's own healthy colour
}


def _leaf_and_lesion(img: np.ndarray, kb: dict) -> tuple[np.ndarray, np.ndarray]:
    f = img.astype(np.float32) / 255.0
    s = f.sum(axis=2) + 1e-6
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    exg = 2 * g - r - b
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hlo, hhi = kb["green_hue"]
    green = (exg > kb["exg_green"]) & (hsv[..., 0] >= hlo) & (hsv[..., 0] <= hhi)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0
    # leaf = filled green region (holes = lesions); grown slightly to catch marginal lesions
    green_u8 = green.astype(np.uint8)
    k = max(3, img.shape[0] // 32) | 1
    closed = cv2.morphologyEx(green_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf = np.zeros_like(green_u8)
    if cnts:
        big = [c for c in cnts if cv2.contourArea(c) > 0.02 * img.shape[0] * img.shape[1]] or [max(cnts, key=cv2.contourArea)]
        cv2.drawContours(leaf, big, -1, 1, thickness=cv2.FILLED)
    # v2 (tuned on PlantSeg *train* masks only, Dec 2026): field photos break leaf segmentation, so lesions are
    # "non-green, saturated, not dark/blown-out" pixels lying NEAR green tissue (excludes far soil/sky), no leaf fill.
    hue = hsv[..., 0]
    valid = (sat > kb["min_sat"]) & (val > 0.12) & (val < 0.97)
    nongreen = (hue < hlo) | (hue > kb["red_hue_wrap"])
    near = cv2.dilate(green_u8, np.ones((kb["near_green_px"], kb["near_green_px"]), np.uint8)).astype(bool)
    lesion = nongreen & valid & near
    lesion = cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    leaf = cv2.dilate(leaf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return leaf.astype(bool), lesion


def colour_score(img: np.ndarray, kb: dict) -> np.ndarray:
    """Continuous symptom-colour score per pixel: non-green hue (yellow/brown/red) x saturation ramp."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    nongreen = (h < kb["green_hue"][0] + 5) | (h > kb["red_hue_wrap"])
    return (nongreen * np.clip((s - 0.08) / 0.2, 0, 1) * (v > 0.1) * (v < 0.97)).astype(np.float32)


def _rings_score(gray: np.ndarray, comp_mask: np.ndarray, cx: float, cy: float, rad: float, kb: dict) -> float:
    if rad < 4:
        return 0.0
    yy, xx = np.nonzero(comp_mask)
    d = np.hypot(xx - cx, yy - cy) / rad
    n = kb["rings_n"]
    means = []
    for i in range(n):
        sel = (d >= i / n) & (d < (i + 1) / n)
        if sel.sum() < 3:
            return 0.0
        means.append(gray[yy[sel], xx[sel]].mean())
    diffs = np.sign(np.diff(means))
    changes = int((diffs[1:] != diffs[:-1]).sum())
    return float(min(1.0, changes / kb["rings_min_changes"])) if changes >= kb["rings_min_changes"] - 1 else 0.0


def compute_priors(img: np.ndarray, patch: int = 16, kb: dict | None = None) -> dict[str, np.ndarray]:
    kb = {**DEFAULT_KB, **(kb or {})}
    h, w = img.shape[:2]
    gh, gw = h // patch, w // patch
    leaf, lesion = _leaf_and_lesion(img, kb)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    maps = {r: np.zeros((h, w), np.float32) for r in SHAPE_RULES}
    n, lab, stats, cents = cv2.connectedComponentsWithStats(lesion.astype(np.uint8), connectivity=8)
    area_img = h * w
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < kb["min_area_frac"] * area_img or a > kb["max_area_frac"] * area_img:
            continue
        m = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        ca = max(cv2.contourArea(c), 1.0)
        per = max(cv2.arcLength(c, True), 1.0)
        hull = max(cv2.contourArea(cv2.convexHull(c)), 1.0)
        if a / ca < 0.5:  # hollow component (ring / rim): not a lesion blob
            continue
        solidity = ca / hull
        circ = 4 * np.pi * ca / per ** 2
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        elong = max(rw, rh) / max(min(rw, rh), 1.0)
        verts = len(cv2.approxPolyDP(c, 0.04 * per, True))
        (_, _), R = cv2.minEnclosingCircle(c)
        roundness = ca / max(np.pi * R * R, 1.0)
        sel = m.astype(bool)
        if elong >= kb["spindle_elong"] and solidity >= kb["spindle_solidity"]:
            maps["spindle"][sel] = min(1.0, elong / (2 * kb["spindle_elong"]))
        if circ >= kb["circular_circ"] and roundness >= kb["round_min"]:
            maps["circular"][sel] = min(1.0, circ)
        lo, hi = kb["angular_vertices"]
        if lo <= verts <= hi and solidity >= kb["angular_solidity"] and roundness < kb["round_min"] and elong < kb["spindle_elong"]:
            maps["angular"][sel] = 1.0
        rad = np.sqrt(ca / np.pi)
        maps["rings"][sel] = _rings_score(gray, sel, cents[i][0], cents[i][1], rad, kb)

    def pool(x):
        return x[: gh * patch, : gw * patch].reshape(gh, patch, gw, patch).mean(axis=(1, 3)).astype(np.float32)

    out = {"colour": pool(colour_score(img, kb))}
    for r in SHAPE_RULES:
        out[r] = pool(maps[r])
    out["shape"] = np.max(np.stack([out[r] for r in SHAPE_RULES]), axis=0)
    cs = out["colour"] * (0.5 + 0.5 * out["shape"])
    out["colour_shape"] = cs / cs.max() if cs.max() > 0 else cs
    for k_ in ("colour", "shape"):
        if out[k_].max() > 0:
            out[k_] = out[k_] / out[k_].max()
    out["leaf"] = pool(leaf.astype(np.float32))
    out["anomaly"] = pool(_colour_anomaly(img, leaf, lesion, kb))
    if out["anomaly"].max() > 0:
        out["anomaly"] = out["anomaly"] / out["anomaly"].max()
    return out


def _colour_anomaly(img: np.ndarray, leaf: np.ndarray, lesion: np.ndarray, kb: dict) -> np.ndarray:
    """Data-free colour anomaly: CIELAB distance of each leaf pixel to the leaf's own healthy colour (median of
    non-lesion leaf pixels), as a robust z-score (median/MAD). Catches what is still greenish but different
    (pale mosaic, early chlorosis, white mildew), which the 'non-green' colour rule misses."""
    k = max(3, img.shape[0] // 32) | 1
    core = cv2.erode(leaf.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    ref_px = core & ~lesion
    if ref_px.sum() < 50:
        return np.zeros(img.shape[:2], np.float32)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    d = np.linalg.norm(lab - np.median(lab[ref_px], axis=0), axis=-1)
    med = np.median(d[ref_px]); mad = 1.4826 * np.median(np.abs(d[ref_px] - med)) + 1.0
    z = np.clip((d - med) / (kb["anomaly_z"] * mad), 0, 1)
    return (z * core).astype(np.float32)
