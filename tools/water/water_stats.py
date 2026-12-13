"""Image statistics for the water-look fit, shared by the training-reference and the sim measurements.

The statistics are the ones the CoralUnreal Tabuhan fit used (scripts/capture/measure_kappa.py,
scripts/seg/image_stats.py, artifacts/reports/PHASE8_ITERATION2.md), with one change: water and reef
pixels come from a per-pixel mask (labels for photos, line-of-sight range for sim frames) instead of
"top 12 % of rows = water, bottom 55 % = reef", which fails on top-down photos.

Per image (8-bit sRGB in, any size; callers downscale to long side 640 first, the sim frame width):
  water_rgb      mean LINEAR RGB over water pixels (sRGB decoded)       -> far-field R/G, B/G
  kappa          median linear luminance Y(water) / median Y(reef)      (Rec.709 weights, as measure_kappa)
  reef_rgb       mean LINEAR RGB over reef pixels                        -> reef R/G, B/G
  reef_L         mean CIE L* over reef pixels (OpenCV Lab, L* 0..100, as image_stats)
  L              mean L* over the whole valid frame
  rms            std of sRGB luma (0.299/0.587/0.114, 0..1) over the valid frame (image_stats "rms contrast")
  reef_rms       the same over reef pixels only
  span           p99 - p1 of luma in 0..255 LSB (verify_dataset "span")
  srgb_RG/RB     whole-frame sRGB channel-mean ratios (image_stats R/G, R/B)
"""
from __future__ import annotations

import numpy as np

REC709 = np.array([0.2126, 0.7152, 0.0722], np.float32)
LUMA601 = np.array([0.299, 0.587, 0.114], np.float32)
MIN_WATER_FRAC = 0.02          # an image "contains water" if >= 2 % of its valid pixels are water
MIN_WATER_PX = 500
MIN_REEF_PX = 500


def srgb_to_linear(u8):
    x = u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(lin):
    x = np.clip(lin, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def lab_L(u8):
    import cv2
    lab = cv2.cvtColor(np.ascontiguousarray(u8), cv2.COLOR_RGB2LAB)
    return lab[..., 0].astype(np.float32) * (100.0 / 255.0)


def image_stats(rgb, water, reef, valid=None):
    """rgb (H,W,3) uint8 sRGB; water/reef/valid (H,W) bool. Returns a dict (water keys None if no water)."""
    if valid is None:
        valid = np.ones(rgb.shape[:2], bool)
    water = water & valid
    reef = reef & valid
    lin = srgb_to_linear(rgb)
    Y = lin @ REC709
    luma = (rgb.astype(np.float32) / 255.0) @ LUMA601
    L = lab_L(rgb)
    nv = int(valid.sum())
    out = {"n_valid": nv, "water_frac": float(water.sum()) / max(nv, 1),
           "reef_frac": float(reef.sum()) / max(nv, 1)}
    lv = luma[valid]
    out["L"] = float(L[valid].mean())
    out["rms"] = float(lv.std())
    p1, p99 = np.percentile(lv * 255.0, [1, 99])
    out["span"] = float(p99 - p1)
    m = rgb[valid].astype(np.float32).mean(0)
    out["srgb_RG"] = float(m[0] / max(m[1], 1e-6))
    out["srgb_RB"] = float(m[0] / max(m[2], 1e-6))
    out["has_reef"] = bool(reef.sum() >= MIN_REEF_PX)
    if out["has_reef"]:
        rr = lin[reef].mean(0)
        out["reef_rgb"] = [float(v) for v in rr]
        out["reef_RG"] = float(rr[0] / max(rr[1], 1e-6))
        out["reef_BG"] = float(rr[2] / max(rr[1], 1e-6))
        out["reef_L"] = float(L[reef].mean())
        out["reef_rms"] = float(luma[reef].std())
        out["reef_Y"] = float(np.median(Y[reef]))
    out["has_water"] = bool(water.sum() >= MIN_WATER_PX and out["water_frac"] >= MIN_WATER_FRAC)
    if out["has_water"]:
        wr = lin[water].mean(0)
        out["water_rgb"] = [float(v) for v in wr]
        out["water_RG"] = float(wr[0] / max(wr[1], 1e-6))
        out["water_BG"] = float(wr[2] / max(wr[1], 1e-6))
        out["water_Y"] = float(np.median(Y[water]))
        out["water_L"] = float(L[water].mean())
        if out["has_reef"]:
            out["kappa"] = float(out["water_Y"] / max(out["reef_Y"], 1e-6))
    return out


def wquant(x, w, q):
    x = np.asarray(x, float); w = np.asarray(w, float)
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    return float(np.interp(q * w.sum(), c, x))


def summarize(rows, weights=None):
    """Aggregate per-image dicts. Chromaticities are ratios of the (weighted) mean linear RGB, as in
    measure_kappa (mean of per-frame water RGB, then R/G, B/G); scalars get weighted median + p25/p75."""
    if weights is None:
        weights = [1.0] * len(rows)
    rows_w = list(zip(rows, weights))
    res = {"n": len(rows)}

    def agg(key, cond):
        pairs = [(r[key], w) for r, w in rows_w if cond(r) and key in r]
        if not pairs:
            return None
        x, w = zip(*pairs)
        return {"median": wquant(x, w, 0.5), "p25": wquant(x, w, 0.25), "p75": wquant(x, w, 0.75),
                "mean": float(np.average(x, weights=w)), "n": len(x)}

    for k in ("L", "rms", "span", "srgb_RG", "srgb_RB", "water_frac"):
        res[k] = agg(k, lambda r: True)
    for k in ("reef_L", "reef_rms", "reef_RG", "reef_BG", "reef_Y"):
        res[k] = agg(k, lambda r: r["has_reef"])
    for k in ("water_RG", "water_BG", "water_Y", "water_L"):
        res[k] = agg(k, lambda r: r["has_water"])
    res["kappa"] = agg("kappa", lambda r: "kappa" in r)
    res["n_with_water"] = sum(1 for r in rows if r["has_water"])
    wl = [(np.array(r["water_rgb"]), w) for r, w in rows_w if r["has_water"]]
    if wl:
        m = np.average([a for a, _ in wl], axis=0, weights=[w for _, w in wl])
        res["water_rgb_mean"] = m.tolist()
        res["water_RG_of_mean"] = float(m[0] / m[1])
        res["water_BG_of_mean"] = float(m[2] / m[1])
    rl = [(np.array(r["reef_rgb"]), w) for r, w in rows_w if r["has_reef"]]
    if rl:
        m = np.average([a for a, _ in rl], axis=0, weights=[w for _, w in rl])
        res["reef_rgb_mean"] = m.tolist()
        res["reef_RG_of_mean"] = float(m[0] / m[1])
        res["reef_BG_of_mean"] = float(m[2] / m[1])
    return res


def short(s):
    """One-line digest of a summary for printing."""
    def g(k, f="%.3f"):
        v = s.get(k)
        return "-" if v is None else f % v["median"]
    return ("n=%d water=%d | waterRG %s BG %s (of mean %s/%s) | kappa %s | reefRG %s BG %s | reefL* %s | L* %s "
            "| rms %s reef_rms %s | span %s" % (
                s["n"], s["n_with_water"], g("water_RG"), g("water_BG"),
                "%.3f" % s.get("water_RG_of_mean", float("nan")), "%.3f" % s.get("water_BG_of_mean", float("nan")),
                g("kappa"), g("reef_RG"), g("reef_BG"), g("reef_L", "%.1f"), g("L", "%.1f"),
                g("rms"), g("reef_rms"), g("span", "%.0f")))
