"""Offline replica of the ReefWatchSim water look, for fitting presets in numpy instead of in Unreal.

Inputs come from the water probe (ARWWaterProbe, -waterprobe=<dir>): per pose the water-off linear
scene colour J (SCS_SceneColorHDR), the scene depth (SCS_SceneDepth, cm), and the final LDR frame of
each preset as sent to the model.

  medium   M_UW_ImageFormation, line for line (CoralUnreal SweetCoralsUE_Test/Scripts/uw_01_build_pp.py):
           d = clamp(min3x3(depth)/max(cos,0.2)/100 - Z0, 0, DMax)       (DepthDilate = 1)
           I = J*Ambient*AmbientScale*exp(-BetaD*d) + Binf*BinfScale*(1-exp(-BetaB*d))
           x = I*WBGain*ExposureGain                                     (caustics left out: see notes)
           with the veil term times the view's PreExposure (the captured J is already pre-exposed)
  camera   x -> 8-bit sRGB is Unreal's tonemapper + the capture's manual exposure (+0.70 EV). It is not
           modelled from the engine source; it is CALIBRATED from the probe's own pairs (Camera): a 3x3
           matrix (the tonemapper's gamut / blue-correction cross-talk) followed by a per-channel monotone
           curve in log(x), fitted on (x, LDR) from the water-off frames (x = J) and the frames of the
           rendered presets (x from the medium model above). fit_training.py reports a leave-one-preset-out
           check of how well it reproduces frames it was not fitted on.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

WATER_DEPTH_CM = 2000.0     # LOS range beyond this = open water (nothing of the reef behind it)
REEF_MAX_RANGE_CM = 600.0   # reef pixels: something rendered within 6 m


def load_probe(d):
    meta = json.load(open(os.path.join(d, "probe.json")))
    W, H = int(meta["width"]), int(meta["height"])
    poses = []
    for p in meta["poses"]:
        n = p["name"]
        hdr = np.fromfile(os.path.join(d, n + "_hdr.f32"), np.float32).reshape(H, W, 4)[..., :3]
        dep = np.fromfile(os.path.join(d, n + "_depth.f32"), np.float32).reshape(H, W)
        ldr = {}
        for k in meta["presets"]:
            f = os.path.join(d, "%s_%s.png" % (n, k))
            if os.path.exists(f):
                ldr[k] = np.asarray(Image.open(f).convert("RGB"))
        poses.append({"name": n, "kind": n.split("_")[0], "J": hdr, "depth": dep, "ldr": ldr,
                      "fov": float(p.get("fov_h_deg", 78.0)), "cam_rot": p.get("cam_rot_pyr")})
    return meta, poses


def los_range_m(depth_cm, fov_deg, z0=0.0, dmax=40.0, dilate=True):
    H, W = depth_cm.shape
    d = depth_cm.astype(np.float32)
    if dilate:
        p = np.pad(d, 1, mode="edge")
        d = np.min(np.stack([p[1 + j:1 + j + H, 1 + i:1 + i + W] for j in (-1, 0, 1) for i in (-1, 0, 1)]), axis=0)
    t = np.tan(np.radians(fov_deg) / 2.0)
    u = (2.0 * (np.arange(W) + 0.5) / W - 1.0) * t
    v = (2.0 * (np.arange(H) + 0.5) / H - 1.0) * t * H / W
    cosv = 1.0 / np.sqrt(1.0 + u[None, :] ** 2 + v[:, None] ** 2)
    return np.clip(d / np.maximum(cosv, 0.2) * 0.01 - z0, 0.0, dmax), cosv


def masks(pose):
    r_cm = pose["r_m"] * 100.0
    water = pose["depth"] >= WATER_DEPTH_CM
    reef = (~water) & (r_cm <= REEF_MAX_RANGE_CM)
    return water, reef


def medium(J, r, P, pre_exposure=1.0):
    """P: dict of MPC values (scalars + 3-vectors). Returns the pre-tonemap HDR colour x.

    pre_exposure: the probe's HDR J is the PRE-EXPOSED scene colour (it already carries the view's
    exposure, here the capture's +0.70 EV), and the material multiplies its constant veil by
    ResolvedView.PreExposure to match. So relative to the captured J the veil term needs the same
    factor; it is estimated from the rendered frames (fit_training.estimate_pre_exposure)."""
    g = lambda k: np.asarray(P[k], np.float32).reshape(1, 1, -1)
    if float(P.get("WaterEnable", 1.0)) < 0.5:
        return J.copy()
    rr = r[..., None]
    Td = np.exp(-g("BetaD") * rr)
    Tb = np.exp(-g("BetaB") * rr)
    I = J * g("Ambient") * float(P["AmbientScale"]) * Td + g("Binf") * float(P["BinfScale"]) * pre_exposure * (1.0 - Tb)
    return I * g("WBGain") * float(P["ExposureGain"])


# ------------------------------------------------------------------ tonemap (calibrated)
class Tonemap:
    """Per-channel monotone LUT: sRGB-decoded LDR (linear 0..1) as a function of log2(x)."""

    def __init__(self, lo=-14.0, hi=6.0, n=161):
        self.grid = np.linspace(lo, hi, n)
        self.lut = None

    def fit(self, xs, ys, min_count=20):
        """xs, ys: lists of (N,3) arrays (HDR x, linear LDR y). Isotonic per channel on the log grid."""
        X = np.concatenate(xs); Y = np.concatenate(ys)
        lut = np.zeros((3, len(self.grid)))
        for c in range(3):
            lx = np.log2(np.maximum(X[:, c], 2.0 ** self.grid[0]))
            idx = np.clip(np.round((lx - self.grid[0]) / (self.grid[1] - self.grid[0])).astype(int), 0, len(self.grid) - 1)
            s = np.bincount(idx, Y[:, c], len(self.grid)); n = np.bincount(idx, None, len(self.grid))
            ok = n >= min_count
            m = np.interp(self.grid, self.grid[ok], s[ok] / n[ok])
            lut[c] = np.maximum.accumulate(m)           # monotone
        self.lut = lut
        return self

    def __call__(self, x):
        lx = np.log2(np.maximum(x, 2.0 ** self.grid[0]))
        out = np.empty_like(x, dtype=np.float32)
        for c in range(3):
            out[..., c] = np.interp(lx[..., c], self.grid, self.lut[c])
        return out

    def to_u8(self, x):
        lin = self(x)
        s = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.clip(lin, 0, 1), 1 / 2.4) - 0.055)
        return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)


def srgb_lin(u8):
    x = u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


class Camera:
    """y = Tonemap(M @ x): 3x3 cross-channel matrix, then the per-channel monotone curve."""

    def __init__(self, M=None, tm=None):
        self.M = np.eye(3) if M is None else np.asarray(M, float)
        self.tm = tm

    def _mx(self, x):
        return np.maximum(x @ self.M.T, 1e-7)

    def fit(self, xs, ys, optimize_matrix=True, maxiter=600):
        X = np.concatenate(xs); Y = np.concatenate(ys)
        Ys = linear_to_srgb(Y)

        def err(m):
            M = m.reshape(3, 3)
            tm = Tonemap().fit([np.maximum(X @ M.T, 1e-7)], [Y])
            return float(np.abs(linear_to_srgb(tm(np.maximum(X @ M.T, 1e-7))) - Ys).mean() * 255.0)

        m0 = np.eye(3).ravel()
        if optimize_matrix:
            from scipy.optimize import minimize
            m0 = minimize(err, m0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-3}).x
        self.M = m0.reshape(3, 3)
        self.tm = Tonemap().fit([self._mx(X)], [Y])
        self.train_err = err(m0)
        return self

    def to_u8(self, x):
        lin = self.tm(self._mx(x))
        return np.clip(np.round(linear_to_srgb(lin) * 255.0), 0, 255).astype(np.uint8)


def linear_to_srgb(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
