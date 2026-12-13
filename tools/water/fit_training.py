"""Fit the "training" water preset so the sim's image statistics land on those of the training images
(out/water_fit/training_stats.json, from measure_training.py), by the CoralUnreal iteration-2 method
(artifacts/reports/PHASE8_ITERATION2.md), done offline on the probe captures (sim_model.py).

Physical base (literature, not fitted): Jerlov IB-II (Solonenko & Mobley 2015 idx 18, the CoralUnreal
"clear" preset) - beam c, beta_B, K_d and the B_inf chromaticity. Training photos come from oceanic /
fringing reefs (Red Sea, Chagos, Kenya, Raja Ampat ...) whose open water is blue (measured far-field
B/G ~2.3), i.e. oceanic Jerlov I-II, not coastal 3C.

Fitted, one target each, as in iteration 2:
  z_m         [physical]  reef depth for the downwelling-light tint: Ambient = E(z)/E_G(z) = exp(-K_d z)
                          (G-normalised), AmbientScale = E_G(z)/E_G,3C(5 m), B_inf scaled by E(z)/E(5 m)
                          (Sea-thru Eq. 7)                                  -> reef chromaticity
  s           [empirical, physics-shaped] beta_D = s * c                     -> rms contrast
  BinfScale   [empirical] veil magnitude (kappa re-anchor, REVIEW_PHYSICS F3) -> kappa
  WBGain R,B  [camera, empirical: AWB emulation]                             -> far-field water R/G, B/G
  ExposureGain[camera, empirical: AE emulation]                              -> reef L*
Seven targets, six unknowns: a weighted least-squares fit; the residuals are reported.

The shipped preset (2026-10-27): fitted on out/water_fit/probe2 (15 poses) with the camera calibrated on the
off / tabuhan / clear / first-training renders, defaults below (kappa weight 0.3, s <= 1, reef statistics from
the survey + nadir views, water statistics from the views with open water); verified on probe3 / probe4.

    python tools/water/fit_training.py out/water_fit/probe  ->  tools/water/training_fit.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_model as SM  # noqa: E402
import water_stats as WS  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CORAL = os.path.expandvars(os.environ.get("CORALUNREAL", r"%USERPROFILE%\Projects\CoralUnreal"))  # tools/paths.env

# Jerlov IB-II (S&M idx 18) - CoralUnreal scripts/capture/water_presets.json presets.clear.physics
C_BEAM = np.array([0.603, 0.259, 0.306])
BETA_B = np.array([0.392, 0.168, 0.199])
K_D = np.array([0.222, 0.059, 0.038])
BINF_5M = np.array([0.04703, 0.34410, 0.46337])   # scene units at z = 5 m (kappa*L_ref re-anchor, as clear)
E_G_3C_5M = 0.358                                  # E_G(5 m)/E_G(0) for 3C: AmbientScale is relative to it
L_SKY = 4.56                                       # n^2 E(0)/pi in scene units (PHASE4_5 SkyColor derivation)

TARGET_KEYS = ["water_RG", "water_BG", "kappa", "reef_RG", "reef_BG", "reef_L", "rms"]


def preset_from(theta, base):
    z, s, bscale, wbr, wbb, eg = theta
    E = np.exp(-K_D * z)
    amb = E / E[1]
    ascale = E[1] / E_G_3C_5M
    binf = BINF_5M * np.exp(-K_D * (z - 5.0))
    P = copy.deepcopy(base)
    P.update(BetaD=(s * C_BEAM).tolist(), BetaB=BETA_B.tolist(), Ambient=amb.tolist(), AmbientScale=float(ascale),
             Binf=binf.tolist(), BinfScale=float(bscale), WBGain=[float(wbr), 1.0, float(wbb)], ExposureGain=float(eg),
             WaterEnable=1.0)
    sky = L_SKY / (amb * ascale)
    P.update(SkyColor=sky.tolist(), DeepColor=(0.03 * sky).tolist())
    return P


def pose_stats(pose, u8):
    water, reef = SM.masks(pose)
    return WS.image_stats(u8, water, reef)


def agg(rows):
    s = WS.summarize(rows)
    out = {}
    for k in TARGET_KEYS:
        if k == "water_RG":
            out[k] = s.get("water_RG_of_mean")
        elif k == "water_BG":
            out[k] = s.get("water_BG_of_mean")
        else:
            out[k] = s[k]["median"] if s.get(k) else None
    out["L"] = s["L"]["median"]
    out["span"] = s["span"]["median"]
    out["reef_rms"] = s["reef_rms"]["median"] if s.get("reef_rms") else None
    out["n_water"] = s["n_with_water"]
    return out


W_KAPPA = 0.3
W_WATER_RG = 1.0      # far-water R/G (0.5 tried: open water is rare in the frames the model gets)


def residuals(st, tg):
    return np.array([
        W_WATER_RG * np.log(st["water_RG"] / tg["water_RG"]),
        np.log(st["water_BG"] / tg["water_BG"]),
        W_KAPPA * np.log(st["kappa"] / tg["kappa"]),
        np.log(st["reef_RG"] / tg["reef_RG"]),
        np.log(st["reef_BG"] / tg["reef_BG"]),
        (st["reef_L"] - tg["reef_L"]) / 5.0,
        (st["rms"] - tg["rms"]) / 0.02,
    ])


def targets_from(training):
    p = training["pooled_image_weighted"]
    return {"water_RG": p["water_RG_of_mean"], "water_BG": p["water_BG_of_mean"], "kappa": p["kappa"]["median"],
            "reef_RG": p["reef_RG"]["median"], "reef_BG": p["reef_BG"]["median"], "reef_L": p["reef_L"]["median"],
            "rms": p["rms"]["median"], "L": p["L"]["median"], "span": p["span"]["median"],
            "reef_rms": p["reef_rms"]["median"]}


FIT_NAMES = ["z_m", "s", "BinfScale", "WB_R", "WB_B", "ExposureGain"]


def mpc_of(preset):
    P = dict(preset["mpc_scalars"]); P.update(preset["mpc_vectors"]); return P


REEF_KINDS = ("svy", "ndr")              # close views: the AUV's survey view and quadrat-like nadir views
                                         # (--reef-kinds svy: survey views only, tried, see docs/WATER_LOOK.md)
WATER_KINDS = ("start", "fwd", "obl")    # views that show open water beyond the reef
WATER_KEYS = ("water_RG", "water_BG", "kappa", "n_water")


def stats_of(poses, render):
    """Like for like (as iteration 2 compared real-matched poses): the reef statistics (chromaticity,
    L*, contrast, span) from the close views the photos resemble and the AUV flies, the water statistics
    and kappa from the views with open water. Falls back to all poses if a group is empty."""
    rows = {p["name"]: pose_stats(p, render(p)) for p in poses}
    reef = [rows[p["name"]] for p in poses if p["kind"] in REEF_KINDS] or list(rows.values())
    water = [rows[p["name"]] for p in poses if p["kind"] in WATER_KINDS] or list(rows.values())
    out = agg(reef)
    w = agg(water)
    for k in WATER_KEYS:
        out[k] = w[k]
    out["all_poses"] = agg(list(rows.values()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--presets", default=os.path.join(ROOT, "data", "water", "water_presets.json"),
                    help="presets the probe rendered (to calibrate / check against)")
    ap.add_argument("--training", default=os.path.join(ROOT, "out", "water_fit", "training_stats.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "training_fit.json"))
    ap.add_argument("--raw", default=os.path.join(ROOT, "out", "water_fit", "fit_raw.json"))
    ap.add_argument("--w-kappa", type=float, default=W_KAPPA, help="weight of the kappa residual (others 1)")
    ap.add_argument("--x0", help="warm start: an earlier fit_raw.json")
    ap.add_argument("--reef-kinds", default=",".join(REEF_KINDS), help="pose kinds the reef statistics come from")
    ap.add_argument("--w-water-rg", type=float, default=W_WATER_RG, help="weight of the far-water R/G residual")
    ap.add_argument("--camera", help="reuse the camera calibration of an earlier fit_raw.json (skips the checks)")
    a = ap.parse_args()
    globals()["W_KAPPA"] = a.w_kappa
    globals()["W_WATER_RG"] = a.w_water_rg
    globals()["REEF_KINDS"] = tuple(k for k in a.reef_kinds.split(",") if k)

    meta, poses = SM.load_probe(a.probe)
    presets = json.load(open(a.presets))["presets"]
    for p in poses:
        p["r_m"], _ = SM.los_range_m(p["depth"], p["fov"])
    rendered = [k for k in ("tabuhan", "clear", "training") if k in presets and all(k in p["ldr"] for p in poses)]
    report = {}

    # ---- 1. pre-exposure (one scalar), with a quick per-channel curve from the water-off frames
    tm0 = SM.Tonemap().fit([p["J"].reshape(-1, 3) for p in poses], [SM.srgb_lin(p["ldr"]["off"]).reshape(-1, 3) for p in poses])

    def frame_err(pe):
        e = []
        for key in rendered:
            P = mpc_of(presets[key])
            for p in poses:
                e.append(np.abs(tm0.to_u8(SM.medium(p["J"][::4, ::4], p["r_m"][::4, ::4], P, pe)).astype(int)
                                - p["ldr"][key][::4, ::4].astype(int)).mean())
        return float(np.mean(e))
    grid = np.arange(1.0, 2.31, 0.05)
    errs = [frame_err(pe) for pe in grid]
    PE = float(grid[int(np.argmin(errs))])
    report["pre_exposure"] = {"fitted": PE, "expected_2^0.70": 2 ** 0.7, "err_at_1": errs[0], "err_at_fit": min(errs)}
    print("pre-exposure %.2f (2^0.70 = %.3f): frame error %.1f LSB at 1.0 -> %.1f" % (PE, 2 ** 0.7, errs[0], min(errs)))

    # ---- 2. camera (matrix + curve), calibrated on the rendered frames; leave-one-preset-out check
    def pairs(keys, step=3):
        xs, ys = [], []
        for key in keys:
            P = mpc_of(presets[key]) if key != "off" else {"WaterEnable": 0.0}
            for p in poses:
                xs.append(SM.medium(p["J"], p["r_m"], P, PE)[::step, ::step].reshape(-1, 3))
                ys.append(SM.srgb_lin(p["ldr"][key])[::step, ::step].reshape(-1, 3))
        return xs, ys

    def check(cam, key):
        P = mpc_of(presets[key]) if key != "off" else {"WaterEnable": 0.0}
        e = [np.abs(cam.to_u8(SM.medium(p["J"], p["r_m"], P, PE)).astype(int) - p["ldr"][key].astype(int)).mean() for p in poses]
        return {"mean_abs_err_lsb": float(np.mean(e)),
                "real": stats_of(poses, lambda p: p["ldr"][key]),
                "model": stats_of(poses, lambda p: cam.to_u8(SM.medium(p["J"], p["r_m"], P, PE)))}
    if a.camera:
        prev = json.load(open(a.camera))
        report = dict(prev["report"])
        cam = SM.Camera(np.array(prev["report"]["camera"]["matrix"]))
        X, Y = pairs(["off"] + rendered)
        cam.tm = SM.Tonemap().fit([cam._mx(np.concatenate(X))], [np.concatenate(Y)])
    else:
        cam = calibrate(pairs, check, rendered, report)
    report["w_kappa"] = W_KAPPA
    report["w_water_rg"] = W_WATER_RG
    report["reef_kinds"] = list(REEF_KINDS)

    # ---- 3. the fit
    tg = targets_from(json.load(open(a.training)))
    base = mpc_of(presets["clear"])
    fit_and_write(a, poses, cam, PE, tg, base, presets, report)


def calibrate(pairs, check, rendered, report):
    report["leave_one_out"] = {}
    for held in rendered:
        cam_h = SM.Camera().fit(*pairs(["off"] + [k for k in rendered if k != held]))
        report["leave_one_out"][held] = check(cam_h, held)
    cam = SM.Camera().fit(*pairs(["off"] + rendered))
    report["camera"] = {"matrix": cam.M.tolist(), "train_err_lsb": cam.train_err}
    report["in_sample"] = {k: check(cam, k) for k in ["off"] + rendered}
    show = ["water_RG", "water_BG", "kappa", "reef_RG", "reef_BG", "reef_L", "rms"]
    for tag, blk in [("held-out", report["leave_one_out"]), ("in-sample", report["in_sample"])]:
        for k, v in blk.items():
            print("%-9s %-8s %.1f LSB  real  %s" % (tag, k, v["mean_abs_err_lsb"],
                                                   {q: round(v["real"][q], 3) for q in show if v["real"][q] is not None}))
            print("                         model %s" % {q: round(v["model"][q], 3) for q in show if v["model"][q] is not None})
    return cam


def fit_and_write(a, poses, cam, PE, tg, base, presets, report):
    small = [dict(p, J=p["J"][::2, ::2], r_m=p["r_m"][::2, ::2], depth=p["depth"][::2, ::2]) for p in poses]

    def stats_for(theta, ps=poses):
        P = preset_from(theta, base)
        return stats_of(ps, lambda p: cam.to_u8(SM.medium(p["J"], p["r_m"], P, PE))), P

    def fun(theta):
        st, _ = stats_for(theta, small)     # half resolution while searching; final numbers at full
        return residuals(st, tg)

    x0 = np.array([5.0, 0.8775, 0.8, 1.838, 0.678, 0.9])     # = the clear preset
    if getattr(a, "x0", None):
        th = json.load(open(a.x0))["theta"]
        x0 = np.array([th[k] for k in FIT_NAMES])               # warm start from an earlier fit
    # s <= 1: beta_D = a + (1-eta) b cannot exceed the beam c (PHASE8_ITERATION2 1.1)
    lo = np.array([1.0, 0.15, 0.05, 0.3, 0.3, 0.1]); hi = np.array([15.0, 1.0, 4.0, 4.0, 4.0, 6.0])
    sol = least_squares(fun, x0, bounds=(lo, hi), diff_step=0.02, x_scale=np.array([2, 0.2, 0.3, 0.3, 0.3, 0.3]))
    st, P = stats_for(sol.x)
    st0, _ = stats_for(x0)
    print("fit:", {k: round(float(v), 4) for k, v in zip(FIT_NAMES, sol.x)}, "cost", round(float(sol.cost), 4))
    for k in TARGET_KEYS + ["L", "span", "reef_rms"]:
        print("  %-9s target %7.3f  clear(model) %7.3f  fit(model) %7.3f" % (k, tg[k], st0[k] or float("nan"), st[k] or float("nan")))
    raw = {"theta": dict(zip(FIT_NAMES, sol.x.tolist())), "cost": float(sol.cost), "residuals": residuals(st, tg).tolist(),
           "targets": tg, "model_fit": st, "model_clear": st0, "mpc": P, "pre_exposure": PE, "report": report,
           "probe": os.path.abspath(a.probe)}
    json.dump(raw, open(a.raw, "w"), indent=1)
    json.dump(make_preset(raw, presets["clear"]), open(a.out, "w"), indent=1)
    print("->", a.out, "and", a.raw)


def make_preset(raw, clear):
    th = raw["theta"]; P = raw["mpc"]
    scal = {k: v for k, v in P.items() if not isinstance(v, list)}
    vec = {k: v for k, v in P.items() if isinstance(v, list)}
    r5 = lambda v: [round(float(x), 5) for x in v] if isinstance(v, list) else round(float(v), 5)
    return {
        "fit": {"theta": th, "targets": raw["targets"], "model_prediction": raw["model_fit"],
                "method": "tools/water/fit_training.py (offline on probe captures; docs/WATER_LOOK.md)"},
        "preset": {
            "menu_label": "Training-matched",
            "menu_detail": "Fitted so the model camera's colour statistics match the photos the model was trained on (blue oceanic water, Jerlov IB-II base).",
            "jerlov": "IB-II",
            "source": "fit to the training-image statistics (tools/water/fit_training.py); physics base = CoralUnreal presets.clear",
            "labels": {"BetaB": "physical (IB-II literature, unchanged)",
                       "BetaD": "s*c: c physical (IB-II), s = %.3f empirical (rms contrast)" % th["s"],
                       "Ambient/AmbientScale": "physical: E(z)/E_G(z) with K_d (IB-II) at fitted reef depth z = %.2f m" % th["z_m"],
                       "Binf": "physical chromaticity: IB-II B_inf(5 m) x E(z)/E(5 m)",
                       "BinfScale": "empirical (veil magnitude, matches kappa)",
                       "WBGain": "camera, empirical (AWB emulation; far-field water chromaticity)",
                       "ExposureGain": "camera, empirical (AE emulation; reef L*)",
                       "SkyColor/DeepColor": "derived: L_sky = 4.56 scene units / (Ambient*AmbientScale), as PHASE4_5",
                       "caustics/snow/glitter": "unchanged from clear"},
            "ppv_enabled": True,
            "actors_visible": {"OceanSurface": True, "MarineSnow": True, "UnderwaterFog": True},
            "mpc_scalars": {k: r5(v) for k, v in scal.items()},
            "mpc_vectors": {k: r5(v) for k, v in vec.items()},
            "fog": clear["fog"],
        }}


if __name__ == "__main__":
    main()
