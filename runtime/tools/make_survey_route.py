"""Generate the autopilot's survey route file (data/survey/tabuhan_p1_lawnmower.json).

Offline tool: the simulator only READS the file (AAUVPawn::BuildSurveyRoute), so nothing Python
runs at survey time. Rerun it only if the reef / DEM or the survey geometry changes.

Boustrophedon legs along +/-X, stepped `--spacing` cm in +Y, a waypoint every `--step` cm, each at
`--altitude` cm above the DEM surface (`height_filled`), so the AUV terrain-follows the whole plot
without the pawn's trace-based altitude hold (which only works over the centre-tile proxy
collision). Ported from CoralUnreal `scripts/healthmap/make_survey_path.py`; with the defaults it
reproduces that project's `survey_path_120.json` (the route of the 2026-09 health-map arms).

    python runtime/tools/make_survey_route.py                      # defaults -> data/survey/...
    python runtime/tools/make_survey_route.py --spacing 150 --out data/survey/fast.json

Format (what the C++ reads): {"waypoints": [[x_cm, y_cm, z_cm], ...], ...metadata}, Unreal world cm.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_DEM = os.path.join(SIM_ROOT, "data", "healthmap", "dem.npz")
DEFAULT_OUT = os.path.join(SIM_ROOT, "data", "survey", "tabuhan_p1_lawnmower.json")


def _axis(a0, a1, step):
    """Fixed step, the far edge appended if the step did not land on it (the last gap is shorter,
    never longer, so the swath overlap still holds)."""
    v = np.arange(a0, a1 + 1e-6, float(step))
    if abs(v[-1] - a1) > 1e-6:
        v = np.append(v, a1)
    return v


def build(dem_path, *, spacing_cm=120.0, step_cm=150.0, inset_cm=60.0, altitude_cm=120.0):
    d = np.load(dem_path, allow_pickle=False)
    h = np.asarray(d["height_filled"], np.float64)
    origin = np.asarray(d["origin_cm"], np.float64)
    cell = float(d["cell_cm"])
    nx, ny = int(d["nx"]), int(d["ny"])

    x0, x1 = origin[0] + inset_cm, origin[0] + nx * cell - inset_cm
    y0, y1 = origin[1] + inset_cm, origin[1] + ny * cell - inset_cm
    ys, xs = _axis(y0, y1, spacing_cm), _axis(x0, x1, step_cm)

    wps = []
    for i, y in enumerate(ys):
        for x in (xs if i % 2 == 0 else xs[::-1]):
            # cell index round((world - origin) / cell), the convention of the original route
            ix = int(np.clip(round((x - origin[0]) / cell), 0, nx - 1))
            iy = int(np.clip(round((y - origin[1]) / cell), 0, ny - 1))
            wps.append([round(float(x), 1), round(float(y), 1),
                        round(float(h[ix, iy]) + float(altitude_cm), 1)])

    a = np.asarray(wps, np.float64)
    return {
        "generator": "runtime/tools/make_survey_route.py",
        "dem": os.path.relpath(os.path.abspath(dem_path), SIM_ROOT).replace("\\", "/"),
        "n": len(wps),
        "legs": len(ys),
        "spacing_cm": round(float(ys[1] - ys[0]), 4) if len(ys) > 1 else 0.0,
        "step_cm": round(float(xs[1] - xs[0]), 4) if len(xs) > 1 else 0.0,
        "inset_cm": float(inset_cm),
        "altitude_cm": float(altitude_cm),
        "path_length_m": round(float(np.abs(np.diff(a[:, :2], axis=0)).sum() / 100.0), 1),
        "x_range": [float(a[:, 0].min()), float(a[:, 0].max())],
        "y_range": [float(a[:, 1].min()), float(a[:, 1].max())],
        "z_range": [float(a[:, 2].min()), float(a[:, 2].max())],
        "waypoints": wps,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dem", default=DEFAULT_DEM)
    ap.add_argument("--spacing", type=float, default=120.0, help="leg spacing in Y, cm")
    ap.add_argument("--step", type=float, default=150.0, help="waypoint step along a leg, cm")
    ap.add_argument("--inset", type=float, default=60.0, help="inset from the DEM edge, cm")
    ap.add_argument("--altitude", type=float, default=120.0, help="above the DEM surface, cm")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)

    p = build(a.dem, spacing_cm=a.spacing, step_cm=a.step, inset_cm=a.inset, altitude_cm=a.altitude)
    print(json.dumps({k: v for k, v in p.items() if k != "waypoints"}, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(p, fh, indent=None, separators=(",", ":"))
        fh.write("\n")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
