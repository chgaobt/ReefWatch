"""Write tools/water/probe_poses.json: the fixed AUV poses the water probe (ARWWaterProbe) renders.

The mix copies what the training photos look like and what the AUV sees: forward views across the reef
with open water beyond the plot edge (the only frames with "water" pixels, as in the photos that show
blue water), oblique views, the -60 deg survey view at 1.2 m, and near-nadir quadrat-style views at
1.5 m. Heights come from the DEM (data/healthmap/dem.npz): camera = max reef height within 50 cm + h.
Entries are PAWN poses (the camera sits at +72/0/+8 cm in the pawn frame); the probe records the
actual SegCapture pose in probe.json.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
dem = np.load(os.path.join(ROOT, "data", "healthmap", "dem.npz"))
H = dem["height_filled"]
OX, OY = dem["origin_cm"]
CELL = float(dem["cell_cm"])


def reef_z(x, y, rad=50.0):
    i0, i1 = int((x - rad - OX) / CELL), int((x + rad - OX) / CELL)
    j0, j1 = int((y - rad - OY) / CELL), int((y + rad - OY) / CELL)
    i0, j0 = max(i0, 0), max(j0, 0)
    return float(np.nanmax(H[i0:i1 + 1, j0:j1 + 1]))


def pawn_pose(name, cx, cy, h, pitch, yaw):
    """Camera at (cx, cy, reef + h) -> pawn location (subtract the rotated +72/0/+8 cm camera offset)."""
    cz = reef_z(cx, cy) + h
    p, y = math.radians(pitch), math.radians(yaw)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    up = np.array([-math.sin(p) * math.cos(y), -math.sin(p) * math.sin(y), math.cos(p)])
    loc = np.array([cx, cy, cz]) - 72.0 * fwd - 8.0 * up
    return {"name": name, "loc": [round(float(v), 1) for v in loc], "rot": [pitch, yaw], "kind": name.split("_")[0]}


poses = [{"name": "start_00", "loc": [-294.5, 83.5, -355.2], "rot": [-23.0, 0.0], "kind": "start"}]
# forward, ~5 m inside a plot edge looking out over it (open water beyond) - pitch -25, 1.5 m up
poses += [pawn_pose("fwd_00", 0, 250, 150, -25, 0), pawn_pose("fwd_01", -500, 250, 150, -25, 180),
          pawn_pose("fwd_02", -250, 500, 150, -25, 90), pawn_pose("fwd_03", -250, 0, 150, -25, -90)]
# oblique across the reef from the corners
poses += [pawn_pose("obl_00", -850, -350, 200, -28, 45), pawn_pose("obl_01", 350, 850, 200, -28, -135),
          pawn_pose("obl_02", 350, -350, 180, -32, 135)]
# the AUV survey view: -60 deg, 1.2 m
poses += [pawn_pose("svy_00", -500, 0, 120, -60, 0), pawn_pose("svy_01", 0, 500, 120, -60, 90),
          pawn_pose("svy_02", -700, 700, 120, -60, 180), pawn_pose("svy_03", 200, -150, 120, -60, -90)]
# near-nadir quadrat-style views, 1.5 m
poses += [pawn_pose("ndr_00", -300, 300, 150, -85, 0), pawn_pose("ndr_01", -650, -150, 150, -85, 90),
          pawn_pose("ndr_02", 150, 650, 150, -85, 45)]
# 8 poses ON the shipped survey route (data/survey/tabuhan_p1_lawnmower.json: pawn waypoints, 1.2 m above the
# DEM), heading along the leg, pitch -60 like the autopilot: the frames the model actually gets most
route = np.array(json.load(open(os.path.join(ROOT, "data", "survey", "tabuhan_p1_lawnmower.json")))["waypoints"])
for k, i in enumerate(np.linspace(2, len(route) - 3, 8).astype(int)):
    d = route[i + 1] - route[i]
    yaw = round(math.degrees(math.atan2(d[1], d[0])), 1)
    poses.append({"name": "svy_r%02d" % k, "loc": [round(float(v), 1) for v in route[i]], "rot": [-60.0, yaw], "kind": "svy"})
out = os.path.join(HERE, "probe_poses.json")
json.dump({"_what": __doc__.strip().splitlines()[0], "poses": poses}, open(out, "w"), indent=1)
print(len(poses), "poses ->", out)
