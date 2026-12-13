"""Verify the water looks on REAL renders: statistics of the probe's model-camera frames per preset
(water / reef pixels from the captured depth, as fit_training.py) against the training reference,
and the comparison grids for docs/img.

    python tools/water/verify_look.py out/water_fit/probe2
      -> out/water_fit/verify.json, docs/img/water_look_grid.jpg, docs/img/water_look_presets.jpg
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_training as F  # noqa: E402
import sim_model as SM  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CORAL = os.path.expandvars(os.environ.get("CORALUNREAL", r"%USERPROFILE%\Projects\CoralUnreal"))  # tools/paths.env
KEYS = F.TARGET_KEYS + ["L", "span", "reef_rms"]


def font(sz):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def label(im, text, sz=22):
    d = ImageDraw.Draw(im)
    f = font(sz)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
    d.rectangle([0, 0, x1 - x0 + 16, y1 - y0 + 12], fill=(0, 0, 0))
    d.text((8, 5 - y0), text, font=f, fill=(255, 255, 255))
    return im


def training_image(row):
    f = row["file"]
    if row["source"] == "coralscapes":
        p = os.path.join(CORAL, "data", "coralscapes_v2", "processed", "train_512", "images", os.path.basename(f))
    else:
        exp, name = f.split("/")
        p = os.path.join(CORAL, "data", "dataset_browser", "exports", exp, "processed", "train_512", "images", name)
    im = Image.open(p).convert("RGB")
    # crop to 16:9 around the centre (the sim frame shape), dropping export padding
    w, h = im.size
    a = np.asarray(im)
    pad = np.all(a == a[0, 0], axis=2)
    rows = np.where(~pad.all(1))[0]; cols = np.where(~pad.all(0))[0]
    if len(rows) and len(cols):
        im = im.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1)); w, h = im.size
    th = int(round(w * 9 / 16))
    if th <= h:
        top = (h - th) // 2; im = im.crop((0, top, w, top + th))
    else:
        tw = int(round(h * 16 / 9)); left = (w - tw) // 2; im = im.crop((left, 0, left + tw, h))
    return im.resize((640, 360), Image.BILINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--training", default=os.path.join(ROOT, "out", "water_fit", "training_stats.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "water_fit", "verify.json"))
    ap.add_argument("--img", default=os.path.join(ROOT, "docs", "img"))
    a = ap.parse_args()
    meta, poses = SM.load_probe(a.probe)
    for p in poses:
        p["r_m"], _ = SM.los_range_m(p["depth"], p["fov"])
    tr = json.load(open(a.training))
    tg = F.targets_from(tr)
    res = {"targets": tg, "presets": {}, "per_source": {}}
    for k in meta["presets"]:
        if all(k in p["ldr"] for p in poses):
            res["presets"][k] = F.stats_of(poses, lambda p: p["ldr"][k])
            res["presets"][k]["by_kind"] = {
                kind: F.stats_of([p for p in poses if p["kind"] == kind], lambda p: p["ldr"][k])
                for kind in sorted({p["kind"] for p in poses})}
    for s, v in tr["sources"].items():
        res["per_source"][s] = {"n": v["n"], "n_water": v["n_with_water"], "water_RG": v.get("water_RG_of_mean"),
                                "water_BG": v.get("water_BG_of_mean"),
                                **{k: (v[k]["median"] if v.get(k) else None) for k in
                                   ("kappa", "reef_RG", "reef_BG", "reef_L", "rms", "L", "span", "reef_rms")}}
    json.dump(res, open(a.out, "w"), indent=1)
    print("%-10s " % "" + " ".join("%9s" % k for k in KEYS))
    print("%-10s " % "TRAINING" + " ".join("%9.3f" % tg[k] for k in KEYS))
    for k, v in res["presets"].items():
        print("%-10s " % k + " ".join("%9.3f" % (v[q] if v[q] is not None else float("nan")) for q in KEYS))

    # ---- grid: training samples | old sim (tabuhan) | new sim (training), model-camera frames
    rows_tr = tr["per_image"]
    rng = random.Random(3)
    pick = {"start_00": "red_sea", "fwd_00": "chagos", "obl_00": "coralscapes", "svy_00": "kenya", "ndr_00": "raja"}
    tiles = []
    for name, src in pick.items():
        p = next(q for q in poses if q["name"] == name)
        cand = [r for r in rows_tr if r["source"] == src and (r["has_water"] if p["kind"] in ("start", "fwd", "obl") else True)]
        r = rng.choice(cand)
        t = label(training_image(r), "training: %s" % src)
        o = label(Image.fromarray(p["ldr"]["tabuhan"]), "old sim: Tabuhan  (%s)" % name)
        n = label(Image.fromarray(p["ldr"]["training"]), "new sim: Training-matched  (%s)" % name)
        tiles.append(np.concatenate([np.asarray(t), np.asarray(o), np.asarray(n)], 1))
    grid = Image.fromarray(np.concatenate(tiles, 0))
    os.makedirs(a.img, exist_ok=True)
    gpath = os.path.join(a.img, "water_look_grid.jpg")
    grid.save(gpath, quality=88)
    # ---- the four presets at one pose: the player's screen (if shots were taken) else the model frame
    rowsP = []
    for name in ("start_00", "svy_00"):
        p = next(q for q in poses if q["name"] == name)
        cells = []
        for k in ("training", "tabuhan", "clear", "off"):
            f = os.path.join(a.probe, "%s_%s_view.png" % (name, k))
            im = Image.open(f).convert("RGB").resize((640, 360), Image.BILINEAR) if os.path.exists(f) else Image.fromarray(p["ldr"][k])
            cells.append(np.asarray(label(im, "%s  (%s, player view)" % (k, name) if os.path.exists(f) else k)))
        rowsP.append(np.concatenate(cells, 1))
    ppath = os.path.join(a.img, "water_look_presets.jpg")
    Image.fromarray(np.concatenate(rowsP, 0)).save(ppath, quality=88)
    print("->", a.out, gpath, ppath)


if __name__ == "__main__":
    main()
