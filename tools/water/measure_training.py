"""Measure the colour statistics of the images the deployed model was trained on.

Deployed model = milestone 7-class R34-DAPPM (MILESTONE_R34_DAPPM_7c.pt = run P3_rare_E2_all_cs_s2,
CoralUnreal artifacts_v2/milestone_run/MILESTONE_MODEL.md). Its training set: the TRAIN split of the Sonnet
7-class exports kenya, red_sea, chagos, la_paz, norfolk, raja (data/dataset_browser/exports/sonnet7_<loc>,
processed/train_512) + the CoralScapes v2 TRAIN split (data/coralscapes_v2/processed/train_512).
Never read here: *_heldout exports (validation), the R2/Baseline test photos (never exported), CoralScapes
validation/test.

Sampling: stratified per source, round-robin over sites inside a source (seed 0), up to PER_SOURCE images
per Sonnet location and CS_N for CoralScapes. Images are downscaled to long side 640 (the sim frame width).

Water / reef pixels from the labels:
  Sonnet 7c : water = OCEAN (5); reef = BLEACHED, DEAD, ALIVE, ROCK, SAND (1,2,3,4,6); OTHER/ignore excluded
  CoralScapes: water = "water column" (93); reef = every benthic class (all except unlabelled 0, background 14,
              dark 22, fish 25, human 39, human-made 40, transect line/tools 88/89, trash 90, water column 93,
              water surface 94). "background" (14) is reported separately as a cross-check, not used.

    python tools/water/measure_training.py  ->  out/water_fit/training_stats.json
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import water_stats as WS  # noqa: E402

SIM_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CORAL = os.path.expandvars(os.environ.get("CORALUNREAL", r"%USERPROFILE%\Projects\CoralUnreal"))  # tools/paths.env
EXPORTS = os.path.join(CORAL, "data", "dataset_browser", "exports")
CS = os.path.join(CORAL, "data", "coralscapes_v2")
LOCS = ["kenya", "red_sea", "chagos", "la_paz", "norfolk", "raja"]
PER_SOURCE = 60
CS_N = 150
OUT = os.path.join(SIM_ROOT, "out", "water_fit", "training_stats.json")

CS_NOT_REEF = {0, 14, 22, 25, 39, 40, 88, 89, 90, 93, 94}
CS_WATER = {93}


def stratified(items, key, n, seed=0):
    """Round-robin over groups (sites), random order inside each group."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for it in items:
        groups[key(it)].append(it)
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups)
    rng.shuffle(order)
    out = []
    while len(out) < n and any(groups[g] for g in order):
        for g in order:
            if groups[g] and len(out) < n:
                out.append(groups[g].pop())
    return out


def load(img_path, mask_path):
    im = Image.open(img_path).convert("RGB")
    m = Image.open(mask_path)
    w, h = im.size
    s = 640.0 / max(w, h)
    size = (int(round(w * s)), int(round(h * s)))
    return np.asarray(im.resize(size, Image.BILINEAR)), np.asarray(m.resize(size, Image.NEAREST))


def trim_pad(mask, pad_value=255):
    """Valid = everything except whole edge rows/cols that are padding (the exports are centre-padded)."""
    valid = np.ones(mask.shape, bool)
    rows = np.all(mask == pad_value, axis=1)
    cols = np.all(mask == pad_value, axis=0)
    valid[rows, :] = False
    valid[:, cols] = False
    return valid


def main():
    rows, meta = [], []
    n_train = {}
    for loc in LOCS:
        d = os.path.join(EXPORTS, "sonnet7_" + loc)
        man = [r for r in csv.DictReader(open(os.path.join(d, "manifest.csv"))) if r["split"] == "train"]
        n_train[loc] = len(man)
        for r in stratified(man, lambda r: r["site"], PER_SOURCE):
            i = int(r["idx"])
            rgb, m = load(os.path.join(d, "processed", "train_512", "images", "%04d.png" % i),
                          os.path.join(d, "processed", "train_512", "masks", "%04d.png" % i))
            st = WS.image_stats(rgb, m == 5, np.isin(m, [1, 2, 3, 4, 6]), trim_pad(m))
            st.update(source=loc, site=r["site"], file="sonnet7_%s/%04d.png" % (loc, i))
            rows.append(st)
    idx = [r for r in csv.DictReader(open(os.path.join(CS, "metadata", "coralscapes_v2_index.csv")))
           if r["split"] == "train"]
    n_train["coralscapes"] = len(idx)
    bg_rows = []
    for r in stratified(idx, lambda r: r["site"], CS_N):
        i = int(r["idx"])
        rgb, m = load(os.path.join(CS, "processed", "train_512", "images", "%04d.png" % i),
                      os.path.join(CS, "processed", "train_512", "masks", "%04d.png" % i))
        reef = ~np.isin(m, list(CS_NOT_REEF))
        st = WS.image_stats(rgb, np.isin(m, list(CS_WATER)), reef)
        st.update(source="coralscapes", site=r["site"], file="coralscapes_v2/train_512/%04d.png" % i)
        rows.append(st)
        bg = WS.image_stats(rgb, m == 14, reef)
        if bg["has_water"]:
            bg_rows.append(bg)

    sources = LOCS + ["coralscapes"]
    per = {}
    for s in sources:
        rs = [r for r in rows if r["source"] == s]
        per[s] = WS.summarize(rs)
        per[s]["n_train_images"] = n_train[s]
        per[s]["n_sites_sampled"] = len({r["site"] for r in rs})
        print("%-12s %s" % (s, WS.short(per[s])))
    # pooled reference: every sampled image weighted by (training images of its source / sampled of its source),
    # i.e. each source counts in proportion to its share of the training photos
    nsamp = {s: per[s]["n"] for s in sources}
    w = [n_train[r["source"]] / nsamp[r["source"]] for r in rows]
    pooled = WS.summarize(rows, w)
    pooled_eq = WS.summarize(rows, [1.0 / nsamp[r["source"]] for r in rows])
    print("%-12s %s" % ("POOLED(img)", WS.short(pooled)))
    print("%-12s %s" % ("POOLED(src)", WS.short(pooled_eq)))
    bg = WS.summarize(bg_rows) if bg_rows else None
    if bg:
        print("CS 'background'(14) as water: n=%d RG %.3f BG %.3f kappa %.3f" % (
            bg["n_with_water"], bg["water_RG_of_mean"], bg["water_BG_of_mean"], bg["kappa"]["median"]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"what": __doc__.strip().splitlines()[0],
               "model": "MILESTONE_R34_DAPPM_7c.pt = P3_rare_E2_all_cs_s2 (CoralUnreal artifacts_v2/milestone_run)",
               "sources": per, "pooled_image_weighted": pooled, "pooled_source_equal": pooled_eq,
               "coralscapes_background14_crosscheck": bg, "n_train_images": n_train,
               "per_image": rows}, open(OUT, "w"), indent=1)
    print("->", OUT)


if __name__ == "__main__":
    main()
