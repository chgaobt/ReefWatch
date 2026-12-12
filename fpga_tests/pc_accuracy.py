#!/usr/bin/env python3
"""ReefWatch FPGA test, requirement 1 -- run ON THE PC: INT8 (DPU) vs the float model, same inputs.

    python fpga_tests/pc_accuracy.py prep     # build work/board_in (copy it to the board)
    python fpga_tests/pc_accuracy.py float    # the float model on the identical inputs (GPU or CPU)
    (board: sudo -E python3 fpga_tests/board_tests.py --test accuracy; copy work/dpu back)
    python fpga_tests/pc_accuracy.py score    # -> results/accuracy/ACCURACY.md + .json

Requirement: the deployed INT8 model scores within 3 percentage points of mIoU of the
pre-quantization floating-point model.

Protocol -- both arms see exactly the same pixels, so the only difference is the model:
  * The deployed build, 512x768 (board/models/coral_milestone_7c_512x768.xmodel).
  * 100-photo benchmark (segmentation/benchmark, 7-class masks): each photo at 1024 px on the long
    side (segmentation/eval/evaluate.py), then resized (bilinear) to fit inside 512x768; the mask
    nearest-resized to the same size. Scored at that size.
  * CoralScapes v2 TEST (473 frames, 4-class health labels, 1024x512, from the decoded cache):
    two 512x768 windows per frame (x 0-768 and 256-1024); the left half of the frame comes from
    the first window, the right half from the second.
  * Each image is padded bottom/right by reflection to 512x768 (the board's rule) and the prediction
    cropped back. float = segmentation/weights/MILESTONE_R34_DAPPM_7c.pt in fp32 (the checkpoint the
    xmodels were compiled from); dpu = the board's VartBackend (int8 LUT input, DPU, argmax on the
    int8 logits); float_int8in = the float model on the board's int8 input, which separates input
    rounding from weight/activation quantization.
Schemes: benchmark 4c_health (the requirement's taxonomy = the board's 7->4 table, DEAD+ROCK ->
DEGRADED), 7c, 6c_lenient, bleached_vs_rest; CoralScapes rock_degraded (= the board's table),
rock_other, lenient (the trainer's --eval), bleached_vs_rest. mIoU = one confusion matrix over the
set. Delta 95 % CIs: paired percentile bootstrap over photos / frames, 2,000 resamples, seed 0
(benchmark stratified by region).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SEG = REPO / "segmentation"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "board"))
sys.path.insert(0, str(SEG / "eval"))
sys.path.insert(0, str(SEG / "train"))
import ui  # noqa: E402

WORK = HERE / "work"
OUT = HERE / "results" / "accuracy"
CKPT = SEG / "weights" / "MILESTONE_R34_DAPPM_7c.pt"
CKPT_SHA = "a3df84f2e3f57a19439fb62b56958498909a8dad21e7d06c7ca947c4bb5021c6"   # = the xmodels' source
H, W = 512, 768
CS_WIN = [[0, 768], [256, 1024]]
IGNORE = 255
LOCS = ["kenya", "red_sea", "chagos", "norfolk", "la_paz"]
SEVEN = ["BLEACHED", "DEAD", "ALIVE", "ROCK", "OCEAN", "SAND", "OTHER"]
HEALTH = ["LIVE", "BLEACHED", "DEGRADED", "OTHER"]
BIN = ["BLEACHED", "REST"]
BL_SCHEMES = {"4c_health": ([1, 2, 0, 2, 3, 3, 3], HEALTH),
              "7c": ([0, 1, 2, 3, 4, 5, 6], SEVEN),
              "6c_lenient": ([0, 1, 2, 1, 3, 4, 5], ["BLEACHED", "DEAD_ROCK", "ALIVE", "OCEAN", "SAND", "OTHER"]),
              "bleached_vs_rest": ([0, 1, 1, 1, 1, 1, 1], BIN)}
CS_STRICT = {"rock_degraded": [1, 2, 0, 2, 3, 3, 3], "rock_other": [1, 2, 0, 3, 3, 3, 3]}
ARMS = ["float", "float_int8in", "dpu"]
HEADLINE = {("benchmark", "4c_health"), ("coralscapes", "rock_degraded")}


def default_cache():
    env = os.environ.get("CORAL_V2_CACHE")
    return Path(env) if env else SEG / "cache_v2"


def lut_map(a, lut):
    t = np.full(256, IGNORE, np.uint8)
    t[:len(lut)] = lut
    return t[a]


def save_npz(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **kw)


def cs_arrays(cache):
    d = Path(cache) / "512" / "test"
    ix = json.load(open(d / "index.json"))
    img = np.memmap(d / "images.u8", np.uint8, "r", shape=tuple(ix["arrays"]["images"]["shape"]))
    gt = np.memmap(d / "health.u8", np.uint8, "r", shape=tuple(ix["arrays"]["health"]["shape"]))
    return img, gt


# ------------------------------------------------------------------ prep
def prep(a):
    from PIL import Image
    import evaluate as E
    ui.step(1, 2, "Benchmark photos -> 512x768 inputs")
    items = E.load_benchmark()
    meta, man = [], []
    p = ui.Progress(len(items), "benchmark ")
    for k, it in enumerate(items):
        t, l, nh, nw = it["box"]
        img, gt = it["img"][t:t + nh, l:l + nw], it["gt"]
        s = min(H / nh, W / nw, 1.0)
        h, w = max(1, round(nh * s)), max(1, round(nw * s))
        rgb = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR), np.uint8)
        g7 = np.asarray(Image.fromarray(gt, mode="L").resize((w, h), Image.NEAREST), np.uint8)
        name = f"{k:03d}"
        save_npz(WORK / "board_in" / "bl768" / f"{name}.npz", rgb=rgb)
        save_npz(WORK / "gt" / "bl768" / f"{name}.npz", gt=g7)
        man.append(dict(name=name, file=f"{name}.npz", windows=None))
        meta.append(dict(name=name, loc=it["loc"], id=it["id"], hw=[h, w]))
        p.update(k + 1)
    p.done()
    json.dump(dict(items=man), open(WORK / "board_in" / "bl768" / "manifest.json", "w"))
    json.dump(meta, open(WORK / "gt" / "bl768" / "meta.json", "w"))
    ui.ok(f"{len(items)} photos " + " ".join(f"{l}={sum(m['loc'] == l for m in meta)}" for l in LOCS))

    ui.step(2, 2, "CoralScapes v2 TEST frames")
    imgs, _ = cs_arrays(a.cs_cache)
    d = WORK / "board_in" / "cs"
    p = ui.Progress(len(imgs), "coralscapes")
    for i in range(len(imgs)):
        f = d / f"{i:04d}.npz"
        if not f.is_file():
            save_npz(f, rgb=np.asarray(imgs[i]))
        p.update(i + 1)
    p.done()
    json.dump(dict(items=[dict(name=f"{i:04d}", file=f"{i:04d}.npz", windows=CS_WIN) for i in range(len(imgs))]),
              open(d / "manifest_768.json", "w"))
    mb = sum(f.stat().st_size for f in (WORK / "board_in").rglob("*")) / 1e6
    ui.ok(f"{len(imgs)} frames;  work/board_in = {mb:.0f} MB  -> copy it to the board's fpga_tests/work/")


# ------------------------------------------------------------------ float
def float_run(a):
    import torch
    import torch.nn.functional as F
    import standalone_train as S
    from reefwatch_board import prepost as PP
    sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    if sha != CKPT_SHA:
        raise SystemExit(f"{CKPT.name} is not the checkpoint the xmodels were built from (sha {sha[:16]})")
    dev = torch.device(a.device)
    model, _ = S.load_ckpt(str(CKPT), dev)
    mean = torch.tensor(PP.IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(PP.IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    i8 = PP.Int8Input(H, W, 5)                       # input fix_point 5 (board/models/TENSORS_512x768.md)

    @torch.no_grad()
    def ids_of(x, h, w):
        lg = model(x).float()
        if lg.shape[-2:] != x.shape[-2:]:
            lg = F.interpolate(lg, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return lg[0, :, :h, :w].argmax(0).cpu().numpy().astype(np.uint8)

    ui.info(f"model {CKPT.name} (sha {sha[:12]}), fp32, {dev}")
    for n, (d, mf, setname) in enumerate((("bl768", "manifest.json", "bl"), ("cs", "manifest_768.json", "cs"))):
        ui.step(n + 1, 2, f"float model on {d}")
        items = json.load(open(WORK / "board_in" / d / mf))["items"]
        p = ui.Progress(len(items), f"{d:<6}")
        for k, it in enumerate(items):
            outs = {arm: WORK / arm / "768" / setname / f"{it['name']}.npz" for arm in ("float", "float_int8in")}
            if all(o.is_file() for o in outs.values()) and not a.force:
                p.update(k + 1)
                continue
            rgb = np.load(WORK / "board_in" / d / it["file"])["rgb"]
            wins = it.get("windows")
            res = {"float": {}, "float_int8in": {}}
            for j, (x0, x1) in enumerate(wins or [[0, rgb.shape[1]]]):
                part = np.ascontiguousarray(rgb[:, x0:x1])
                h, w = part.shape[:2]
                pad = np.empty((H, W, 3), np.uint8)
                pad[:h, :w] = part
                PP.pad_bottom_right(pad, h, w)
                x = torch.from_numpy(pad).to(dev).permute(2, 0, 1)[None].float() / 255.0
                key = "ids" if not wins else f"ids_w{j}"
                res["float"][key] = ids_of((x - mean) / std, h, w)
                i8.fill(part)
                res["float_int8in"][key] = ids_of(torch.from_numpy(i8.as_float_nchw()).to(dev), h, w)
            for arm, o in outs.items():
                save_npz(o, **res[arm])
            p.update(k + 1)
        p.done()
    ui.ok("float predictions in work/float and work/float_int8in")


# ------------------------------------------------------------------ score
def load_pred(arm, setname, name, windows):
    f = WORK / arm / "768" / setname / f"{name}.npz"
    if not f.is_file():
        return None
    z = np.load(f)
    if not windows:
        return z["ids"]
    return np.concatenate([z["ids_w0"][:, :512], z["ids_w1"][:, 256:]], 1)


def cm_of(gt, pr, n):
    keep = gt != IGNORE
    return np.bincount(gt[keep].astype(np.int64) * n + pr[keep], minlength=n * n).reshape(n, n)


def miou(cm):
    cm = np.asarray(cm, np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    un = cm.sum(-1) + cm.sum(-2) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(un > 0, tp / np.maximum(un, 1), np.nan)
        return np.nanmean(iou, -1), iou


def collapse_cs(J, scheme):
    """J (..., 4 GT health, 7 pred) -> (..., n, n)."""
    if scheme == "bleached_vs_rest":
        out = np.zeros(J.shape[:-2] + (2, 2), np.int64)
        for g in range(4):
            for p in range(7):
                out[..., 0 if g == 1 else 1, 0 if p == 0 else 1] += J[..., g, p]
        return out
    out = np.zeros(J.shape[:-2] + (4, 4), np.int64)
    for g in range(4):
        for p in range(7):
            if scheme == "lenient":
                q = [1, 2, 0, None, 3, 3, 3][p]
                q = (2 if g == 2 else 3) if q is None else q
            else:
                q = CS_STRICT[scheme][p]
            out[..., g, q] += J[..., g, p]
    return out


def bleach_prf(cm, b):
    """Precision / recall / F1 of class b from a (..., n, n) confusion matrix (rows = GT, cols = pred)."""
    tp = cm[..., b, b].astype(np.float64)
    fp = cm[..., :, b].sum(-1) - tp
    fn = cm[..., b, :].sum(-1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)


def summarise(arr, names, draws):
    """arr {arm: (N, n, n)} -> row with mIoU, per-class IoU, BLEACHED precision/recall/F1,
    deltas vs float + paired bootstrap CI."""
    row = {}
    b = names.index("BLEACHED")
    for arm, A in arr.items():
        m, iou = miou(A.sum(0))
        p, r, f1 = bleach_prf(A.sum(0), b)
        row[arm] = {"miou": round(float(m), 4),
                    "iou": {n: (None if np.isnan(v) else round(float(v), 4)) for n, v in zip(names, iou)},
                    "bleached": {"precision": round(float(p), 4), "recall": round(float(r), 4),
                                 "f1": round(float(f1), 4)}}
    for arm in ("dpu", "float_int8in"):
        if arm in arr and "float" in arr:
            d = miou(arr[arm][draws].sum(1))[0] - miou(arr["float"][draws].sum(1))[0]
            row[arm]["delta"] = round(row[arm]["miou"] - row["float"]["miou"], 4)
            row[arm]["delta_ci"] = [round(float(v), 4) for v in np.nanpercentile(d, [2.5, 97.5])]
            df1 = bleach_prf(arr[arm][draws].sum(1), b)[2] - bleach_prf(arr["float"][draws].sum(1), b)[2]
            row[arm]["bleached"]["f1_delta"] = round(row[arm]["bleached"]["f1"] - row["float"]["bleached"]["f1"], 4)
            row[arm]["bleached"]["f1_delta_ci"] = [round(float(v), 4) for v in np.nanpercentile(df1, [2.5, 97.5])]
    return row


def score(a):
    rng = np.random.default_rng(0)
    nb = 2000
    rep = {"protocol": __doc__.split("Protocol")[1].split("Schemes")[0].strip(), "build": "512x768"}
    # benchmark
    meta = json.load(open(WORK / "gt" / "bl768" / "meta.json"))
    have = {arm: all((WORK / arm / "768" / "bl" / f"{m['name']}.npz").is_file() for m in meta) for arm in ARMS}
    cms = {arm: {s: [] for s in BL_SCHEMES} for arm in ARMS if have[arm]}
    agree = {arm: [0, 0] for arm in cms}
    p = ui.Progress(len(meta), "benchmark  ")
    for k, m in enumerate(meta):
        gt7 = np.load(WORK / "gt" / "bl768" / f"{m['name']}.npz")["gt"]
        fl = load_pred("float", "bl", m["name"], None)
        for arm in cms:
            pr = load_pred(arm, "bl", m["name"], None)
            for s, (lut, names) in BL_SCHEMES.items():
                cms[arm][s].append(cm_of(lut_map(gt7, lut), lut_map(pr, lut), len(names)))
            agree[arm][0] += int((pr == fl).sum()); agree[arm][1] += pr.size
        p.update(k + 1)
    p.done()
    locs = np.array([m["loc"] for m in meta])
    draws = np.concatenate([ix[rng.integers(0, len(ix), (nb, len(ix)))]
                            for ix in (np.nonzero(locs == l)[0] for l in LOCS) if len(ix)], 1)
    rep["benchmark"] = {"n": len(meta), "arms": [x for x in ARMS if have[x]]}
    for s, (lut, names) in BL_SCHEMES.items():
        rep["benchmark"][s] = summarise({arm: np.stack(cms[arm][s]) for arm in cms}, names, draws)
    rep["benchmark"]["pixel_agreement_with_float"] = {k: round(v[0] / v[1], 5) for k, v in agree.items()}
    # coralscapes
    _, gts = cs_arrays(a.cs_cache)
    n = gts.shape[0]
    have_cs = {arm: (WORK / arm / "768" / "cs" / f"{n - 1:04d}.npz").is_file() for arm in ARMS}
    J = {arm: np.zeros((n, 4, 7), np.int64) for arm in ARMS if have_cs[arm]}
    agree = {arm: [0, 0] for arm in J}
    p = ui.Progress(n, "coralscapes")
    for i in range(n):
        gt = np.asarray(gts[i])
        keep = gt != IGNORE
        fl = load_pred("float", "cs", f"{i:04d}", CS_WIN) if "float" in J else None
        for arm in J:
            pr = load_pred(arm, "cs", f"{i:04d}", CS_WIN)
            J[arm][i] = np.bincount(gt[keep].astype(np.int64) * 7 + pr[keep], minlength=28).reshape(4, 7)
            if fl is not None:
                agree[arm][0] += int((pr == fl).sum()); agree[arm][1] += pr.size
        p.update(i + 1)
    p.done()
    draws = rng.integers(0, n, (nb, n))
    rep["coralscapes"] = {"n": n, "arms": list(J)}
    for s in ("rock_degraded", "rock_other", "lenient", "bleached_vs_rest"):
        names = BIN if s == "bleached_vs_rest" else HEALTH
        rep["coralscapes"][s] = summarise({arm: collapse_cs(J[arm], s) for arm in J}, names, draws)
    rep["coralscapes"]["pixel_agreement_with_float"] = {k: round(v[0] / v[1], 5) for k, v in agree.items()}

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(OUT / "ACCURACY.json", "w"), indent=1)
    (OUT / "ACCURACY.md").write_text(to_md(rep), encoding="utf-8")
    show(rep)
    ui.info(f"wrote {(OUT / 'ACCURACY.md').relative_to(REPO)} and ACCURACY.json")


def rows_of(rep):
    for setn in ("benchmark", "coralscapes"):
        for s, row in rep[setn].items():
            if isinstance(row, dict) and isinstance(row.get("float"), dict):
                yield setn, s, row


def bleach_rows(rep):
    for setn in ("benchmark", "coralscapes"):
        row = rep[setn]["bleached_vs_rest"]
        for arm in ("float", "float_int8in", "dpu"):
            if arm not in row:
                continue
            b = row[arm]["bleached"]
            d = (f"{100 * b['f1_delta']:+.2f} ({100 * b['f1_delta_ci'][0]:+.2f}, {100 * b['f1_delta_ci'][1]:+.2f})"
                 if "f1_delta" in b else "—")
            yield [setn, arm, f"{b['precision']:.4f}", f"{b['recall']:.4f}", f"{b['f1']:.4f}",
                   f"{row[arm]['iou']['BLEACHED']:.4f}", d]


def show(rep):
    rows = []
    for setn, s, row in rows_of(rep):
        f, d, q = row["float"], row.get("dpu"), row.get("float_int8in")
        hl = (setn, s) in HEADLINE
        delta = f"{100 * d['delta']:+.2f}" if d else "—"
        ci = f"({100 * d['delta_ci'][0]:+.2f}, {100 * d['delta_ci'][1]:+.2f})" if d else ""
        rows.append([ui.bold(setn) if hl else setn, ui.bold(s) if hl else s, f"{f['miou']:.4f}",
                     f"{d['miou']:.4f}" if d else ui.dim("not run"), f"{delta} {ci}",
                     ui.badge(abs(d["delta"]) <= 0.03) if d else ui.badge(None),
                     f"{q['miou']:.4f}" if q else "—"])
    print()
    ui.table(["set", "scheme", "float", "INT8 DPU", "Δ pts (95% CI)", "≤ 3 pts", "float, int8 in"], rows, "llrrlll")
    print("\n  Bleaching detection (BLEACHED class; the same in every scheme that keeps BLEACHED separate)")
    ui.table(["set", "arm", "precision", "recall", "F1", "IoU", "Δ F1 pts (95% CI)"], list(bleach_rows(rep)), "llrrrrl")
    head = [rep[s][k]["dpu"] for s, k in HEADLINE if "dpu" in rep[s].get(k, {})]
    if head:
        passed = all(abs(h["delta"]) <= 0.03 for h in head)
        print(f"\n  Requirement 1 (INT8 within 3 pts of float, 4-class health): {ui.badge(passed)}")
    else:
        ui.warn("no DPU predictions yet: run board_tests.py --test accuracy on the KV260 and copy work/dpu back")


def to_md(rep):
    L = ["# Requirement 1: INT8 on the DPU vs the float model", "",
         "Requirement: the deployed INT8 model scores within 3 percentage points of mIoU of the pre-quantization "
         "floating-point model. Produced by `fpga_tests/pc_accuracy.py score`.", "", "## Protocol", "",
         rep["protocol"], "", "## Results (512x768 build)", "",
         "| set | scheme | float mIoU | INT8 DPU mIoU | Δ points (95% CI) | within 3 | float, int8 input | BLEACHED IoU float / DPU |",
         "|---|---|---:|---:|---|---|---:|---|"]
    for setn, s, row in rows_of(rep):
        f, d, q = row["float"], row.get("dpu"), row.get("float_int8in")
        hl = (setn, s) in HEADLINE
        L.append("| {} | {} | {:.4f} | {} | {} | {} | {} | {} / {} |".format(
            setn, f"**{s}** (headline)" if hl else s, f["miou"], f"{d['miou']:.4f}" if d else "—",
            f"{100 * d['delta']:+.2f} ({100 * d['delta_ci'][0]:+.2f}, {100 * d['delta_ci'][1]:+.2f})" if d else "—",
            ("yes" if abs(d["delta"]) <= 0.03 else "**no**") if d else "—", f"{q['miou']:.4f}" if q else "—",
            f["iou"].get("BLEACHED"), d["iou"].get("BLEACHED") if d else "—"))
    L += ["", "## Bleaching detection (BLEACHED class)", "",
          "Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN), IoU = TP/(TP+FP+FN), pooled over the set. "
          "Identical in every scheme that keeps BLEACHED as its own class. Δ F1 CI: the same paired bootstrap.", "",
          "| set | arm | precision | recall | F1 | IoU | Δ F1 points vs float (95% CI) |",
          "|---|---|---:|---:|---:|---:|---|"]
    L += ["| " + " | ".join(r) + " |" for r in bleach_rows(rep)]
    L += ["", f"Pixel agreement with the float prediction (7-class ids): benchmark "
          f"{rep['benchmark']['pixel_agreement_with_float']}, CoralScapes {rep['coralscapes']['pixel_agreement_with_float']}.",
          "", "Headline rows use the 4-class coral-health taxonomy the requirement names, with the board's own 7->4 table "
          "(DEAD + ROCK -> DEGRADED). These mIoUs are at the board's 512x768 input, so they differ from the model's "
          "published scores (benchmark at 1024 px); the requirement is about the float-to-INT8 gap.", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["prep", "float", "score"])
    ap.add_argument("--cs-cache", default=str(default_cache()),
                    help="CoralScapes decoded cache root (holds 512/test); default $CORAL_V2_CACHE or segmentation/cache_v2")
    ap.add_argument("--device", default="")
    ap.add_argument("--force", action="store_true", help="float: recompute existing predictions")
    a = ap.parse_args(argv)
    if a.cmd == "float" and not a.device:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    ui.banner(f"ReefWatch FPGA tests  ·  requirement 1 accuracy  ·  {a.cmd}", "PC side, 512x768 build")
    t0 = time.time()
    {"prep": prep, "float": float_run, "score": score}[a.cmd](a)
    ui.info(ui.dim(f"{time.time() - t0:.0f} s"))


if __name__ == "__main__":
    main()
