"""Ground truth for scoring the detector on the checkpoint clips, in clip-frame coordinates.

    <py> tools\\prepare_checkpoint_gt.py            write gt/*.png, add `gt` to the manifest
    <py> tools\\prepare_checkpoint_gt.py --verify   also re-score on the CPU (see below)

<py> = an interpreter with numpy, opencv, Pillow (and torch for --verify), e.g. CoralUnreal's
scripts\\py_capstone.cmd. Needs the CoralUnreal checkout (tools/paths.env CORALUNREAL): the
alignment code, the Baseline photos and their labels; ffmpeg as CoralUnreal finds it.

Only the clip frames that ARE a real Baseline test photo are scored: the manifest's
`pinned_photos` with status "pinned" (NCC >= 0.9). The generated frame matches the photo up to a
placement (crop / scale), so the photo's 7-class Baseline labels are put into frame coordinates
exactly as the original clip scoring did (data/checkpoint_clips/scripts/score15.py and
pilot_score.py / build_web.py, through CoralUnreal scripts/milestone_videogen_analyze.py):

  1. the clip frame at the scoring resolution (source video, long side 1024; the 15 s clips are
     half 1 + half 2 without its first frame), `V.align(frame, photo)`;
  2. `V.place(gt, al, nearest=True)` into that frame; pixels outside the photo's footprint = 255;
  3. nearest-neighbour resize to the size the sim sends (manifest `w` x `h`, 640x480 / 640x640).

Output: data/checkpoint_clips/gt/<clip>_f<frame>.png, 8-bit, native class ids
(0 BLEACHED, 1 DEAD, 2 ALIVE, 3 ROCK, 4 OCEAN, 5 SAND, 6 OTHER), 255 = ignore; each pinned
manifest entry gets `gt` (path relative to the clips folder). The labels are TEST labels: they
are for evaluation only and must never be copied anywhere a training script reads.

--verify (CPU only, never the GPU) writes data/checkpoint_clips/gt/verify.json and prints, per
pinned frame:
  * `orig`: the scores stored in scores_15s.json / scores_pilot.json (gen = model on the frame vs
    GT, agree = model on the frame vs model on the real photo);
  * `repro`: the same computation redone here at 1024 (must match to the 3rd decimal);
  * `gt640`: the model's 1024 prediction resized (nearest) to the sim size against the stored PNG;
  * `server640`: the runtime server's own inference path (reefwatch_runtime TorchBackend, CPU) on
    the 640-px JPEG the sim actually sends, against the stored PNG - what a sim run should show.

The decode / confusion / score functions at the top are the reference for the C++ scorer in
UCheckpointVideoComponent (tools/tests/test_checkpoint_gt.py pins them).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "checkpoint_clips"
GT_DIR = CLIPS / "gt"
PIN_NCC = 0.9
IGNORE = 255
SCORE_LONG = 1024            # the original scoring resolution (pilot_score.LONG)

# ------------------------------------------------------------------ reference scorer (mirrors C++)
#: native classes and their mask colours (docs/PROTOCOL.md "Classes and palette")
NATIVE_NAMES = ("BLEACHED", "DEAD", "ALIVE", "ROCK", "OCEAN", "SAND", "OTHER")
NATIVE_RGB = ((0xf4, 0xec, 0x75), (0xea, 0x79, 0x79), (0x67, 0xd8, 0x8d), (0x6b, 0x4f, 0x3a),
              (0x68, 0xb9, 0xef), (0xf3, 0x84, 0x00), (0xe5, 0x91, 0xd6))
HEALTH_NAMES = ("LIVE", "BLEACHED", "DEGRADED", "OTHER")
HEALTH_RGB = ((0, 200, 80), (255, 255, 255), (200, 60, 40), (60, 60, 200))
#: native id -> scheme id (= CoralUnreal milestone_eval.LUT7)
SCHEMES = {"7c": ((0, 1, 2, 3, 4, 5, 6), 7),
           "6c_lenient": ((0, 1, 2, 1, 3, 4, 5), 6),       # DEAD = ROCK
           "4c_health": ((1, 2, 0, 2, 3, 3, 3), 4)}        # LIVE, BLEACHED, DEGRADED, OTHER


def decode_mask(rgb, palette=None):
    """Palette-coloured mask (H, W, >=3, RGB order) -> (class ids uint8, palette name).

    Exact colour match (the wire mask is lossless); unmatched pixels get 255. `palette` None
    picks whichever of 'native' / 'health' matches more pixels (the C++ prefers 'native' when the
    reply carried CLASS_FRAC_NATIVE, which is the same answer for any real reply)."""
    a = np.asarray(rgb)[..., :3].astype(np.uint32)
    key = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    out = {}
    for name, table in (("native", NATIVE_RGB), ("health", HEALTH_RGB)):
        ids = np.full(key.shape, IGNORE, np.uint8)
        for i, (r, g, b) in enumerate(table):
            ids[key == ((r << 16) | (g << 8) | b)] = i
        out[name] = ids
    if palette is None:
        palette = "native" if (out["native"] != IGNORE).sum() >= (out["health"] != IGNORE).sum() else "health"
    return out[palette], palette


def confusion(gt, pred, n):
    """Rows = GT, columns = prediction; GT 255 and prediction >= n are skipped."""
    gt, pred = np.asarray(gt), np.asarray(pred)
    keep = (gt != IGNORE) & (pred < n)
    return np.bincount(gt[keep].astype(np.int64) * n + pred[keep].astype(np.int64),
                       minlength=n * n).reshape(n, n)


def collapse(cm, lut, n):
    """A native confusion matrix -> the scheme's (rows and columns mapped through lut)."""
    out = np.zeros((n, n), np.int64)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            out[lut[i], lut[j]] += cm[i, j]
    return out


def miou(cm):
    """(mIoU over classes with a non-empty union, per-class IoU (nan = empty union), pixel acc)."""
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    m = float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")
    return m, iou, float(tp.sum() / max(1.0, cm.sum()))


def scores_from_confusion(cm, native=True):
    """What the sim writes per pinned frame: per scheme {miou, acc}, BLEACHED IoU, n pixels.
    native=False: cm is already 4c_health (the server answered in health colours)."""
    out = {}
    if native:
        for s, (lut, n) in SCHEMES.items():
            m, iou, acc = miou(collapse(cm, lut, n))
            out[s] = dict(miou=m, acc=acc)
        bleached = miou(cm)[1][0]
    else:
        m, iou, acc = miou(cm)
        out["4c_health"] = dict(miou=m, acc=acc)
        bleached = iou[1]
    out["bleached_iou"] = None if not np.isfinite(bleached) else float(bleached)
    out["n_pixels"] = int(np.asarray(cm).sum())
    return out


def score_mask(gt7, mask_rgb, palette=None):
    """GT (native ids, 255 ignore) vs a reply mask (RGB palette) -> scores_from_confusion."""
    ids, pal = decode_mask(mask_rgb, palette)
    gt7 = np.where(np.asarray(gt7) < 7, gt7, IGNORE).astype(np.uint8)   # anything but 0..6 = ignore
    if ids.shape != gt7.shape:                     # nearest: mask pixel (x * MW // GW, y * MH // GH), as in C++
        ys = (np.arange(gt7.shape[0]) * ids.shape[0]) // gt7.shape[0]
        xs = (np.arange(gt7.shape[1]) * ids.shape[1]) // gt7.shape[1]
        ids = ids[ys][:, xs]
    if pal == "native":
        return scores_from_confusion(confusion(gt7, ids, 7), True)
    lut = np.full(256, IGNORE, np.uint8)
    lut[:7] = SCHEMES["4c_health"][0]
    return scores_from_confusion(confusion(lut[gt7], ids, 4), False)


def gt_png_name(clip, frame):
    return f"{clip}_f{int(frame)}.png"


def pinned_entries(manifest):
    """(clip dict, pinned entry) for every scored frame: status pinned and NCC >= 0.9."""
    for c in manifest["clips"]:
        for p in c.get("pinned_photos") or []:
            if p.get("status") == "pinned" and (p.get("ncc") or 0.0) >= PIN_NCC:
                yield c, p


# ------------------------------------------------------------------ GT placement (CoralUnreal tools)
def coral_root():
    for line in (ROOT / "tools" / "paths.env").read_text(encoding="utf-8").splitlines():
        if line.startswith("CORALUNREAL="):
            return Path(os.path.expandvars(line.split("=", 1)[1].strip()))  # %USERPROFILE% etc.
    raise SystemExit("set CORALUNREAL in tools/paths.env")


def import_scoring():
    """CoralUnreal's alignment / metrics and the clip scoring scripts (sid per clip, GT loader)."""
    sys.path.insert(0, str(coral_root() / "scripts"))
    sys.path.insert(0, str(CLIPS / "scripts"))
    import milestone_videogen_analyze as V                  # noqa: E402
    import milestone_eval as E                              # noqa: E402
    import pilot_score                                      # noqa: E402
    import score15                                          # noqa: E402
    for s, (lut, _) in SCHEMES.items():                     # the reference tables are the eval's
        assert list(E.LUT7[s]) == list(lut), s
    assert tuple(V.SEVEN) == NATIVE_NAMES
    sids = {n: v[1] for n, v in pilot_score.CLIPS.items()}
    sids.update({n: v[1] for n, v in score15.CLIPS.items()})
    return V, E, pilot_score, score15, sids


def source_frames(V, clip, wanted):
    """{clip frame index: RGB frame at the scoring resolution}, decoded as the original scoring did."""
    name = clip["name"]
    halves = [CLIPS / "halves" / f"{name}_h1.mp4", CLIPS / "halves" / f"{name}_h2.mp4"]
    if name.startswith("k15_"):
        assert all(p.exists() for p in halves), halves
        n1 = V.probe(halves[0])["frames"]               # half 2 starts with the middle photo again
        plan = [(halves[0], {k: k for k in wanted if k < n1}),
                (halves[1], {k - (n1 - 1): k for k in wanted if k >= n1})]
    else:
        plan = [(CLIPS / "videos" / f"{name}.mp4", {k: k for k in wanted})]
    out = {}
    for path, need in plan:
        if not need:
            continue
        info = V.probe(path)
        for i, f in V.decode(path, info):
            if i in need:
                out[need[i]] = V.resize_long(f, SCORE_LONG) if max(f.shape[:2]) > SCORE_LONG else f.copy()
            if i >= max(need):
                break
    assert set(out) == set(wanted), (name, sorted(wanted), sorted(out))
    return out


def place_full(V, lab, al, shape):
    """V.place of a photo-resolution label map, pasted into a full frame of 255 (ignore)."""
    patch, (x0, y0, x1, y1) = V.place(lab, al, nearest=True)
    full = np.full(shape[:2], IGNORE, np.uint8)
    full[y0:y1, x0:x1] = patch
    return full, (x0, y0, x1, y1)


def to_size(lab, w, h):
    import cv2
    return lab if lab.shape[:2] == (h, w) else cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)


def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify", action="store_true", help="re-score on the CPU and compare (torch)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for --verify (default 4)")
    args = ap.parse_args(argv)

    import cv2
    from PIL import Image
    V, E, pilot_score, score15, sids = import_scoring()

    mpath = CLIPS / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    refs = {}
    for f in ("scores_15s.json", "scores_pilot.json"):
        refs.update(json.loads((CLIPS / f).read_text(encoding="utf-8")))
    GT_DIR.mkdir(parents=True, exist_ok=True)

    seg = backend = None
    if args.verify:
        import torch
        torch.set_num_threads(max(1, args.threads))
        cpu = torch.device("cpu")                       # never the GPU: someone may be using it
        seg = V.Seg(cpu)
        sys.path.insert(0, str(ROOT / "runtime"))
        from reefwatch_runtime.backend import TorchBackend
        from reefwatch_runtime.config import DEFAULT_CKPT
        backend = TorchBackend(DEFAULT_CKPT, device="cpu")
        assert backend.device.type == "cpu"

    by_clip = {}
    for c, p in pinned_entries(manifest):
        by_clip.setdefault(c["name"], (c, []))[1].append(p)

    rows = []
    for name, (c, pins) in by_clip.items():
        sid = sids[name]
        frames = source_frames(V, c, {int(p["frame"]) for p in pins})
        for p in pins:
            k, iid = int(p["frame"]), str(p["image_id"])
            fr = frames[k]
            ph = np.asarray(Image.open(E._photo(sid, iid)).convert("RGB"), np.uint8)
            g = pilot_score.gt(sid, iid, ph.shape)
            al = V.align(fr, ph)
            full, rect = place_full(V, g, al, fr.shape)
            gt = to_size(full, c["w"], c["h"])
            rel = f"gt/{gt_png_name(name, k)}"
            Image.fromarray(gt, mode="L").save(CLIPS / rel)
            p["gt"] = rel
            # the 640-px JPEG the sim sends must be this frame (index check)
            sim = np.asarray(Image.open(CLIPS / c["frames_dir"] / (c["frame_pattern"] % (c["first_frame"] + k))).convert("RGB"))
            a = cv2.cvtColor(sim, cv2.COLOR_RGB2GRAY).astype(np.float32)
            b = cv2.cvtColor(cv2.resize(fr, (sim.shape[1], sim.shape[0]), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_RGB2GRAY).astype(np.float32)
            frame_ncc = float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std() + 1e-6))
            row = dict(clip=name, key=p["key"], iid=iid, frame=k, gt=rel, align_ncc=r3(al["ncc"]),
                       manifest_ncc=p.get("ncc"), cover=r3(al["frame_cover"]), sim_frame_ncc=r3(frame_ncc),
                       gt_labelled_frac=r3(float((gt != IGNORE).mean())))
            if args.verify:
                gp = seg(fr)[0]
                rp = seg(ph)[0]
                P_rp, _ = V.place(rp, al, nearest=True)
                P_g, _ = V.place(g, al, nearest=True)
                x0, y0, x1, y1 = rect
                gpo = gp[y0:y1, x0:x1]
                ref = (refs.get(name, {}).get("keys", {}).get(p["key"]) or {}).get("schemes", {})
                sch = {}
                gp640 = to_size(gp, c["w"], c["h"])
                srv = backend.predict(sim)
                for s, (lut, nc) in SCHEMES.items():
                    L = np.full(256, IGNORE, np.uint8)
                    L[:7] = lut
                    gen = E.miou_of(E.confusion(L[P_g], L[gpo], nc))[0]
                    ag = E.miou_of(E.confusion(L[P_rp], L[gpo], nc))
                    sch[s] = dict(orig_gen=(ref.get(s) or {}).get("gen"), repro_gen=r3(gen),
                                  orig_agree=(ref.get(s) or {}).get("agree_miou"), repro_agree=r3(ag[0]),
                                  gt640=r3(miou(collapse(confusion(gt, gp640, 7), lut, nc))[0]),
                                  server640=r3(miou(collapse(confusion(gt, srv, 7), lut, nc))[0]))
                row["schemes"] = sch
                srv_s = scores_from_confusion(confusion(gt, srv, 7))
                row["server640"] = {k2: (r3(v) if isinstance(v, float) else v) for k2, v in srv_s.items()
                                    if not isinstance(v, dict)}
                row["server640"].update({s: dict(miou=r3(v["miou"]), acc=r3(v["acc"]))
                                         for s, v in srv_s.items() if isinstance(v, dict)})
            rows.append(row)
            print(f"[gt] {name} {p['key']} f{k} {iid}: align NCC {al['ncc']:.3f} (manifest {p.get('ncc')}), "
                  f"cover {al['frame_cover']:.2f}, sim-frame NCC {frame_ncc:.3f}, labelled {row['gt_labelled_frac']:.2f}"
                  + ("" if not args.verify else "  " + "  ".join(
                      f"{s} gen {v['orig_gen']}->{v['repro_gen']} agree {v['orig_agree']}->{v['repro_agree']} "
                      f"gt640 {v['gt640']} server640 {v['server640']}" for s, v in row["schemes"].items())),
                  flush=True)

    manifest["gt_about"] = ("pinned_photos[].gt: the pinned Baseline photo's 7-class test labels in this clip's "
                            "frame coordinates (w x h), 8-bit PNG of native class ids (0 BLEACHED, 1 DEAD, 2 ALIVE, "
                            "3 ROCK, 4 OCEAN, 5 SAND, 6 OTHER), 255 = ignore (outside the photo or unlabelled). "
                            "Evaluation only (tools/prepare_checkpoint_gt.py).")
    mpath.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"[gt] {len(rows)} pinned frames -> {GT_DIR}; manifest updated", flush=True)

    if args.verify:
        # gen (frame prediction vs placed GT) checks the placement: must match to rounding (+ CPU vs
        # the original CUDA-autocast numerics, <= 0.001 seen). agree compares two model outputs, so
        # it moves more with the numerics; reported, not gated.
        bad = [(r["clip"], r["key"], s, v) for r in rows for s, v in r["schemes"].items()
               if v["orig_gen"] is None or abs(v["orig_gen"] - v["repro_gen"]) > 0.0015]
        d_gen = max(abs(v["orig_gen"] - v["repro_gen"]) for r in rows for v in r["schemes"].values())
        d_agree = max(abs(v["orig_agree"] - v["repro_agree"]) for r in rows for v in r["schemes"].values())
        (GT_DIR / "verify.json").write_text(json.dumps(dict(
            about="tools/prepare_checkpoint_gt.py --verify (CPU). orig_* = scores_15s/scores_pilot.json; repro_* = "
                  "the same computation redone at 1024 on the CPU (the original ran on CUDA with autocast); gt640 = "
                  "1024 prediction resized to the sim size vs the stored PNG; server640 = runtime TorchBackend on the "
                  "sim's JPEG frame (model input 640 px, padded) vs the stored PNG.",
            gen_max_abs_diff=round(d_gen, 4), agree_max_abs_diff=round(d_agree, 4),
            mismatches=[list(b[:3]) for b in bad], frames=rows), indent=1) + "\n", encoding="utf-8")
        print(f"[gt] verify: gen max |diff| {d_gen:.4f}, agree max |diff| {d_agree:.4f}; "
              f"{len(bad)} gen mismatch(es) > 0.0015 -> {GT_DIR / 'verify.json'}", flush=True)
        for b in bad:
            print("   MISMATCH", b, flush=True)
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
