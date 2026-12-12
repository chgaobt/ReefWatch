# Checkpoint videos

Short underwater clips the simulator plays at **survey checkpoints**: during the lawnmower survey
the AUV stops, the camera feed is replaced by one of these clips at its own frame rate, every
frame goes to the detection server like a camera frame (same CSG2 request, but with no pose, so
nothing is added to the health map), the HUD shows the clip with the returned mask over it, and
the survey then carries on. How it runs in the sim: `docs/ARCHITECTURE.md`, "Checkpoint videos".

## The clips

Generated with **Higgsfield Kling 4.0** (1080p, 24 fps, H.264), each one **pinned to real
Baseline test photos**: the photos are given as keyframes, so the first / last (and for the 15 s
clips the middle) frame of the clip is the real photo, and the camera glides over the reef in
between. They are not real footage between the pinned frames.

| clip | location | length | source size | pinned photos (image id @ frame) | default playlist |
|---|---|---|---|---|---|
| `k15_kenya` | Kenya | 15 s, 361 frames | 1660x1244 | 4164913 @ 0, 4164915 @ 192, 4164916 @ 360 | 1 |
| `k15_red_sea` | Red Sea | 15 s, 361 | 1660x1244 | 4595461 @ 0, 4595463 @ 192, 4595465 @ 360 | 2 |
| `k15_chagos` | Chagos | 15 s, 361 | 1660x1244 | 5220510 @ 0, 5220525 @ 192, 5220533 @ 360 | 3 |
| `k15_norfolk` | Norfolk | 15 s, 361 | 1440x1440 | 6382752 @ 0, 6382753 @ 192, 6382754 @ 360 | 4 |
| `k15_la_paz` | La Paz | 15 s, 361 | 1660x1244 | 4944847 @ 0, 4944849 @ 192, 4944850 @ 360 | 5 |
| `k_ken_2f` | Kenya | 10 s, 241 | 1660x1244 | 4164905 @ 0, 4164909 @ 240 (start + end only) | 6 |
| `k_ken_3f` | Kenya | 10 s, 241 | 1660x1244 | 4164905 @ 0, 4164909 @ 240; middle photo not matched | 7 |
| `k_ken_3f_min` | Kenya | 10 s, 241 | 1660x1244 | 4164905 @ 0, 4164909 @ 240; middle photo not matched | 8 |
| `k_red_3f` | Red Sea | 10 s, 241 | 1660x1244 | 4595456 @ 0, 4595458 @ 113, 4595460 @ 240 | 9 |
| `s_ken_3f` | Kenya | 10 s, 241 | 1112x834 | Seedance 2.5, **known bad**: keyframe order wrong | no |

* **15 s clips (`k15_*`)** are two pinned halves joined at the middle photo: half 1 runs from the
  start photo to the middle photo, half 2 from the middle photo to the end photo, and the two
  meet at **8.0 s (frame 192)**. The halves are in `halves/`; the join statistics (flicker and
  speed at the join) are in `scores_15s.json` under `join`.
* **10 s pilot clips (`k_*`)** are single Kling generations from 2 or 3 keyframes; the 3-keyframe
  prompts did not always reproduce the middle photo (`scores_pilot.json`, `mid_note`).
* `s_ken_3f` (Seedance) puts the middle photo on the last frame and never shows the end photo. It
  is kept for reference and excluded from the default playlist (it can still be named with
  `-checkpointclips=`).
* `scores_15s.json` / `scores_pilot.json`: per clip the prompt, verdict, per-frame model scores,
  and under `keys` the pinned photos `a` / `b` / `c` (start / middle / end) with the matching
  frame index, image id and NCC against the real photo. `scripts/` holds the scoring tools that
  produced them.

## Prepared frames

Unreal does not decode H.264. `tools/prepare_checkpoint_clips.py` (standard library + ffmpeg on
PATH) extracts every frame once:

```
py -3 tools\prepare_checkpoint_clips.py            only clips whose frames are missing
py -3 tools\prepare_checkpoint_clips.py --force    re-extract everything
```

* `frames/<clip>/0001.jpg ...`: JPEG q ~95, long side 640 px, aspect kept (640x480; 640x640 for
  `k15_norfolk`), one file per source frame (~275 MB for all ten clips, not in git).
* `manifest.json`: per clip the name, fps, frame count, frame size, source size, location,
  verdict, the pinned photo ids + frame indices, and `in_default_playlist`; plus
  `default_playlist` (the order checkpoints cycle through).

The sim reads only `manifest.json`, `frames/` and `gt/`. If the manifest is missing, checkpoints are
disabled with a warning in the log.

## Ground truth: scoring the detector on the pinned frames

The 26 pinned frames (status `pinned`, NCC >= 0.9) ARE real Baseline test photos, so the sim
scores the detector on them. `tools/prepare_checkpoint_gt.py` (CoralUnreal checkout needed; run
with CoralUnreal's `scripts\py_capstone.cmd`) puts each photo's Baseline 7-class labels into
frame coordinates with the original scoring's own alignment (`V.align` / `V.place` on the frame
at 1024 px, outside the photo = ignore), resizes them nearest to the sim size and writes

* `gt/<clip>_f<frame>.png`: 8-bit native class ids (0 BLEACHED, 1 DEAD, 2 ALIVE, 3 ROCK, 4 OCEAN,
  5 SAND, 6 OTHER), 255 = ignore; and a `gt` path on that pinned entry of `manifest.json`
  (`prepare_checkpoint_clips.py` keeps it when it rewrites the manifest);
* with `--verify` (CPU only): `gt/verify.json`, the original key scores re-computed (gen mIoU
  within 0.001 of `scores_*.json`) plus `server640`, the runtime server's own path on the 640-px
  JPEG the sim sends against the PNG - what a sim run should report for that frame.

**These are test labels: evaluation only, never copy them where a training script reads.**
In the sim (`docs/ARCHITECTURE.md`, "Video checkpoints") the clip stops on each labelled frame
until its mask is back (max 1.5 s), asks for the 7 native classes for it, and writes per-frame and
pooled 7c / 6c_lenient / 4c_health mIoU, BLEACHED IoU and pixel accuracy to `checkpoints.json`.
Tests: `tools/tests/test_checkpoint_gt.py`.

## Adding a clip

1. Put the video in `videos/<name>.mp4` (any size; 24 fps or any constant rate).
2. Optionally add an entry `<name>` to `scores_15s.json` or `scores_pilot.json` with `loc`
   (shown on the HUD banner), `verdict` and `keys` (`a`/`b`/`c` with `iid`, `frame`, `t`,
   `status`) so the manifest carries the location and the pinned photos.
3. Run `py -3 tools\prepare_checkpoint_clips.py`.
4. It is not in the default playlist unless its name is added to `DEFAULT_PLAYLIST` in the
   script; it can always be played with `-checkpointclips=<name>,...`.
