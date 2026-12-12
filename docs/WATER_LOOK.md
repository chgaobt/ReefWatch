# Water look: the training-matched preset and the runtime switch

Date 2026-10-27. The sim's underwater look (`PPV_Underwater` → `M_UW_ImageFormation`, driven by
`/Game/Underwater/MPC_Water`) was the Tabuhan "moderate" preset (Jerlov 3C), fitted to raw GoPro frames
from the Tabuhan site. It is greener and murkier than the photos the coral model was trained on. This
note fits a new preset, **`training`** ("Training-matched", now the default), to the colour statistics of
the training photos by the method of the Tabuhan fit (CoralUnreal `artifacts/reports/PHASE8_ITERATION2.md`),
verifies it on real renders, and documents the Settings switch: Training-matched / Tabuhan / Clear / Off.

![training samples | old sim | new sim](img/water_look_grid.jpg)

*Left: training photos (train split). Middle: the old look (Tabuhan). Right: the new look (Training-matched).
The middle and right columns are the frames the model receives (640x360 SegCapture) at the same pose.*

![the four presets, player view](img/water_look_presets.jpg)

*The four Settings choices at two poses (the player's screen; the model camera gets the same look).*

## 1. Reference images: what the deployed model was trained on

ReefWatchSim's default model is `MILESTONE_R34_DAPPM_7c.pt` = run `P3_rare_E2_all_cs_s2` (CoralUnreal
`artifacts_v2/milestone_run/MILESTONE_MODEL.md`, `trainer/matrix_phase3.json`). Its training set:

* the **train split** of the Sonnet 7-class exports `sonnet7_{kenya, red_sea, chagos, la_paz, norfolk, raja}`
  (`data/dataset_browser/exports/.../processed/train_512`): 870 + 577 + 573 + 135 + 41 + 48 = 2244 photos;
* the **CoralScapes v2 train split** (`data/coralscapes_v2/processed/train_512`): 1790 frames, 33 sites.

Not used anywhere here: the `*_heldout` exports (validation), the R2/Baseline test photos (never exported),
CoralScapes validation/test.

**Sample:** 479 images, stratified per source and round-robin over sites inside a source (seed 0): 60 per
Sonnet location (all 41 Norfolk, all 48 Raja Ampat) and 150 CoralScapes frames. Downscaled to long side 640
(the sim frame width). The pooled reference weights every image by its source's share of the 4034
training images (the model's view of the data); a sources-equal pooling is given for comparison.

## 2. Statistics (same as the Tabuhan fit, with label masks instead of row bands)

Defined in `tools/water/water_stats.py`, identical to CoralUnreal `measure_kappa.py` / `image_stats.py`:

| statistic | definition |
|---|---|
| far-field water R/G, B/G | mean **linear** RGB (sRGB-decoded) over water pixels, then the ratios (mean over images first, as `measure_kappa`) |
| kappa | median linear luminance (Rec.709) of water / of reef, per image; median over images with water |
| reef R/G, B/G | mean linear RGB over reef pixels |
| reef L*, L* | mean CIE L* (OpenCV Lab) over reef pixels / the whole frame |
| rms | std of sRGB luma (0.299/0.587/0.114) over the frame ("rms contrast") |
| span | p99 − p1 of luma, LSB |

Water and reef pixels: most training photos are top-down quadrats with no water, so the Tabuhan rule (top
12 % of rows = water) would be wrong. The labels are used instead. Sonnet 7c: water = OCEAN, reef =
BLEACHED/DEAD/ALIVE/ROCK/SAND (OTHER and ignore excluded). CoralScapes: water = "water column" (93), reef =
every benthic class (unlabelled, background, dark, fish, human, human-made, transect, trash, water column,
water surface excluded). Water statistics only come from images where water is at least 2 % of the frame
(158 of 479). In the sim the same masks come from the captured depth: water = line-of-sight range ≥ 20 m
(nothing of the reef behind it), reef = anything rendered within 6 m.

**Like for like in the sim** (as iteration 2 compared real-matched poses): the reef statistics (reef
chromaticity, reef L*, L*, rms, span) come from the close views the photos resemble and the AUV flies
(survey -60° at 1.2 m, near-nadir at 1.5 m); the water statistics and kappa from the views that show open
water (start pose, forward views over a plot edge, oblique views).

### Measured (medians; the pooled row is the fit target)

| set | n img (with water) | far water R/G | far water B/G | kappa | reef R/G | reef B/G | reef L* | L* | rms | span |
|---|---|---|---|---|---|---|---|---|---|---|
| kenya (870 train) | 60 (29) | 0.417 | 1.989 | 0.763 | 1.505 | 1.065 | 24.8 | 24.0 | 0.139 | 155 |
| red_sea (577 train) | 60 (39) | 0.412 | 2.408 | 2.189 | 0.857 | 1.195 | 24.6 | 26.3 | 0.161 | 164 |
| chagos (573 train) | 60 (48) | 0.399 | 4.849 | 0.606 | 1.033 | 1.064 | 36.1 | 34.5 | 0.205 | 208 |
| la_paz (135 train) | 60 (3) | 0.653 | 1.061 | 1.542 | 0.887 | 0.989 | 53.0 | 52.9 | 0.153 | 165 |
| norfolk (41 train) | 41 (2) | 0.932 | 0.974 | 0.091 | 0.980 | 0.806 | 47.2 | 46.6 | 0.209 | 224 |
| raja (48 train) | 48 (3) | 0.249 | 0.951 | 0.416 | 0.317 | 0.892 | 46.2 | 46.4 | 0.195 | 189 |
| coralscapes (1790 train) | 150 (34) | 0.152 | 1.513 | 1.065 | 0.585 | 0.867 | 54.8 | 51.9 | 0.170 | 176 |
| **training, pooled** (image-weighted) | 479 (158) | **0.283** | **2.255** | **0.999** | **0.837** | **0.994** | **42.1** | **41.6** | **0.169** | **176** |
| training, pooled IQR (p25-p75) | | 0.10-0.57 | 1.74-3.77 | 0.49-2.29 | 0.54-1.09 | 0.83-1.17 | 28.0-53.9 | | 0.136-0.196 | |
| training, pooled (sources equal) | | 0.376 | 2.505 | 0.936 | 0.911 | 0.981 | 43.2 | 42.9 | 0.178 | 182 |
| old sim: Tabuhan | 23 (7) | 0.246 | 0.716 | 0.852 | 0.502 | 0.715 | 56.8 | 56.8 | 0.121 | 130 |
| **new sim: Training-matched** | 23 (7) | **0.250** | **1.672** | **1.749** | **1.094** | **1.046** | **39.6** | **41.7** | **0.191** | **188** |
| sim: Clear | 23 (7) | 0.155 | 0.884 | 1.338 | 0.646 | 0.578 | 52.4 | 52.6 | 0.203 | 195 |
| sim: Off (no water) | 23 (7) | - | - | - | 1.213 | 0.619 | 33.4 | 33.4 | 0.242 | 195 |

Sim rows: real Unreal renders, the model-camera frames of the 23 probe poses (`out/water_fit/probe4`,
`tools/water/probe_poses.json`): start pose, 4 forward views over a plot edge, 3 oblique views, 4 survey views
plus 8 poses sampled along the shipped survey route (-60°, route altitude), 3 near-nadir views. Reef columns
from the 12 survey + 3 nadir views, water columns from the 8 views with open water.

Same statistics on the frames the model actually received in two identical 75 s autosurveys (section 5,
whole frame, no water in view): Tabuhan L* 49.4, rms 0.149, R/G 0.50, B/G 0.73, span 148;
Training-matched L* 36.6, rms 0.215, R/G 1.28, B/G 1.15, span 196.

What the old look got wrong, in numbers: the training water is **blue** (B/G 2.3, Tabuhan 0.72), the reef
is **neutral** (R/G 0.84, Tabuhan 0.50: 60 % of the red), the frames are **darker** (reef L* 42 vs 57)
and have **more contrast** (rms 0.169 vs 0.121; 0.07 in the far views). The training sources disagree
strongly with each other (reef L* 25 for Kenya and the Red Sea, 53-55 for La Paz and CoralScapes; kappa 0.4 to
2.2), so the target is the centre of a wide distribution, not a single look.

## 3. Fitting (offline, then real renders)

**Capture once.** A developer probe in the game (`ARWWaterProbe`, `-waterprobe=<dir>`) flies the AUV to
fixed poses and, from the SegCapture viewpoint with its exact post-process (manual exposure, +0.70 EV
capture bias), saves the water-off linear scene colour J (`SCS_SceneColorHDR`), the scene depth, and the
final LDR frame of every requested preset (optionally the player's screen too). One run takes about 2 minutes.

**Model** (`tools/water/sim_model.py`). The medium is `M_UW_ImageFormation` line for line (range from depth
with the 3x3 min dilation and the 1/cos line-of-sight correction; `I = J·Ambient·AmbientScale·e^{-βD d} +
Binf·BinfScale·PreExposure·(1−e^{-βB d})`; `·WBGain·ExposureGain`). The camera (Unreal tonemapper + exposure)
is not taken from engine source. It is calibrated from the probe's own frames: a 3x3 matrix, then a per-channel
monotone curve in log x, fitted on the water-off and preset renders. Two findings came out of this:

* **The veil term carries the view's pre-exposure.** The captured J is already pre-exposed, while the material
  multiplies its constant `Binf` by `ResolvedView.PreExposure`. Relative to J the veil is ×1.65-1.70 (fitted;
  the +0.70 EV capture bias predicts 2^0.7 = 1.62). Without this factor the model was 26-32 LSB off; with it 5-7 LSB.
* **The `UnderwaterFog` actor has no effect on the model's frames.** Renders with the fog on and off are identical
  (the splats are not fogged), so the per-channel haze lives entirely in the post-process material. The fog
  is still set per preset, for the player's view of non-splat geometry.

Model check, leave-one-preset-out (calibrated without the preset it predicts): 3.4-4.1 LSB mean absolute error
on Tabuhan, 6.7-7.5 on Clear, 5.8-7.7 on Training-matched; in-sample 2-7 LSB. Statistics are reproduced to a
few percent; the model over-predicts reef red on the training look by about 6-8 % and under-predicts water red on Clear.

**Fit** (`tools/water/fit_training.py`). Base water type: **Jerlov IB-II** (Solonenko & Mobley 2015 idx 18,
the CoralUnreal `clear` preset: beam c, βB, K_d, B∞ chromaticity). The training photos come from oceanic
and fringing reefs (Red Sea, Chagos, Kenya, Raja Ampat, the Red Sea sites of CoralScapes) whose open water is
measured blue (B/G 2.3), i.e. oceanic Jerlov I-II, not coastal 3C. Six unknowns, each tied to one target
as in iteration 2, solved by weighted least squares over seven targets (kappa weight 0.3, others 1) on
half-resolution model renders:

| parameter | kind | shipped value | target it moves |
|---|---|---|---|
| βB | **physical** (IB-II literature, unchanged) | 0.392, 0.168, 0.199 | - |
| reef depth z → `Ambient` = E(z)/E_G(z), `AmbientScale` = E_G(z)/E_G,3C(5 m), B∞ × E(z)/E(5 m) | **physical** (K_d of IB-II, Sea-thru Eq. 5/7) | z = 5.56 m → Ambient 0.404, 1, 1.124; AmbientScale 2.012; Binf 0.0415, 0.3328, 0.4535 | reef chromaticity |
| βD = s·c | c physical, **s empirical** (as iteration 2), bounded s ≤ 1 (βD = a + (1−η)b ≤ c) | s = 0.989 → 0.597, 0.256, 0.303 | rms contrast |
| `BinfScale` | **empirical** (veil magnitude, the kappa re-anchor of REVIEW_PHYSICS F3) | 0.921 | kappa |
| `WBGain` | **camera, empirical** (auto-white-balance emulation) | 3.682, 1, 1.136 | far-field water R/G, B/G |
| `ExposureGain` | **camera, empirical** (auto-exposure emulation) | 0.556 | reef L* |
| `SkyColor`, `DeepColor` | derived (L_sky = 4.56 / (Ambient·AmbientScale), PHASE4_5) | 5.614, 2.267, 2.017 / ×0.03 | - |
| caustics, snow, glitter, fog block | unchanged from `clear` | CausticStrength 0.45, SnowDensity 0.10 | - |

The red white-balance gain of 3.68 is large but within what underwater auto white balance does (the
GoPro-fitted `clear` preset already used 1.84). It is labelled empirical.

**Iterations** (bounded, as in iteration 2). "close" = the close views the reef statistics come from;
"real" = measured on an Unreal render, "model" = predicted by the offline model.

| # | what | water R/G | water B/G | kappa | reef R/G | reef B/G | reef L* | rms |
|---|---|---|---|---|---|---|---|---|
| | target (training pooled) | 0.283 | 2.255 | 0.999 | 0.837 | 0.994 | 42.1 | 0.169 |
| 1 | all 15 poses pooled, kappa weight 0.7 (model; real on probe2: 0.193 / 2.197 / 0.673 / 0.777 / 0.998 / 41.7 / 0.178) | 0.267 | 2.297 | 0.620 | 0.941 | 1.051 | 43.0 | 0.167 |
| | ...but on its survey views alone (real) | | | | 1.195 | 0.929 | 44.2 | 0.229 |
| 2 | like for like (reef from close views), s ≤ 1, kappa weight 0.3, camera re-calibrated with iteration 1's renders (model) | 0.274 | 1.777 | 1.718 | 0.902 | 1.229 | 42.1 | 0.170 |
| 2 | **shipped**, real, 15 poses (probe3) | **0.232** | **1.690** | **1.756** | **0.863** | **1.173** | **41.7** | **0.182** |
| 2 | **shipped**, real, 23 poses incl. 8 on the survey route (probe4) | 0.250 | 1.672 | 1.749 | 1.094 | 1.046 | 39.6 | 0.191 |
| 2 | **shipped**, real, survey views only (12) | | | | 1.234 | 1.030 | 38.5 | 0.196 |
| 3 | refit on the 23 poses (model) | 0.251 | 1.763 | 1.662 | 1.020 | 1.230 | 41.8 | 0.174 |
| 4 | reef statistics from survey views only, water R/G weight 0.5 (model) | 0.157 | 1.648 | 1.610 | 0.871 | 1.309 | 42.0 | 0.181 |

Iteration 1 matched the pooled numbers, but only because it averaged red close views with blue far views:
its survey views (what the model mostly gets) were red and over-contrasted. Iteration 2 fits like with like
and is shipped. Iterations 3 and 4 move the survey-view reef red down only by turning the reef equally far
too blue (B/G 1.23-1.31) and the water redless, so they were not taken (predicted, not rendered).

**Where it still misses** (shipped preset, real renders):

* **Survey-view reef chromaticity:** the route's survey views are reddish, R/G 1.23 (target 0.84, training
  p75 1.09; the Kenya source median is 1.5); the recorded survey frames give 1.28. Making them less red
  makes them bluer by the same amount (iterations 3-4). The cause is structural: the splat colours carry
  little blue (water-off reef B/G 0.62, the Tabuhan reconstruction's own colour), while the training water is
  bluer (B/G 2.3) than an IB-II veil can make at a white balance that keeps the reef neutral. A clearer base
  type (Jerlov I/IA) is the physical next step, but its tables were not available here, so it was not invented.
* **Water:** far-water B/G 1.67-1.69 (target 2.26) and R/G 0.23-0.25 (0.28): blue, a bit less saturated than
  the photos. Kappa 1.75 (target 1.0): the open water is brighter than in the median photo, inside the IQR
  (0.49-2.29). Open water is rare in the AUV's frames.
* Whole-frame L* of the survey frames 36.6-38.5 against 41.6: slightly darker than the photo median (inside the IQR).

## 4. Runtime switch

| what | where |
|---|---|
| presets | `data/water/water_presets.json` (read at startup; `-waterpresets=<file>` loads another); a built-in copy of the same JSON is compiled in (`ReefWatchWaterBuiltin.inl`) and used, with a warning, if the file is missing. Both are written by `tools/water/make_presets.py` |
| choices | `training` (default), `tabuhan` (= `tools/port/mpc_water_demo.json`, the asset defaults, the old look), `clear` (CoralUnreal `presets.clear`, Jerlov IB-II), `off` (`WaterEnable` 0, PPV off, fog / snow / surface hidden) |
| Settings page | "Water" row: four buttons and a one-line description of the active preset; applied live, saved to `Saved/ReefWatchSettings.json` as `"water": "<key>"`. "Reset to defaults" goes back to Training-matched. Screenshot: `docs/img/game_settings_water.jpg` |
| command line | `-water=training\|tabuhan\|clear\|off` for that run (the saved setting is not changed) |
| console | `RWWater <key>` (live, not saved), `RWMenu water=<key>` (as the button: live + saved), `RWWaterParam <MPC name> <v> [g b]` (tuning, live) |
| how it applies | `FReefWatchWater::Apply` sets every scalar and vector of the preset on the world's MPC_Water **instance** (`UKismetMaterialLibrary::Set*ParameterValue`), enables/disables `PPV_Underwater`, shows/hides `UnderwaterFog` / `MarineSnow` / `OceanSurface` and sets the fog colour/density. Asset defaults are never written. `AAUVGameMode::BeginPlay` applies the startup choice |
| log | `LogCoralAUV: WATER: active preset '<key>' (<label>) [start, from settings \| command line -water= \| default \| settings menu \| console RWWater] ...` at start and on every change |
| recordings | the CSG2 request `flags` carry the active look in bits 8-11 (1 training, 2 tabuhan, 3 clear, 4 off, 0 = older client; `docs/PROTOCOL.md`). Servers and the board ignore the bits; `--record` keeps them. `python tools/water/measure_recording.py <recording.csgrec>` prints the look and the frame statistics |

One post-process volume drives every camera, so the player's view and the model's SegCapture always share
the look. That is the point: the model should get in-distribution input.

## 5. Short A/B survey with the server

Two identical runs (`out/water_fit/ab_run.sh`): detection server (milestone R34-DAPPM, `--record`), then
`-autosurvey -autosurveylimit=75 -autosurveyquit` with `-water=tabuhan` and with `-water=training`. Both flew
the same 75 s (waypoints 1-29 of 154). The recordings report the look in every frame (159/159 `tabuhan`,
143/143 `training` in the sampled frames). Model output, 4-class pixel fractions per frame, paired by world
time (690 pairs, `tools/water/compare_sessions.py`):

| class | Tabuhan | Training-matched | paired difference (sd) |
|---|---|---|---|
| LIVE | 0.615 | 0.520 | −0.094 (0.268) |
| BLEACHED | 0.007 | 0.020 | +0.013 (0.059) |
| DEGRADED | 0.107 | 0.087 | −0.020 (0.173) |
| OTHER | 0.271 | 0.373 | +0.102 (0.207) |

The model's output changes with the look: less LIVE, more OTHER (sand/rock/water), slightly more BLEACHED.
This is one short run per look with no ground truth, so it says nothing about accuracy.

## 6. Reproduce

```
set PY=C:\Users\nicho\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe
set PYTHONPATH=C:\Users\nicho\Projects\CoralCapstone\.venv\Lib\site-packages
%PY% tools\water\measure_training.py                       training statistics -> out\water_fit\training_stats.json
%PY% tools\water\make_probe_poses.py                       the probe poses (from the DEM and the survey route)
UnrealEditor.exe <uproject> /Game/Maps/LVL_ReefWatch_AUV -game -nomenu ^
    -waterprobe=out\water_fit\probe -waterprobepresets=off,tabuhan,clear,training [-waterprobeshots]
%PY% tools\water\fit_training.py out\water_fit\probe       -> tools\water\training_fit.json (+ out\water_fit\fit_raw.json)
%PY% tools\water\make_presets.py                           -> data\water\water_presets.json + ReefWatchWaterBuiltin.inl
(probe again)  then  %PY% tools\water\verify_look.py out\water_fit\probe   -> statistics + docs\img grids
%PY% tools\water\compare_sessions.py <session A> <session B>               A/B of two recorded surveys
```

Rebuild (`tools\build_unreal.bat`) only to refresh the compiled-in fallback; the game reads the JSON.

## Files

| file | what |
|---|---|
| `unreal/.../ReefWatchWater.h/.cpp`, `ReefWatchWaterBuiltin.inl` | presets, apply, command line, console helpers |
| `unreal/.../RWWaterProbe.h/.cpp` | the developer probe (only with `-waterprobe=`) |
| `ReefWatchSettings.*`, `ReefWatchMenu.*`, `AUVPlayerController.*`, `AUVGameMode.cpp` | "water" setting, Settings row, console, startup apply |
| `LiveSegComponent.cpp`, `SegNetClient.*` | water-look id into CSG2 flags bits 8-11 |
| `runtime/reefwatch_runtime/protocol.py`, `docs/PROTOCOL.md` | `WATER_LOOK` bits documented (`water_look(flags)`) |
| `data/water/water_presets.json` | the runtime presets |
| `tools/water/*.py`, `tools/water/probe_poses.json`, `tools/water/training_fit.json` | measurement, model, fit, verification, the fit record |
