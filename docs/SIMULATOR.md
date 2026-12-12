# ReefWatchSim

The ReefWatch simulator: an AUV flies over a Gaussian-splat scan of a real reef (Tabuhan P1, Bali)
in Unreal Engine 5.8. It streams its camera over TCP to a detection server, which sends back a
per-pixel coral-health mask and builds a live 2.5D reef-health map. On the PC the detection server
is a Python/PyTorch process (`runtime/`). On the Kria KV260 FPGA the link is one-way: Unreal
streams frames and pose to the board (`-sendonly`), and the board runs detection and the health
map itself (`board/`, see "Running on the Kria KV260" below).

![survey in progress](docs/img/sim_survey_2026-10-19_t200s.jpg)

## Play it

Double-click **ReefWatch** on the desktop (or run `tools\play.bat`). It starts the detection
server (milestone R34-DAPPM on the PC GPU) with session recording on, waits until it is ready,
opens the game fullscreen on the start screen, and stops the server when you quit.

- **Start** loads the reef (a loading screen stays up until all 9 splat tiles report loaded) and
  puts you in the AUV. **Auto Survey** does the same and flies the lawnmower survey (P takes over).
- While driving, two small screens: **A = the camera view** (the exact frames sent to the model)
  and **B = the model's mask**, colour-coded. Tab opens the full health map.
- **Esc** pauses: the controls, **Settings** (per screen: corner, size, opacity, on/off; the
  health-map inset; the **water look**), main menu, quit. Settings are kept in
  `unreal\ReefWatchSim\Saved\ReefWatchSettings.json`.
- **Water look** (Settings, applied live): **Training-matched** (default; colour statistics fitted to the
  photos the model was trained on), **Tabuhan** (the measured site look the sim used before: green, hazy),
  **Clear** (clear oceanic water) or **Off** (no water). It changes your view and the model camera alike.
  Details and the fit: `docs/WATER_LOOK.md`.
- Every session is recorded to `out\sessions\<date_time>\`: `recording.csgrec` (every frame
  Unreal sent, byte for byte, for a replay on the KV260) and `pc\frames\` (every PC mask and
  minimap, in the board's `--log-frames` format) plus `pc\map\`. `board\tools\make_compare_video.py`
  compares the PC run with the board's replay frame by frame (`board/README.md`, section 8).

`tools\play.bat windowed` runs in a 1600x900 window, `tools\play.bat r18` with the lighter model.
Fullscreen renders the 3D view at 75 % (`r.ScreenPercentage 75`; the HUD stays sharp and the 640x360
model camera is unaffected) because the laptop GPU also runs the model; `tools\play.bat fullres` turns that off.
`powershell -File tools\make_shortcut.ps1` recreates the desktop shortcut (icon `tools\reefwatch.ico`).

![start screen](docs/img/game_start_screen.jpg)
![driving: screen A camera, screen B mask](docs/img/game_hud_screens.jpg)
![settings](docs/img/game_settings_water.jpg)
![water looks: training photos | old (Tabuhan) | new (Training-matched)](docs/img/water_look_grid.jpg)

## Run it (development and scripted runs)

```
tools\link_external.bat          once: links the splat tiles and the 3DGS plugin (nothing is copied)
tools\build_unreal.bat           build the C++ module (Unreal closed)
tools\run_demo.bat               detection server + simulator; fly by hand, P starts the autopilot
```

`-autosurvey`, `-boardnav`, `-sendonly` and `-nomenu` skip the start screen, so the scripted runs
below behave as before; `tools\run_sim.bat` without them shows the start screen over the reef.
`-boardnav [-drop=random[:seed]|here]`: the KV260 (board program with `--reply`) drives the survey
patch by patch and Unreal flies its waypoints (`docs/ARCHITECTURE.md`, "Board navigation"; console
`BoardNav`).
`-water=training|tabuhan|clear|off` picks the water look for one run without touching the saved
setting (e.g. `tools\run_sim.bat -autosurvey -water=tabuhan`); the log says `WATER: active preset ...`.

Variants:
- `tools\run_demo.bat autosurvey`: flies the whole reef unattended (about 7 minutes), quits, and saves
  the health map to `out\survey_<date>_<time>\`.
- `tools\run_demo.bat r18`: uses the lighter 4-class ResNet-18 model instead of the 7-class milestone model.

**Video checkpoints.** The survey (Auto Survey, `-autosurvey`, or P) stops at 3 checkpoints evenly
spaced along the part of the route it will fly. At each one the AUV holds station, the camera feed
is replaced by a short reef clip (`data/checkpoint_clips/`, Kling clips pinned to real Baseline
test photos) played at its own 24 fps, the detector segments every frame it can, and the HUD shows
the clip with the mask over it under a "not added to the health map" banner. The clip frames are
sent without a pose, so the health map is untouched; the survey then resumes where it stopped
(the pause does not count against `-autosurveylimit`). `-checkpoints=N` (0 = off),
`-checkpointclips=k15_kenya,k_red_3f` (playlist, cycles), K for one on demand. A summary of each
checkpoint goes to the log (`CHECKPOINT_SUMMARY`) and to `checkpoints.json` in the survey's out
folder (`tools\run_demo.bat autosurvey`), else `unreal\ReefWatchSim\Saved\checkpoints_<time>.json`.
Prepare the frames once with `py -3 tools\prepare_checkpoint_clips.py` (ffmpeg on PATH). Details:
`docs/ARCHITECTURE.md`, "Video checkpoints".

You can also start the two halves yourself: `tools\start_server.bat`, wait for `READY`, then `tools\run_sim.bat`.

Requirements:
- UE 5.8 at `C:\Program Files\Epic Games\UE_5.8`, or set `UE_ROOT`.
- Visual Studio 2022.
- The CoralUnreal checkout that holds the splat data and the LCC4Unreal plugin; its paths are in `tools\paths.env`.
- The CoralCapstone Python environment (see `runtime/README.md`).

Run one Unreal process at a time; the reef is ~2.75 GB of splats on an 8 GB GPU.

## Controls

| key | action |
|---|---|
| W/S/A/D or arrows | move |
| Q/E or PgDn/PgUp | depth |
| mouse | turn and pitch |
| Shift / Ctrl | fast / slow |
| P | survey autopilot on/off (joins the lawnmower route at the nearest waypoint) |
| K | video checkpoint now: hold station and run detection on the next clip (K again ends it) |
| C or V | perception / chase camera |
| M | cycle the HUD layouts (two screens, mask PIP, overlay, full-screen mask, split, status) |
| Tab | full health map |
| H / N / B | health-map inset / reset health map / world health overlay |
| L | headlight |
| Esc | pause menu: controls, settings, main menu, quit |

## Layout

```
unreal/ReefWatchSim/   the Unreal project: C++ module ReefWatchSim, the AUV map, water post-process (6 MB)
runtime/               detection server + health map (Python package reefwatch_runtime, tests)
board/                 the KV260 program: one-way receiver, DPU inference, health map on the board
data/                  survey route, health-map inputs (DEM, bleaching GT); data/splats/ = junctions
tools/                 play (the game launcher + desktop shortcut), link, build, run and check scripts
docs/                  ARCHITECTURE.md (Unreal side), PROTOCOL.md (wire contract), FPGA_INTERFACE.md,
                       PORT_LOG.md (what was ported from CoralUnreal and why)
out/                   survey outputs and recorded game sessions (out/sessions/, not in git)
```

## Detection over the port

The simulator sends raw RGB frames (640x360) plus the camera pose. The server replies with a 4-class mask (LIVE,
BLEACHED, DEGRADED, OTHER), map metrics and a minimap image. The protocol is CSG2 on TCP 5556:
see `docs/PROTOCOL.md`. `docs/FPGA_INTERFACE.md` explains how the KV260 takes the server's place.

Measured on the dev laptop (8 GB GPU), with Unreal capped at 30 fps and the camera captured at 10 Hz:

| model | seg fps, cool GPU | seg fps, full 7-min survey | end-to-end ms |
|---|---:|---:|---:|
| milestone R34-DAPPM, 7-class (default) | 9.9 | 7.6 | ~220 |
| ResNet-18 (`r18`) | 10.0 | 9.8 | ~130 |

On the PC the splat renderer and the model share one GPU. On the real system detection runs on the
FPGA, so this contention exists only on the dev PC. Details: `docs/ARCHITECTURE.md`, "Performance settings".

## Running on the Kria KV260

The board receives frames and pose one-way and keeps its results. Unreal never waits for an answer.

```
(board)  ./run_board.sh --backend vart                         in reefwatch/board, after the setup in board/README.md
(PC)     tools\run_sim.bat -sendonly -segserver=192.168.1.2      HUD: "STREAMING TO 192.168.1.2:5556 · N fps sent"
(PC)     python board\tools\viewer.py --host 192.168.1.2         optional: board status + live minimap (port 5557)
```

`board/README.md` covers the cable and static IPs, copying the program over, the
first-15-minutes checklist (OS, numpy, VART, DPU overlay, pipe test with `--backend none`, then
`vart`) and what is still unverified on real hardware. To rehearse without the board, run
`tools\run_board_local.bat` (the same program on the PC, torch in place of the DPU) and
`tools\run_sim.bat -sendonly -segserver=127.0.0.1`.

![send-only HUD](docs/img/sim_sendonly_2026-10-25.jpg)
