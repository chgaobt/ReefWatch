# ReefWatch runtime

Python side of the simulator: the **detection server** the Unreal AUV streams its camera to
(CSG2 protocol on TCP 5556, `docs/PROTOCOL.md`) and the **live 2.5D reef health map** it builds
from the class masks and camera poses.

```
runtime/
  reefwatch_runtime/
    server.py        TCP server: framing, clients, colourising, map scheduling, status line, CLI
    protocol.py      CSEG v1 / CSG2 v2 wire format (the single Python definition)
    backend.py       Backend seam: predict(rgb) -> class ids; TorchBackend (CUDA / CPU)
    model.py         inference-only networks (R34-DAPPM-FPN, R18/R34-FPN), checkpoint loader, class tables
    config.py        default paths (model, DEM, GT) and env overrides
    session.py       `--record`: the session recording (.csgrec + PC masks in the board's frame-log format)
    healthmap/       engine.py (ray-cast voting on the DEM) + runner.py (live wrapper, metrics, minimap) + png.py (zlib PNG, no Pillow)
  tools/
    fake_client.py   stand-in Unreal client + benchmark
    make_survey_route.py  offline: regenerates data/survey/tabuhan_p1_lawnmower.json (the autopilot route) from the DEM
    run_tests.bat    runs tests/ with the right interpreter
  tests/             protocol, server end-to-end, health map, survey route (unittest, ~5 s on the GPU)
```

## Run

```bat
tools\start_server.bat
```

Wait for `READY on 127.0.0.1:5556`, then start the simulator. The server prints one status line
per second (`fps | infer ms | total ms | map ms | resolution | rx/tx MB/s | vram | client`).
Ctrl+C stops it. Clients may disconnect and reconnect at any time; the model is never reloaded.

Python runs on the signed uv interpreter with the CoralCapstone venv's site-packages on
`PYTHONPATH` (Smart App Control blocks venv launchers); `start_server.bat` sets that up. By hand:

```bat
set PYTHONPATH=<ReefWatchSim>\runtime;C:\Users\nicho\Projects\CoralCapstone\.venv\Lib\site-packages
C:\Users\nicho\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe -m reefwatch_runtime --help
```

Needs: torch, timm, numpy, Pillow (opencv optional, for JPEG input). `protocol.py` and `healthmap/` need
only numpy (PNG output falls back to a zlib encoder without Pillow); the KV260 program in `board/`
uses them as they are.

## Configure

| what | default | change with |
|---|---|---|
| model | `..\ReefWatch\segmentation\weights\MILESTONE_R34_DAPPM_7c.pt` (7-class R34-DAPPM, referenced, not copied) | `--ckpt` or env `REEFWATCH_CKPT` |
| DEM / ground truth | `data\healthmap\dem.npz`, `gt_bleached.npz` | `--dem`, `--gt`, `--no-gt`, `--no-map`, env `REEFWATCH_DEM` / `REEFWATCH_GT` |
| port | 5556 | `--port`, `--host` |
| warm-up shapes | 640x360 (the Unreal capture size) | `--warmup-res 640x360,1280x720` (every shape the client may send) |
| padding | the model's multiple (256 for DAPPM) | `--pad-multiple` |
| precision | auto: fp16 if >= 99.5 % argmax agreement with fp32 on the bundled frame | `--precision fp16/fp32` |
| mask colours | 4 HUD health colours | `--mask-classes native` (7 label colours) |
| 7 -> 4 collapse | DEAD + ROCK -> DEGRADED | `--seven-to-health readme` (ROCK -> OTHER) |
| map | range 3.5 m, ray stride 4 px, 3 rays per cell, minimap 512 px at <= 5 Hz | `--map-range`, `--map-reliable-only` (1.5 m), `--map-subsample`, `--map-min-obs`, `--minimap-px`, `--minimap-hz` |
| save the survey | off | `--map-log DIR` (state npz, class map, minimap, metrics; every 60 s, on disconnect, on exit) |
| JSON stats log | off | `--log-json FILE` |
| GPU sharing with Unreal | GPU-scheduling + CPU priority class **high**, EcoQoS off; cuDNN benchmark on; high-priority CUDA stream | `--priority above_normal/normal`, `--no-cudnn-benchmark` |
| map fold | on a worker thread (`--map-async`): segmentation never waits for the map; MAP_METRICS lags >= 1 frame; a frame that arrives while the map is busy replaces the one waiting | `--map-sync` (fold every frame inline after its reply, the original behaviour) |
| record the session | off | `--record DIR`: every CSG2 request byte for byte to `DIR/recording.csgrec` (board/tools/replay_stream.py plays it to the board) and every mask + minimap to `DIR/pc/frames/` in the board's `--log-frames` format; the map goes to `DIR/pc/map/` unless `--map-log`. Written by one thread behind a bounded queue (an entry is dropped and counted rather than slowing the server); files appear at the first frame. Used by `tools\play.bat` (`out\sessions\<date_time>\`). Module `reefwatch_runtime/session.py` |
| scripted start / stop | off | `--ready-file FILE`: written at READY (pid, host, port); delete it and the server stops cleanly (map saved). Used by `tools\run_demo.bat` |

### Model choice: milestone (default) or ResNet-18 (smooth demos)

The default is the 7-class milestone model (R34-DAPPM, padded to 768x512). It keeps up with
the simulator's 10 Hz capture alongside Unreal **only** with the frame cap Unreal now ships with
(30 fps, `AAUVGameMode::MaxFrameRate`) and the priority and map settings above, and only while
the laptop GPU is cool. Once it throttles, it averages 7.6 masks/s over a full 7-minute survey.
Numbers are in `docs/PORT_LOG.md` (perf section). The lighter 4-class ResNet-18 from the earlier
demo holds 10 Hz for the whole survey and is the smooth-demo option:

```bat
tools\start_server.bat --ckpt C:\Users\nicho\Projects\CoralUnreal\artifacts_v2\models\seg_fpn_resnet18_v2data_v1_s0.pt --pad-multiple 32
tools\run_demo.bat r18                :: the same, via the one-command demo
```

It is a 4-class model (no DEAD/ROCK split) and not the milestone result: use it for a smooth
demo, not for reporting numbers. GPU contention is a dev-PC issue only: on the real system the
Kria KV260 runs detection and the PC GPU only renders.

## Test

```bat
runtime\tools\run_tests.bat
```

Protocol round trips and offsets, a server end-to-end run with the real milestone model on a real
640x360 Unreal frame (`tests/data/auv_frame_640x360.png`; reply format, palette, v1, JPEG, map
blocks, client replacement, a malformed client) and a health-map update from a real capture pose.
The end-to-end test skips if the checkpoint is missing and uses the CPU if there is no GPU.
The survey-route test checks that `data/survey/tabuhan_p1_lawnmower.json` has the shape the C++
reads, sits 1.2 m above the DEM, and regenerates identically from `tools/make_survey_route.py`.

## Fake client / benchmark

With the server running:

```bat
python runtime\tools\fake_client.py                                    :: one CSG2 frame, prints the reply
python runtime\tools\fake_client.py --frames 300 --hz 10 --lawnmower   :: fly a survey, health map on
python runtime\tools\fake_client.py --seconds 20 --lawnmower --out-json bench.json
python runtime\tools\fake_client.py --v1 --save-mask mask.png
```

(same interpreter / `PYTHONPATH` as above). Bench numbers: `docs/PORT_LOG.md`.

## Adding another accelerator

Subclass `backend.Backend`, implement `predict(rgb_uint8) -> (H, W) uint8 class ids` (and
optionally `predict_with_stats`), and hand it to `server.Server`. See `docs/FPGA_INTERFACE.md`.
