# ReefWatch

An underwater vehicle that maps coral bleaching. A Kria KV260 FPGA segments the camera image on
its DPU, builds a reef health map and flies the survey. The vehicle and the reef are simulated in
Unreal Engine 5.8 over Gaussian-splat scans of a real reef.

```
 Laptop: Unreal simulator  ── camera frames ──▶  KV260: segmentation (DPU) + health map
                           ◀── masks + map ────
                           ◀── PWM pulses ─────  KV260: survey controller (MAVLink, 50 Hz)
                           ── vehicle state ──▶          + real ESC / servo PWM
```

## Run the demo

Board powered on, Ethernet cable in, laptop charger in, motor secured. Then, from the repo folder:

```powershell
.\demo\run_demo.cmd
```

It asks for the board's sudo password, loads the FPGA, starts the board programs and opens
Unreal. In the game: **Tab** shows the full health map. Close Unreal to finish: the script stops
the motor, copies the results to `out\` and powers the board off. Wait for **SAFE TO UNPLUG**.

`.\demo\run_demo.cmd --stop` cleans up after a crash.

Needs: Unreal Engine 5.8, the LCC4Unreal plugin and the reef splat scans (not in this repo; set
their paths in `tools\paths.env`, then run `tools\link_external.bat` once), Git for Windows, and a
board set up with [`board/SETUP_UBUNTU.md`](board/SETUP_UBUNTU.md).

## What's where

| folder | what |
|---|---|
| `segmentation/` | the model: training, weights, the 100-photo bleaching benchmark |
| `board/` | the KV260 programs (segmentation + health map, survey controller + PWM) and the compiled model |
| `unreal/` | the simulator (C++: vehicle, thruster physics, camera, HUD) |
| `runtime/` | shared Python: wire protocol, health map |
| `fpga_tests/` | FPGA requirement tests (accuracy, fps, energy) |
| `demo/`, `tools/` | launch scripts |
| `docs/` | [architecture](docs/ARCHITECTURE.md), [simulator](docs/SIMULATOR.md) |

## Results

ResNet-34 + DAPPM, 7 classes, INT8 on the KV260. On 100 held-out photos from 5 reef regions
(3 seeds): bleached-vs-not mIoU **0.708**, 4-class health 0.564, 6-class 0.549, 7-class 0.474.
Details in [`segmentation/README.md`](segmentation/README.md).
