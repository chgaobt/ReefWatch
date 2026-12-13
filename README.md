# ReefWatch

Coral reef health monitoring from an underwater vehicle. A segmentation network finds coral
bleaching in the camera image. It runs on a **Kria KV260 FPGA** (the DPU). The board builds a
2.5D reef health map and flies the vehicle's lawnmower survey. The vehicle and the reef are
simulated in **Unreal Engine 5.8**, using Gaussian-splat scans of a real reef.

```
 PC: Unreal simulator (unreal/)                         Kria KV260 (board/)
 ┌──────────────────────────────┐   CSG2, TCP 5556     ┌───────────────────────────────────┐
 │ AUV + camera over a 3D reef  │── frames + pose ────▶│ reefwatch_board (vision)          │
 │ HUD: masks, health map       │◀─ masks + map ───────│   DPU INT8 segmentation, 2.5D map │
 │ thruster + servo physics     │   MAVLink 2, UDP     │ reefwatch_control (movement)      │
 │                              │◀─ PWM pulses ────────│   survey FSM, LOS guidance, 50 Hz │
 │                              │── vehicle state ────▶│   PWM out: ESC + pan/tilt servos  │
 └──────────────────────────────┘      14550           └───────────────────────────────────┘
```

## Repository layout

| folder | what |
|---|---|
| [`segmentation/`](segmentation/) | the model: training code, weights, the 100-photo bleaching benchmark, results |
| [`board/`](board/) | the KV260 programs: `reefwatch_board` (DPU inference + health map) and `reefwatch_control` (MAVLink survey controller + FPGA PWM), the compiled `.xmodel`s, setup guide |
| [`fpga_tests/`](fpga_tests/) | the FPGA requirement tests (INT8 accuracy, fps, energy); they never send PWM |
| [`runtime/`](runtime/) | shared Python: the CSG2 wire protocol, the health map, and the PC detection server |
| [`unreal/`](unreal/) | the Unreal project `ReefWatchSim` (C++: vehicle, physics, camera, HUD, MAVLink link) |
| [`tools/`](tools/) | Windows launchers (`run_demo.bat`, `run_mavnav.bat`, `play.bat`, ...) and the water-look fitting scripts |
| [`data/`](data/) | small inputs the programs read: terrain (DEM), survey plot, water-look presets |
| [`docs/`](docs/) | [simulator guide](docs/SIMULATOR.md), [architecture](docs/ARCHITECTURE.md), [water look](docs/WATER_LOOK.md) |

## Results

Milestone model: ResNet-34 + DAPPM head, 7 classes, compiled to per-tensor power-of-two INT8 for
the KV260's B4096 DPU. It was scored on 100 held-out photos from five reef regions (Kenya, Red Sea,
Chagos, Norfolk Island, La Paz). Values are the mean ± sd over 3 training seeds:

| scheme | mIoU |
|---|---|
| bleached vs not bleached | **0.708 ± 0.004** (0.497 for the same network trained on CoralScapes alone) |
| 7 classes | 0.474 ± 0.005 |
| 6 classes (dead coral and rock merged) | 0.549 ± 0.008 |
| 4-class health (live / bleached / degraded / other) | 0.564 ± 0.007 |

Details: [`segmentation/README.md`](segmentation/README.md). FPGA tests: [`fpga_tests/README.md`](fpga_tests/README.md).

## Running the demo

### What this repo does not include

- **Unreal Engine 5.8** and Visual Studio 2022 (to build the C++ module: `tools\build_unreal.bat`).
- **The LCC4Unreal plugin** (XGRIDS, commercial), which renders the Gaussian splats.
- **The reef scans**: about 30 GB of splat tiles from the Tabuhan reef plot.
- A Python 3.12 environment with torch, for the PC detection server.

Machine-specific paths are kept in [`tools/paths.env`](tools/paths.env). Edit it for your PC, then
run `tools\link_external.bat` once to link the plugin and the splat folders into the project.

### With the KV260 (the board segments the images and flies the vehicle)

On the board, after [`board/SETUP_UBUNTU.md`](board/SETUP_UBUNTU.md), run the two programs:

```sh
sudo xmutil loadapp reefwatch_dpu                     # once per boot: DPU + PWM timers
cd ~/ReefWatch/board
./run_board.sh --backend vart --map-hz 1 --reply      # vision: DPU masks + health map, sent back to the sim
sudo python3 -m reefwatch_control --pwm fpga --host :: # movement: MAVLink in, PWM out (omit --pwm fpga to only log pulses)
```

On the PC, start the simulator pointed at the board:

```bat
tools\run_mavnav.bat <board-ip>:14550 physics -segserver=<board-ip>
```

`physics` drives the simulated thruster and servos with the board's PWM pulses. `cheat` moves the
vehicle straight to the board's aim point instead. For a direct cable with no IPv4 set up, see the
IPv6 link-local form in [`board/docs/CONTROL.md`](board/docs/CONTROL.md).

### PC only (no board)

```bat
tools\run_demo.bat              :: detection server on the PC GPU + simulator; press P to start the survey
tools\run_demo.bat autosurvey   :: fly the whole survey unattended and save the health map to out\
```

## Tests

```bat
board\tools\run_tests.bat       :: board programs (numpy only; the control tests use a log-only PWM)
runtime\tools\run_tests.bat     :: protocol, health map, server
python -m unittest discover -s tools\tests
```

On the board, run `cd board && python3 -m unittest discover -s tests -v`.
