# FPGA requirement tests

Tests for the milestone's FPGA requirements, on the deployed build
`board/models/coral_milestone_7c_512x768.xmodel` (ResNet-34 + DAPPM, 7 classes, per-tensor po2 INT8, KV260 DPU B4096).

| # | requirement | where it runs | command |
|---|---|---|---|
| 1 | INT8 within 3 mIoU points of the float model | PC + board | `pc_accuracy.py prep / float`, board `--test accuracy`, then `pc_accuracy.py score` |
| 2 | at least 10 fps on the hardware | board | `board_tests.py --test speed` |
| 3 | 1.5x lower energy per inference than a Jetson Orin Nano | board (KV260 side) | `board_tests.py --test speed` (board power x latency) |
| 4 | 3 PWM channels (propeller, pan, tilt) | WaveForms bench | `../../pwm_bench/results/` (not re-run here) |

**No PWM is sent.** These tests only use the DPU. They never write the AXI timers, never load or
reload the FPGA app, and never import `reefwatch_control`. It is safe to run them with the ESC and
servos connected.

## Board (KV260)

```bash
sudo xmutil unloadapp; sudo xmutil loadapp reefwatch_dpu   # once after boot (boot default is k26-starter-kits)
cd ~/ReefWatch
sudo env LD_LIBRARY_PATH=/usr/lib PYTHONPATH=/usr/lib/python3.10/site-packages \
         python3 fpga_tests/board_tests.py   # menu: 1 system, 2 speed + power, 3 accuracy, a all (or --all)
```

Both variables are needed on this board image:
- `LD_LIBRARY_PATH=/usr/lib`: the VART libraries need glog 0.5.0, which is in `/usr/lib`. Without it, the loader picks Ubuntu's
  0.4.0 from `/lib/aarch64-linux-gnu`, and creating the runner aborts with `undefined symbol: _ZN6google15ErrnoLogMessage...`.
- `PYTHONPATH`: `vart`, `xir` and `xdputil` live in `/usr/lib/python3.10/site-packages`, which is not on Python's default path.

`xmutil loadapp` programs the FPGA, but VART finds the DPU through the `.xclbin` named in `/etc/vart.conf`.
Since 2026-12-07 that file says `firmware: /home/ubuntu/reefwatch_pl_upload/vitis_final/dpu.xclbin`, the `reefwatch_dpu`
build. The DPU-PYNQ original (`/usr/lib/dpu.xclbin`) is saved as `/etc/vart.conf.bak_dpupynq`. On a board whose
`vart.conf` still names another xclbin, add `XLNX_VART_FIRMWARE=<path to the reefwatch_dpu dpu.xclbin>` to the `env`.
Note: the DPU-PYNQ route (`--pynq-dpu-overlay`) rewrites `vart.conf` when it runs.

One `xrt_device_handle_imp.cpp ... cannot set read range ... Invalid argument [22]` line is printed when the runner starts.
It is harmless: the runner is created and the bit-exact check still passes.

The board's clock runs about 18 days behind, so the `results/board_<time>` folder names carry the board's date, not the real one.

The speed test times about 30 s of each path:
- **DPU only**: back-to-back `execute_async` calls.
- **Full frame**: the board program's own per-frame path on a 640x360 frame, made of the int8 input LUT, padding, the DPU call, and crop, argmax and statistics.
- **`xdputil benchmark`** with 1 and 2 threads.

Board power is read from the hwmon sensors (INA260) throughout the run. An idle window comes first. It also runs a
bit-exact check of the DPU output against the PC reference frame. Results go to `results/board_<time>/results.json`.

## PC (accuracy)

```bash
python fpga_tests/pc_accuracy.py prep      # work/board_in: 100 benchmark photos + 473 CoralScapes test frames (~690 MB)
python fpga_tests/pc_accuracy.py float     # float model on the identical inputs
scp -r fpga_tests/work/board_in kria:ReefWatch/fpga_tests/work/
#   board: sudo -E python3 fpga_tests/board_tests.py --test accuracy
scp -r kria:ReefWatch/fpga_tests/work/dpu fpga_tests/work/
python fpga_tests/pc_accuracy.py score     # results/accuracy/ACCURACY.md + .json
```

Needs the benchmark photos (`segmentation/benchmark/fetch_photos.py`) and the CoralScapes decoded cache
(`segmentation/data/coralscapes/build_cache.py`; point `CORAL_V2_CACHE` at it).

The scorer reports every scheme:
- **Benchmark:** 4-class health (headline), 7-class, 6-class lenient, bleached-vs-rest.
- **CoralScapes:** rock to DEGRADED (headline, the board's table), rock to OTHER, lenient, bleached-vs-rest.

Each row gives float vs INT8 with a paired bootstrap 95 % CI on the difference. A third arm,
`float, int8 in`, feeds the float model the board's int8 input. It separates the input rounding from the
weight and activation quantization. The full protocol is in the docstring of `pc_accuracy.py`.
