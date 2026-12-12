#!/usr/bin/env python3
"""ReefWatch FPGA tests -- run ON THE KV260.

    sudo -E python3 fpga_tests/board_tests.py            # menu
    sudo -E python3 fpga_tests/board_tests.py --all      # system check, speed + power, accuracy

Tests (the milestone's FPGA requirements):
  1  system     DPU loaded and matching the xmodel, vart importable, power sensors found
  2  speed      requirement 2 (>= 10 fps) and the board half of requirement 3 (energy per inference):
                idle power, then the DPU alone and the board program's full per-frame path
                (int8 input LUT + pad, DPU, crop + argmax), board power sampled throughout,
                plus a bit-exact check of the DPU against the PC reference frame
  3  accuracy   requirement 1: the INT8 model on the DPU over the prepared test images
                (fpga_tests/work/board_in, made on the PC by pc_accuracy.py prep); the class ids
                go to fpga_tests/work/dpu/ and are scored on the PC (pc_accuracy.py score)
Results: fpga_tests/results/board_<time>/results.json (+ the accuracy ids under work/).
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BOARD = os.path.join(REPO, "board")
sys.path.insert(0, HERE)
sys.path.insert(0, BOARD)
import ui  # noqa: E402

DEFAULT_XMODEL = os.path.join(BOARD, "models", "coral_milestone_7c_512x768.xmodel")
REF_FRAME = os.path.join(BOARD, "tests", "data", "dpu_ref_auv_frame_512x768.npz")
DPU_FINGERPRINT = "0x101000056010407"          # what the xmodels were compiled for (B4096)
WORK = os.path.join(HERE, "work")
FPS_TARGET = 10.0


# ------------------------------------------------------------------ power
class PowerSampler(threading.Thread):
    """Samples every hwmon power sensor (KV260: INA260 on the SOM supply) every 0.2 s."""

    def __init__(self):
        super().__init__(daemon=True)
        self.files = sorted(glob.glob("/sys/class/hwmon/hwmon*/power*_input"))
        self.names = []
        for f in self.files:
            try:
                n = open(os.path.join(os.path.dirname(f), "name")).read().strip()
            except OSError:
                n = "hwmon"
            self.names.append(f"{n}/{os.path.basename(f).replace('_input', '')}")
        self.samples, self.marks = [], {}
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            row = [time.time()]
            for f in self.files:
                try:
                    row.append(int(open(f).read()) / 1e6)       # microwatts -> W
                except (OSError, ValueError):
                    row.append(float("nan"))
            self.samples.append(row)
            time.sleep(0.2)

    def stop(self):
        self._stop.set()

    def start_phase(self, name):
        self.marks[name] = [time.time(), None]

    def end_phase(self, name):
        self.marks[name][1] = time.time()

    def mean(self, name):
        """{sensor: mean W} over a phase, or {} without sensors."""
        if name not in self.marks or not self.files:
            return {}
        t0, t1 = self.marks[name]
        sel = [r for r in self.samples if t0 <= r[0] <= (t1 or time.time())]
        if not sel:
            return {}
        return {n: round(sum(r[i + 1] for r in sel) / len(sel), 3) for i, n in enumerate(self.names)}


def main_sensor(p):
    """The sensor used for energy: the largest reading (the whole-SOM supply on the KV260)."""
    return max(p, key=p.get) if p else None


# ------------------------------------------------------------------ helpers
def sh(cmd, timeout=600):
    """Run a shell command, return its output. On timeout the whole process group is killed:
    `shell=True` puts the real tool under /bin/sh (and xdputil is a bash wrapper around python), and
    killing only the shell would leave the tool running, holding the DPU."""
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=True)
    except Exception as e:                                   # noqa: BLE001
        return f"(failed: {e})"
    try:
        out, _ = p.communicate(timeout=timeout)
        return out.strip()
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, 9)
        except OSError:
            pass
        out, _ = p.communicate()
        return f"(timed out after {timeout} s, killed)\n{(out or '').strip()}"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_backend(a):
    from reefwatch_board.backends import VartBackend
    be = VartBackend(a.xmodel, log=lambda *x: None, pynq_overlay=a.pynq_overlay or None)
    be.with_stats = False
    return be


# ------------------------------------------------------------------ 1 system
def test_system(a, R):
    ui.step(1, 3, "System check")
    s = R["system"] = {}
    s["host"] = platform.node()
    s["kernel"] = platform.release()
    s["xmodel"] = os.path.relpath(a.xmodel, REPO)
    s["xmodel_md5"] = md5(a.xmodel)
    apps = sh("xmutil listapps")
    s["xmutil_listapps"] = apps
    q = sh("xdputil query") if shutil.which("xdputil") else "(xdputil not installed)"
    s["xdputil_query"] = q
    fp_ok = DPU_FINGERPRINT in q.lower().replace(" ", "") or DPU_FINGERPRINT[2:] in q.lower()
    loaded = [l.split()[0] for l in apps.splitlines() if l.strip().endswith(("0,", "0")) and "XRT" in l]
    try:
        import vart  # noqa: F401
        import xir   # noqa: F401
        vart_ok = True
    except ImportError as e:
        vart_ok, s["vart_error"] = False, str(e)
    ps = PowerSampler()
    s["power_sensors"] = ps.names
    rows = [("host / kernel", f"{s['host']} / {s['kernel']}"),
            ("xmodel", f"{s['xmodel']}  md5 {s['xmodel_md5'][:12]}"),
            ("loaded accel app", ", ".join(loaded) or ui.yellow("none listed as active")),
            ("DPU fingerprint", ui.green(f"{DPU_FINGERPRINT} found") if fp_ok else
             ui.yellow("not confirmed (xdputil missing or different DPU)")),
            ("vart / xir", ui.green("importable") if vart_ok else ui.red("NOT importable: " + s.get("vart_error", ""))),
            ("power sensors", ", ".join(ps.names) if ps.names else
             ui.yellow("none found: read a plug-in meter on the 12 V input during the speed test"))]
    if vart_ok:
        try:
            be = make_backend(a)
            d = be.describe()
            s["backend"] = d
            rows.append(("DPU input / output", f"{d['input']} fp {d['input_fix_point']}  ->  {d['output']} fp {d['output_fix_point']}"))
            ok = True
        except Exception as e:                               # noqa: BLE001
            s["backend_error"] = str(e)
            rows.append(("DPU runner", ui.red(f"failed: {e}")))
            ok = False
    else:
        ok = False
    ui.kv(rows)
    s["ok"] = ok
    (ui.ok if ok else ui.fail)("system ready" if ok else "fix the items above first (DPU app loaded? run with sudo -E?)")
    return ok


# ------------------------------------------------------------------ 2 speed + power
def test_speed(a, R):
    import numpy as np
    ui.step(2, 3, "Speed + power  (requirement 2: >= 10 fps; requirement 3: energy per inference)")
    be = make_backend(a)
    ps = PowerSampler()
    ps.start()
    S = R["speed"] = {"seconds_per_phase": a.seconds}

    # idle
    ps.start_phase("idle")
    ui.countdown(a.idle, "idle power   ")
    ps.end_phase("idle")
    S["idle_W"] = ps.mean("idle")

    # bit-exact check on the bundled Unreal frame (512x768 build only)
    if os.path.isfile(REF_FRAME) and tuple(be.in_dims) == (1, 512, 768, 3):
        ref = np.load(REF_FRAME)
        be.inp.buf[...] = ref["int8_input"]
        be.runner.wait(be.runner.execute_async([be.inp.buf], [be.out]))
        d = np.abs(be.out.astype(np.int16) - ref["logits"].astype(np.int16))
        h, w = ref["ids"].shape
        agree = float((be.out[0, :h, :w].argmax(-1) == ref["ids"]).mean())
        S["bit_exact"] = {"max_abs_diff": int(d.max()), "mean_abs_diff": float(d.mean()), "argmax_agreement": agree}
        (ui.ok if d.max() == 0 else ui.warn)(
            f"DPU vs PC reference frame: max |d| {int(d.max())}, argmax agreement {agree * 100:.4f} %")
        x0 = ref["int8_input"]
    else:
        x0 = np.random.default_rng(0).integers(-60, 60, be.in_dims, dtype=np.int8)

    # DPU alone: back-to-back execute_async on one input buffer
    be.inp.buf[...] = x0
    ts = []
    ps.start_phase("dpu")
    p = ui.Progress(a.seconds, "DPU only     ")
    t_end = time.time() + a.seconds
    while time.time() < t_end:
        t0 = time.perf_counter()
        be.runner.wait(be.runner.execute_async([be.inp.buf], [be.out]))
        ts.append((time.perf_counter() - t0) * 1e3)
        p.update(int(a.seconds - (t_end - time.time())), f"{1000 / np.median(ts):5.1f} fps")
    p.done(f"{1000 / np.median(ts):5.1f} fps")
    ps.end_phase("dpu")
    S["dpu_only"] = {"runs": len(ts), "median_ms": round(float(np.median(ts)), 2),
                     "p95_ms": round(float(np.percentile(ts, 95)), 2), "fps": round(1000 / float(np.median(ts)), 2),
                     "power_W": ps.mean("dpu")}

    # full per-frame path on a 640x360 camera-sized frame, exactly as the board program runs it
    # (with the per-frame logit statistics it sends back)
    be.with_stats = True
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    tm = []
    ps.start_phase("pipeline")
    p = ui.Progress(a.seconds, "full frame   ")
    t_end = time.time() + a.seconds
    while time.time() < t_end:
        t0 = time.perf_counter()
        be.predict_with_stats(frame)
        tm.append(dict(be.timings, total=(time.perf_counter() - t0) * 1e3))
        p.update(int(a.seconds - (t_end - time.time())), f"{1000 / np.median([t['total'] for t in tm]):5.1f} fps")
    p.done()
    ps.end_phase("pipeline")
    med = {k: round(float(np.median([t[k] for t in tm])), 2) for k in ("pre", "dpu", "post", "total")}
    S["full_frame"] = {"runs": len(tm), "median_ms": med, "fps": round(1000 / med["total"], 2),
                       "power_W": ps.mean("pipeline")}

    # the same per-frame path, pipelined the way the board program runs it (reefwatch_board
    # pipeline.StagedRunner): prep, DPU and post on three threads, three frames in flight.
    # fps = frames delivered / time; latency = start of a frame's prep -> its ids delivered.
    if getattr(be, "staged", False):
        import types
        from reefwatch_board.pipeline import StagedRunner
        item = types.SimpleNamespace(rgb=frame)
        lat, stop = [], threading.Event()
        def deliver(_it, _ids, _stats, _tm, t0):
            lat.append((time.perf_counter(), (time.perf_counter() - t0) * 1e3))
        def failed(_it, exc):
            raise exc
        ps.start_phase("pipelined")
        r = StagedRunner(be, lambda _t: item, deliver, failed, stop, name="bench").start()
        p = ui.Progress(a.seconds, "pipelined    ")
        t_start = time.time()
        t_end = t_start + a.seconds
        while time.time() < t_end:
            time.sleep(0.25)
            n = len(lat)
            p.update(int(time.time() - t_start), f"{n / max(time.time() - t_start, 1e-6):5.1f} fps")
        stop.set()
        r.join()
        p.done()
        ps.end_phase("pipelined")
        lat = lat[3:]                                    # drop the fill-up
        span = (lat[-1][0] - lat[0][0]) if len(lat) > 1 else 0.0
        fps = (len(lat) - 1) / span if span > 0 else 0.0
        ms = [v for _, v in lat]
        S["pipelined"] = {"runs": len(lat), "fps": round(fps, 2),
                          "latency_ms": {"median": round(float(np.median(ms)), 2),
                                         "p95": round(float(np.percentile(ms, 95)), 2)},
                          "threads": 3, "slots": int(be.n_slots), "power_W": ps.mean("pipelined")}

    # xdputil (vendor tool) if installed. It needs the DPU to itself: while this process still holds
    # a runner, xdputil waits forever (0 % CPU, on a futex). So the runner is released first.
    # Each run is 60 s of frames plus start-up.
    if shutil.which("xdputil"):
        import gc
        be.runner = None
        del be
        gc.collect()
        for th in (1, 2):
            ps.start_phase(f"xdputil_t{th}")
            ui.info(f"xdputil benchmark, {th} thread(s) (about 60 s) ...")
            out = sh(f"xdputil benchmark {a.xmodel} -i -1 {th}", timeout=150)
            ps.end_phase(f"xdputil_t{th}")
            import re
            m = re.findall(r"FPS\s*[=:]\s*([0-9.]+)", out, re.I)
            S[f"xdputil_t{th}"] = {"fps": float(m[-1]) if m else None, "power_W": ps.mean(f"xdputil_t{th}"),
                                   "output_tail": out[-400:]}
    ps.stop()

    # energy
    sensor = main_sensor(S["idle_W"]) or main_sensor(S["dpu_only"]["power_W"])
    def energy(block):
        pw, fps = block.get("power_W", {}), block.get("fps")
        if not sensor or sensor not in pw or not fps:
            return None
        return {"W": pw[sensor], "J_per_inference": round(pw[sensor] / fps, 4),
                "J_above_idle": round((pw[sensor] - S["idle_W"].get(sensor, 0)) / fps, 4)}
    S["energy_sensor"] = sensor
    S["energy"] = {k: energy(S[k]) for k in ("dpu_only", "full_frame", "pipelined", "xdputil_t1", "xdputil_t2")
                   if k in S}

    lines = [("dpu_only", "DPU only (1 thread)", f"{S['dpu_only']['median_ms']:.1f}"),
             ("full_frame", "full frame, one at a time",
              f"{med['total']:.1f}  ({med['pre']:.0f}+{med['dpu']:.0f}+{med['post']:.0f})")]
    if "pipelined" in S:
        pl = S["pipelined"]
        lines.append(("pipelined", "full frame, pipelined (3 thr.)",
                      f"{1000 / pl['fps']:.1f}  (latency {pl['latency_ms']['median']:.0f})"))
    for th in (1, 2):
        b = S.get(f"xdputil_t{th}")
        if b and b["fps"]:
            lines.append((f"xdputil_t{th}", f"xdputil, {th} thread(s)", f"{1000 / b['fps']:.1f}"))
    rows = []
    for key, label, ms in lines:
        e = S["energy"].get(key)
        rows.append([label, ms, f"{S[key]['fps']:.1f}", f"{e['W']:.2f}" if e else "—",
                     f"{e['J_per_inference']:.3f}" if e else "—"])
    print()
    ui.table(["path", "ms / frame", "fps", "board W", "J / inference"], rows, "lrrrr")
    if S["idle_W"]:
        ui.info(f"idle {sensor}: {S['idle_W'].get(sensor)} W  (energy sensor: {sensor})")
    best = max([S["full_frame"]["fps"]] + [S[k]["fps"] for k in ("xdputil_t2",) if S.get(k, {}).get("fps")])
    # requirement 2 is judged on the board program's own path: pipelined (its default) when available
    key = "pipelined" if "pipelined" in S else "full_frame"
    S["req2_path"] = key
    S["req2_pass"] = S[key]["fps"] >= FPS_TARGET
    extra = (f"; latency per frame {S['pipelined']['latency_ms']['median']:.0f} ms median"
             if key == "pipelined" else "")
    print(f"\n  Requirement 2 (>= {FPS_TARGET:.0f} fps, full frame on the board, {key.replace('_', ' ')}): "
          f"{ui.badge(S['req2_pass'])}  {S[key]['fps']:.1f} fps{extra}"
          f"\n  (one at a time {S['full_frame']['fps']:.1f} fps, DPU alone {S['dpu_only']['fps']:.1f} fps, "
          f"best multi-thread xdputil {best:.1f})")
    return True


# ------------------------------------------------------------------ 3 accuracy
def test_accuracy(a, R):
    import numpy as np
    ui.step(3, 3, "Accuracy run  (requirement 1: INT8 on the DPU, scored on the PC)")
    jobs = []
    for d, mf, setname in (("bl768", "manifest.json", "bl"), ("cs", "manifest_768.json", "cs")):
        man = os.path.join(a.inputs, d, mf)
        if os.path.isfile(man):
            jobs.append((d, man, setname))
        else:
            ui.warn(f"no {os.path.relpath(man, HERE)}: copy work/board_in from the PC (pc_accuracy.py prep)")
    if not jobs:
        R["accuracy"] = {"ok": False}
        return False
    be = make_backend(a)
    _, in_h, in_w, _ = be.in_dims
    A = R["accuracy"] = {}
    for d, man, setname in jobs:
        items = json.load(open(man))["items"][: a.limit or None]
        out_dir = os.path.join(WORK, "dpu", "768", setname)
        os.makedirs(out_dir, exist_ok=True)
        tms = []
        p = ui.Progress(len(items), f"{d:<6}")
        for k, it in enumerate(items):
            rgb = np.load(os.path.join(a.inputs, d, it["file"]))["rgb"]
            wins = it.get("windows")
            res = {}
            for j, (x0, x1) in enumerate(wins or [[0, rgb.shape[1]]]):
                part = np.ascontiguousarray(rgb[:, x0:x1])
                if part.shape[0] > in_h or part.shape[1] > in_w:
                    raise SystemExit(f"{it['name']}: {part.shape[:2]} does not fit {in_h}x{in_w}")
                ids, _ = be.predict_with_stats(part)
                res["ids" if not wins else f"ids_w{j}"] = ids
                tms.append(be.timings["pre"] + be.timings["dpu"] + be.timings["post"])
            np.savez_compressed(os.path.join(out_dir, it["name"] + ".npz"), **res)
            p.update(k + 1, f"{np.mean(tms):5.1f} ms/run")
        p.done()
        A[setname] = {"items": len(items), "runs": len(tms), "mean_ms": round(float(np.mean(tms)), 2)}
        ui.ok(f"{d}: {len(items)} images -> {os.path.relpath(out_dir, HERE)}")
    ui.info("next, on the PC: copy work/dpu back and run  python fpga_tests/pc_accuracy.py score")
    A["ok"] = True
    return True


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--all", action="store_true", help="run all tests without the menu")
    ap.add_argument("--test", choices=["system", "speed", "accuracy"], help="run one test")
    ap.add_argument("--xmodel", default=DEFAULT_XMODEL)
    ap.add_argument("--pynq-overlay", default="", help="DPU-PYNQ route: the overlay .bit/.xclbin to load first")
    ap.add_argument("--seconds", type=int, default=30, help="length of each timed phase")
    ap.add_argument("--idle", type=int, default=20, help="idle-power window, seconds")
    ap.add_argument("--inputs", default=os.path.join(WORK, "board_in"))
    ap.add_argument("--limit", type=int, default=0, help="accuracy: first N images per set (quick check)")
    a = ap.parse_args(argv)

    ui.banner("ReefWatch FPGA tests  ·  KV260", f"xmodel {os.path.relpath(a.xmodel, REPO)}")
    choice = ("all" if a.all else a.test)
    if not choice:
        print("\n  1  system check\n  2  speed + power   (req. 2 and the board half of req. 3)\n"
              "  3  accuracy run    (req. 1, scored on the PC)\n  a  all of the above\n  q  quit")
        choice = {"1": "system", "2": "speed", "3": "accuracy", "a": "all"}.get(input("\n  choose: ").strip().lower())
        if not choice:
            return 0
    stamp = time.strftime("%Y%m%d_%H%M%S")
    R = {"started": stamp, "xmodel": os.path.relpath(a.xmodel, REPO)}
    tests = ["system", "speed", "accuracy"] if choice == "all" else [choice]
    ok = True
    for t in tests:
        try:
            ok = {"system": test_system, "speed": test_speed, "accuracy": test_accuracy}[t](a, R) and ok
        except KeyboardInterrupt:
            ui.warn("interrupted")
            break
        if t == "system" and not ok and len(tests) > 1:
            ui.fail("stopping: the system check failed")
            break
    out = os.path.join(HERE, "results", f"board_{stamp}")
    os.makedirs(out, exist_ok=True)
    json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1)
    ui.banner("Done", f"results: {os.path.relpath(out, REPO)}/results.json")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
