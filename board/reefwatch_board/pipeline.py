"""The board's worker threads: inference pipeline, health-map folds, and saving.

    receiver --(newest-frame slot)--> Pipeline --(newest-item slot, <= map_hz)--> MapWorker
                                   (vart: 3 threads, prep / DPU / post overlapped; StagedRunner)
                                         |                                           |
                                    class fractions,                     MAP_METRICS dict, minimap PNG
                                    infer timings                        (read by the status thread)
                                                         Saver: map artifacts every N s, on
                                                         disconnect and on exit
Every hand-off is newest-wins, so no stage ever waits on a slower one.
"""
from __future__ import annotations

import queue
import threading
import time
import traceback

import numpy as np

from .slot import NewestSlot


class Window:
    """Per-second accumulator: counts and sums, reset when the status thread reads it."""

    def __init__(self, *keys):
        self.lock = threading.Lock()
        self.keys = keys
        self._reset()

    def _reset(self):
        self.n = 0
        self.sums = {k: 0.0 for k in self.keys}

    def add(self, **vals):
        with self.lock:
            self.n += 1
            for k, v in vals.items():
                self.sums[k] += v

    def take(self):
        with self.lock:
            n, sums = self.n, self.sums
            self._reset()
        return n, {k: (v / n if n else 0.0) for k, v in sums.items()}


class _Worker:
    name = "worker"

    def __init__(self, log=print):
        self.log = log
        self.stop_event = threading.Event()
        self.thread = None
        self._errors = set()

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name=self.name)
        self.thread.start()
        return self

    def stop(self, timeout=5.0):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout)

    def _error_once(self, what, exc):
        key = (what, type(exc).__name__, str(exc)[:200])
        if key not in self._errors:
            self._errors.add(key)
            self.log(f"[{self.name}] {what} FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()

    def _run(self):                                         # pragma: no cover - interface
        raise NotImplementedError


class MapItem:
    __slots__ = ("ids", "pose", "fov_h_deg", "frame_id", "reset_gen")

    def __init__(self, ids, pose, fov_h_deg, frame_id, reset_gen):
        self.ids, self.pose, self.fov_h_deg = ids, pose, fov_h_deg
        self.frame_id, self.reset_gen = frame_id, reset_gen


class StagedRunner:
    """Pipelined inference: prep (CPU) -> DPU -> post (CPU), one thread per stage, so while the
    DPU runs frame N the CPU prepares frame N+1 and post-processes frame N-1.

    Each frame in flight owns one of the backend's `n_slots` buffer slots (input + output). The
    prep thread takes a free slot BEFORE it takes a frame, so frames are only pulled from the
    source when a slot is free: with a newest-wins source, the frame that runs is still the
    newest one. Stages hand over through FIFO queues, so frames (and errors) reach `deliver` /
    `failed` in the order they were taken, always on the post thread, one at a time.

    Throughput is set by the slowest stage (on the KV260: the DPU, ~60 ms -> ~16-17 fps) instead
    of the sum of the three; the time from a frame's arrival to its ids is not shorter.

        take(timeout)  -> next item (with .rgb) or None
        deliver(item, ids, stats, timings{pre,dpu,post}, t_start)
        failed(item, exc)
    """

    def __init__(self, backend, take, deliver, failed, stop_event, name="pipeline"):
        self.be, self.take, self.deliver, self.failed = backend, take, deliver, failed
        self.stop_event, self.name = stop_event, name
        self.free = queue.Queue()
        for k in range(int(backend.n_slots)):
            self.free.put(k)
        self.to_dpu, self.to_post = queue.Queue(), queue.Queue()
        self.threads = []

    def start(self):
        for stage, fn in (("prep", self._prep), ("dpu", self._dpu), ("post", self._post)):
            t = threading.Thread(target=fn, daemon=True, name=f"{self.name}-{stage}")
            t.start()
            self.threads.append(t)
        return self

    def join(self, timeout=5.0):
        end = time.monotonic() + timeout
        for t in self.threads:
            t.join(max(0.0, end - time.monotonic()))

    def _get(self, q):
        while not self.stop_event.is_set():
            try:
                return q.get(timeout=0.25)
            except queue.Empty:
                continue
        return None

    def _prep(self):
        while not self.stop_event.is_set():
            k = self._get(self.free)
            if k is None:
                return
            item = self.take(0.25)
            if item is None:
                self.free.put(k)
                continue
            t0 = time.perf_counter()
            try:
                job, err = self.be.prepare(item.rgb, k), None
            except Exception as exc:                          # noqa: BLE001 - delivered in order
                job, err = dict(slot=k), exc
            self.to_dpu.put((item, job, t0, err))

    def _dpu(self):
        while True:
            m = self._get(self.to_dpu)
            if m is None:
                return
            item, job, t0, err = m
            if err is None:
                try:
                    self.be.run(job)
                except Exception as exc:                      # noqa: BLE001
                    err = exc
            self.to_post.put((item, job, t0, err))

    def _post(self):
        while True:
            m = self._get(self.to_post)
            if m is None:
                return
            item, job, t0, err = m
            ids = stats = None
            if err is None:
                try:
                    ids, stats = self.be.finish(job)
                except Exception as exc:                      # noqa: BLE001
                    err = exc
            self.free.put(job["slot"])                        # ids/stats are new arrays
            if err is not None:
                self.failed(item, err)
            else:
                self.deliver(item, ids, stats,
                             dict(pre=job["pre"], dpu=job["dpu"], post=job["post"]), t0)


class Pipeline(_Worker):
    """slot -> backend -> health ids -> class fractions (+ a MapItem for posed frames).

    staged (default when the backend supports it, i.e. vart): a StagedRunner overlaps the CPU
    prep, the DPU and the CPU post-processing of consecutive frames. Otherwise (or with
    `staged=False`, the app's --no-pipeline) one thread runs the three in a row per frame."""

    name = "pipeline"

    def __init__(self, backend, slot, to_health, map_worker=None, frame_log=None, log=print,
                 staged=None):
        super().__init__(log)
        self.backend, self.slot, self.map_worker = backend, slot, map_worker
        self.frame_log = frame_log
        self.to_health = np.asarray(to_health, np.uint8)
        self.identity = bool(np.array_equal(self.to_health, np.arange(len(self.to_health))))
        self.window = Window("infer_ms", "pre_ms", "dpu_ms", "post_ms", "pipe_ms", "latency_ms")
        self.frames_done = 0
        self.errors = 0
        self.last = dict(frame_id=0, class_frac=[0.0] * 4, stats=None, res="-")
        can = bool(getattr(backend, "staged", False))
        self.staged = can if staged is None else (bool(staged) and can)
        self.runner = None

    def start(self):
        if not self.staged:
            return super().start()
        self.runner = StagedRunner(self.backend, lambda t: self.slot.get(timeout=t),
                                   self._deliver, self._failed, self.stop_event, self.name).start()
        return self

    def stop(self, timeout=5.0):
        self.stop_event.set()
        if self.runner is not None:
            self.runner.join(timeout)
        elif self.thread is not None:
            self.thread.join(timeout)

    def _run(self):                                           # serial: one frame at a time
        while not self.stop_event.is_set():
            f = self.slot.get(timeout=0.25)
            if f is None:
                continue
            t0 = time.perf_counter()
            try:
                ids, stats = self.backend.predict_with_stats(f.rgb)
            except Exception as exc:                          # keep serving; report once
                self._failed(f, exc)
                continue
            self._deliver(f, ids, stats, dict(self.backend.timings), t0)

    def _failed(self, f, exc):
        self.errors += 1
        self._error_once("inference", exc)
        if f.reply is not None:                               # --reply: the client stays in step
            f.reply[0].failed(f.reply[1], f"inference failed on the board: "
                                          f"{type(exc).__name__}: {exc}")

    def _deliver(self, f, ids, stats, tm, t0):
        """Everything after the class ids exist. Called from one thread only (serial loop or
        the staged post thread). infer_ms = pre + DPU + post of this frame (compute, not the
        waits between stages); pipe_ms = start of its prep -> delivered; latency_ms = received ->
        delivered."""
        nc = len(self.to_health)
        infer_ms = tm.get("pre", 0.0) + tm.get("dpu", 0.0) + tm.get("post", 0.0)
        counts = np.bincount(ids.reshape(-1), minlength=nc)[:nc]
        native_frac = (counts / float(ids.size)).astype(np.float32)   # nc values: free
        if not self.identity:
            counts = np.bincount(self.to_health, weights=counts, minlength=4)
        frac = (counts[:4] / float(ids.size)).astype(np.float32)
        if f.reply is not None:              # --reply: hand the ids to the connection's writer
            f.reply[0].done(f.reply[1], ids, frac, stats, infer_ms, native_frac=native_frac)
        if self.map_worker is not None and f.pose is not None:
            health = ids if self.identity else np.take(self.to_health, ids)
            self.map_worker.post(MapItem(health, f.pose, f.fov_h_deg, f.frame_id, f.reset_gen))
        t2 = time.perf_counter()
        self.frames_done += 1
        self.last = dict(frame_id=int(f.frame_id), class_frac=[round(float(v), 4) for v in frac],
                         stats=None if stats is None else [round(float(v), 4) for v in stats],
                         res=f"{f.width}x{f.height}")
        self.window.add(infer_ms=infer_ms, pre_ms=tm.get("pre", 0.0),
                        dpu_ms=tm.get("dpu", 0.0), post_ms=tm.get("post", 0.0),
                        pipe_ms=(t2 - t0) * 1e3, latency_ms=(t2 - f.t_rx) * 1e3)
        if self.frame_log is not None:
            self.frame_log.frame(ids, dict(
                frame_id=int(f.frame_id), world_time_s=f.world_time_s, t_done=time.time(),
                rx_to_done_ms=round((t2 - f.t_rx) * 1e3, 2), infer_ms=round(infer_ms, 2),
                pre_ms=round(tm.get("pre", 0.0), 2), dpu_ms=round(tm.get("dpu", 0.0), 2),
                post_ms=round(tm.get("post", 0.0), 2), pose=f.pose, fov_h_deg=f.fov_h_deg,
                reset_gen=f.reset_gen, class_frac=self.last["class_frac"]))


class MapWorker(_Worker):
    """Folds the newest posed frame into the health map, at most `max_hz` times a second.

    RESET_MAP arrives as `reset_gen` on the items: the first item of a newer generation resets
    the map before it is folded; a late item of an older generation is discarded.
    The minimap PNG is rendered here (after a fold, at most `minimap_hz`), never on the
    pipeline or the status thread.
    """

    name = "map"

    def __init__(self, runner, max_hz=3.0, minimap_hz=1.0, frame_log=None, log=print):
        super().__init__(log)
        self.runner = runner
        self.frame_log = frame_log
        self.max_hz = float(max_hz)
        self.minimap_hz = float(minimap_hz)
        self.slot = NewestSlot()
        self.lock = threading.Lock()
        self.window = Window("map_ms")
        self.applied_gen = 0
        self.folded = 0
        self.stale = 0
        self.resets = 0
        self.metrics = None
        self.minimap_png = None
        self.minimap_serial = 0
        self._last_minimap = -1e9

    def post(self, item):
        self.slot.put(item)

    @property
    def dropped(self):
        return self.slot.dropped

    def _run(self):
        period = 1.0 / self.max_hz if self.max_hz > 0 else 0.0
        next_t = 0.0
        while not self.stop_event.is_set():
            wait = next_t - time.perf_counter()
            if wait > 0:
                self.stop_event.wait(wait)
                continue
            item = self.slot.get(timeout=0.25)
            if item is None:
                continue
            t0 = time.perf_counter()
            next_t = t0 + period
            if item.reset_gen > self.applied_gen:
                self.runner.reset()
                self.applied_gen = item.reset_gen
                self.resets += 1
                with self.lock:
                    self.metrics = None
                self.log(f"[map] reset (generation {item.reset_gen})")
            elif item.reset_gen < self.applied_gen:
                self.stale += 1
                continue
            try:
                self.runner.update(item.ids, item.pose, fov_h_deg=item.fov_h_deg)
                png = None
                if self.minimap_hz > 0 and t0 - self._last_minimap >= 0.95 / self.minimap_hz:
                    self._last_minimap = t0
                    png = self.runner.minimap_png()
                m = self.runner.metrics(frame_id=item.frame_id)
            except Exception as exc:
                self._error_once("map fold", exc)
                continue
            map_ms = (time.perf_counter() - t0) * 1e3
            m["map_ms"] = round(map_ms, 3)
            if png is not None and self.frame_log is not None:
                self.frame_log.minimap(png, dict(
                    t=time.time(), frame_id=int(item.frame_id), map_ms=round(map_ms, 1),
                    **{k: m.get(k) for k in ("frames", "coverage_fraction", "surveyed_area_m2",
                                             "bleached_area_m2", "class_area_m2")}))
            with self.lock:
                self.metrics = m
                if png is not None:
                    self.minimap_png = png
                    self.minimap_serial += 1
            self.folded += 1
            self.window.add(map_ms=map_ms)

    def latest(self):
        """-> (metrics dict | None, minimap png | None, minimap serial)."""
        with self.lock:
            return self.metrics, self.minimap_png, self.minimap_serial


class Saver(_Worker):
    """`MapRunner.save_artifacts` every `every_s`, on request (disconnect) and at `close()`."""

    name = "saver"

    def __init__(self, runner, out_dir, every_s=60.0, extra=None, log=print):
        super().__init__(log)
        self.runner, self.out_dir = runner, out_dir
        self.every_s = float(every_s)
        self.extra = extra or (lambda: {})
        self.event = threading.Event()
        self.reason = None
        self.saves = 0

    def request(self, reason):
        self.reason = reason
        self.event.set()

    def save(self, reason):
        if self.runner.hm.frames == 0:
            return None
        try:
            extra = dict(reason=reason)
            extra.update(self.extra())
            paths = self.runner.save_artifacts(self.out_dir, extra=extra)
            self.saves += 1
            self.log(f"[save] {reason}: {self.runner.hm.frames} map frames -> {self.out_dir}")
            return paths
        except Exception as exc:
            self._error_once(f"save ({reason})", exc)
            return None

    def _run(self):
        next_t = time.perf_counter() + self.every_s
        while not self.stop_event.is_set():
            fired = self.event.wait(max(0.05, min(0.5, next_t - time.perf_counter())))
            if self.stop_event.is_set():
                return
            if fired:
                self.event.clear()
                self.save(self.reason or "requested")
            elif self.every_s > 0 and time.perf_counter() >= next_t:
                next_t = time.perf_counter() + self.every_s
                self.save("autosave")

    def close(self):
        self.stop()
        return self.save("shutdown")
