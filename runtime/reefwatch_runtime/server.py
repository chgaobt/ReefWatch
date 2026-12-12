"""ReefWatch detection server: CSEG v1 / CSG2 v2 over TCP (default 127.0.0.1:5556).

One RGB frame in, one palette-coloured RGBA class mask + 4 health-class pixel fractions + 4
stats out. CSG2 requests also carry the capture camera pose; with POSE_VALID set the frame's
class ids are folded into the 2.5D health map and the response carries MAP_METRICS and, at
most `--minimap-hz` times a second, a minimap PNG. Wire contract: docs/PROTOCOL.md.

Ported from CoralUnreal `scripts/runtime/live_seg_server.py`; the behaviour the Unreal client
depends on is unchanged:
  * the model is loaded ONCE; a client may disconnect / reconnect freely, a new connection
    replaces the current one (at a frame boundary), queued stale connections are dropped;
  * every resolution in `--warmup-res` is run once before READY (the first forward at an
    unseen shape can outlast the client's 2 s OFFLINE timeout);
  * input is RGB8 (fmt 0) or JPEG (fmt 1); the mask is returned at the request resolution;
  * input sides are padded to the model's multiple (256 for the DAPPM milestone model);
  * a 7-class model is collapsed to the 4 health classes for CLASS_FRAC and the map; the mask
    is coloured in the 4 HUD colours (`--mask-classes 4`, default) or the 7 label colours;
  * the map update runs AFTER the response is sent, so MAP_METRICS lags one frame;
  * one status line per second, optionally appended as JSON lines (`--log-json`).

Streaming (request flag STREAM_REPLIES, docs/PROTOCOL.md "Streaming replies"): from the first
flagged request on, the connection runs newest-frame processing: a reader thread drains the
socket into a single newest-frame slot (frames the model cannot keep up with are skipped and
counted), this thread infers the newest frame and answers it asynchronously with FRAME_INFO
(frame_id, capture world time, server timings). WANT_INFO adds FRAME_INFO / SERVER_INFO to
ordinary replies. Without either flag the request/response loop and its bytes are unchanged.

Native classes (request flag WANT_NATIVE_CLASSES, per request, any mode): with a 7-class model
the mask of that response is coloured in the 7 native colours and CLASS_FRAC_NATIVE (block 9)
carries the 7 fractions; CLASS_FRAC and the map stay health. `--mask-classes` only sets the
colours of requests WITHOUT the flag (unchanged bytes). SERVER_INFO lists both class tables.

Run:  python -m reefwatch_runtime            (from runtime/, see tools/start_server.bat)
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import socket
import struct
import sys
import threading
import time
import traceback

import numpy as np

from . import config
from . import protocol as P
from .backend import TorchBackend, timed_predict
from .model import HEALTH_NAMES, HEALTH_PALETTE_RGBA, SEVEN_PALETTE_RGBA, class_scheme

HDR_SCRATCH = max(P.REQ_V1_SIZE, P.REQ_V2_SIZE)


# --------------------------------------------------------------------------- jpeg
def decode_jpeg(buf):
    """JPEG bytes -> HxWx3 uint8 RGB (cv2 when available, else PIL)."""
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        arr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise ValueError("cv2.imdecode returned None")
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    import io
    from PIL import Image
    return np.array(Image.open(io.BytesIO(buf)).convert("RGB"))


# --------------------------------------------------------------------------- sockets
def recv_exact(conn, mv, n):
    """Fill mv[:n]. False on clean EOF. A timeout mid-message is not an error: keep waiting."""
    got = 0
    while got < n:
        try:
            k = conn.recv_into(mv[got:n], n - got)
        except socket.timeout:
            continue
        if k == 0:
            return False
        got += k
    return True


def recv_header(conn, mv, n, pending):
    """Header read that can be pre-empted at a message boundary -> 'ok' | 'eof' | 'replaced'."""
    got = 0
    while got < n:
        try:
            k = conn.recv_into(mv[got:n], n - got)
        except socket.timeout:
            if got == 0 and pending():
                return "replaced"
            continue
        if k == 0:
            return "eof"
        got += k
    return "ok"


def send_parts(conn, parts):
    for p in parts:                     # TCP_NODELAY is on, so no extra latency
        conn.sendall(p)


def recv_until(conn, mv, n, stopped):
    """Fill mv[:n] on a socket that has a timeout; a timeout is retried until `stopped()`.
    False on EOF or once stopped."""
    got = 0
    while got < n:
        try:
            k = conn.recv_into(mv[got:n], n - got)
        except socket.timeout:
            if stopped():
                return False
            continue
        if k == 0:
            return False
        got += k
    return True


class _StreamItem:
    """One request received on a streaming connection (owns its pixel buffer)."""

    __slots__ = ("hdr", "req", "rgb", "raw", "t_rx", "reset_gen", "want_minimap")

    def __init__(self, hdr, req, rgb, raw, t_rx, reset_gen):
        self.hdr, self.req, self.rgb, self.raw = hdr, req, rgb, raw
        self.t_rx, self.reset_gen = t_rx, reset_gen
        self.want_minimap = bool(req["want_minimap"])


class _StreamSession:
    """Per-connection streaming state shared by the reader thread and the inference loop."""

    def __init__(self):
        self.cond = threading.Condition()
        self.item = None                 # newest received request, not yet inferred
        self.closed = False
        self.reason = "EOF"
        self.frames_rx = 0
        self.frames_done = 0
        self.frames_skipped = 0
        self.reset_gen = 0               # RESET_MAP rising edges seen by the reader
        self.applied_gen = 0             # ... of which the inference loop has applied

    def put(self, item):
        with self.cond:
            old = self.item
            if old is not None:          # never inferred: skipped; its minimap request lives on
                self.frames_skipped += 1
                item.want_minimap = item.want_minimap or old.want_minimap
            self.item = item
            self.frames_rx += 1
            self.cond.notify()

    def close(self, reason=None):
        with self.cond:
            if not self.closed and reason:
                self.reason = reason
            self.closed = True
            self.cond.notify_all()


# --------------------------------------------------------------------------- stats
class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = "waiting"
        self.res = "-"
        self._reset()

    def _reset(self):
        self.n = 0
        self.infer_ms = self.total_ms = self.map_ms = 0.0
        self.map_n = self.rx = self.tx = 0

    def add(self, infer_ms, total_ms, rx, tx, res, map_ms=None):
        with self.lock:
            self.n += 1
            self.infer_ms += infer_ms
            self.total_ms += total_ms
            if map_ms is not None:
                self.map_ms += map_ms
                self.map_n += 1
            self.rx += rx
            self.tx += tx
            self.res = res

    def snapshot_and_reset(self, dt):
        with self.lock:
            n, i, t, rx, tx = self.n, self.infer_ms, self.total_ms, self.rx, self.tx
            mm, mn, res, state = self.map_ms, self.map_n, self.res, self.state
            self._reset()
        return dict(fps=round(n / dt, 2) if dt > 0 else 0.0, n=n,
                    infer_ms=round(i / n, 2) if n else 0.0,
                    total_ms=round(t / n, 2) if n else 0.0,
                    map_ms=round(mm / mn, 2) if mn else 0.0, map_n=mn,
                    rx_MBps=round(rx / dt / 1e6, 2) if dt else 0.0,
                    tx_MBps=round(tx / dt / 1e6, 2) if dt else 0.0,
                    res=res, client=state)


def status_thread(stats, stop, log_json=None, cuda=False, period=1.0, quiet=False):
    """The 1-per-second status line (and optional JSON-lines log)."""
    torch = None
    if cuda:
        import torch
    fh = None
    if log_json:
        os.makedirs(os.path.dirname(os.path.abspath(log_json)) or ".", exist_ok=True)
        fh = open(log_json, "a", encoding="utf-8")
    last = time.perf_counter()
    try:
        while not stop.wait(period):
            now = time.perf_counter()
            dt, last = now - last, now
            s = stats.snapshot_and_reset(dt)
            if torch is not None:
                s["vram_reserved_MiB"] = round(torch.cuda.memory_reserved() / 2**20, 1)
            if not quiet:
                vram = f" | vram {s['vram_reserved_MiB']:.0f} MiB" if torch is not None else ""
                mp = f" | map {s['map_ms']:5.2f} ms" if s["map_n"] else ""
                print(f"[seg] fps {s['fps']:6.2f} | infer {s['infer_ms']:6.2f} ms | "
                      f"total {s['total_ms']:6.2f} ms{mp} | {s['res']:>9s} | "
                      f"rx {s['rx_MBps']:5.1f} tx {s['tx_MBps']:5.1f} MB/s{vram} | {s['client']}",
                      flush=True)
            if fh:
                s["t"] = time.time()
                fh.write(json.dumps(s) + "\n")
                fh.flush()
    finally:
        if fh:
            fh.close()


# --------------------------------------------------------------------------- map worker
class MapWorker:
    """`--map-async`: folds frames into the health map on its own thread, so the 40-110 ms map
    update + minimap render no longer sits between one reply and the next request.

    Latest wins: if a new posed frame arrives while the previous one is still waiting (not yet
    started), the waiting one is replaced and counted in `dropped`. MAP_METRICS then describes
    the most recently *completed* fold (one or more frames behind the mask) instead of exactly
    the previous frame. RESET_MAP is ordered: it is applied on this thread after any fold in
    progress and before the next frame, and results of pre-reset folds are discarded.
    """

    def __init__(self, server):
        self.server = server
        self.cond = threading.Condition()
        self.item = None                  # (health ids, pose, fov, frame_id)
        self.want_minimap = False         # sticky until a minimap is rendered
        self.reset_req = False
        self.gen = 0
        self.busy = False
        self.stopping = False
        self.metrics = self.minimap = self.error = None
        self.map_ms = 0.0
        self.folded = self.dropped = 0
        self.thread = threading.Thread(target=self._run, daemon=True, name="map-worker")
        self.thread.start()

    def post(self, item, want_minimap):
        with self.cond:
            if self.item is not None:
                self.dropped += 1
            self.item = item
            self.want_minimap = self.want_minimap or want_minimap
            self.cond.notify()

    def reset(self):
        with self.cond:
            self.item = None
            self.reset_req = True
            self.gen += 1
            self.metrics = self.minimap = None
            self.cond.notify()

    def take(self):
        """-> (metrics bytes | None, minimap bytes | None (handed out once), map_ms, error | None)."""
        with self.cond:
            mm, self.minimap = self.minimap, None
            err, self.error = self.error, None
            return self.metrics, mm, self.map_ms, err

    def wait_idle(self, timeout=10.0):
        """Block until nothing is queued or folding (tests, and before a save)."""
        end = time.perf_counter() + timeout
        with self.cond:
            while self.item is not None or self.reset_req or self.busy:
                left = end - time.perf_counter()
                if left <= 0:
                    return False
                self.cond.wait(left)
        return True

    def _run(self):
        while True:
            with self.cond:
                while not (self.stopping or self.item is not None or self.reset_req):
                    self.cond.wait()
                if self.stopping and self.item is None and not self.reset_req:
                    return
                item, self.item = self.item, None
                do_reset, self.reset_req = self.reset_req, False
                want, gen = self.want_minimap, self.gen
                self.busy = True
            try:
                if do_reset:
                    self.server.runner.reset()
                if item is not None:
                    metrics, minimap, map_ms, err = self.server.fold(*item, want_minimap=want)
                    with self.cond:
                        if gen == self.gen:
                            self.folded += 1
                            self.map_ms = map_ms
                            if metrics is not None:
                                self.metrics = metrics
                            if minimap is not None:
                                self.minimap = minimap
                                self.want_minimap = False
                            if err is not None:
                                self.error = err
            finally:
                with self.cond:
                    self.busy = False
                    self.cond.notify_all()

    def close(self, timeout=10.0):
        """Finish the queued fold (so the map saved on disconnect includes it), then stop."""
        with self.cond:
            self.stopping = True
            self.cond.notify_all()
        self.thread.join(timeout)


# --------------------------------------------------------------------------- server
class Server:
    """Owns the listener, the accept queue and the per-client request loop."""

    def __init__(self, backend, scheme, runner=None, host=config.DEFAULT_HOST,
                 port=config.DEFAULT_PORT, map_log=None, map_save_every=60.0,
                 log_json=None, quiet=False, ready_file=None, map_async=False, recorder=None,
                 stream_send_timeout=2.0, server_name=None):
        if scheme.num_classes != backend.num_classes:
            raise ValueError(f"class scheme has {scheme.num_classes} classes, backend "
                             f"{backend.num_classes}")
        self.backend, self.scheme, self.runner = backend, scheme, runner
        self.host, self.port = host, int(port)
        self.map_log, self.map_save_every = map_log, float(map_save_every)
        self.log_json, self.quiet = log_json, quiet
        self.ready_file = ready_file
        self.map_async = bool(map_async)
        self.worker = None               # the current client's MapWorker (map_async only)
        self.recorder = recorder         # `--record`: session.SessionRecorder, or None
        self.reset_gen = 0               # RESET_MAP generation, counted like the board receiver
        self._prev_reset = False
        self.stats = Stats()
        self.stop_event = threading.Event()
        self.q = queue.Queue()
        self.fps = 0.0                       # EWMA server seg fps, sent back in stats[3]
        self.listener = None
        self._threads = []
        self._identity = scheme.num_classes == 4
        self._pal32 = None
        self._pal32_native = None
        self.stream_send_timeout = float(stream_send_timeout)
        self.server_name = server_name
        self._server_info = None

    def server_info(self):
        """SERVER_INFO block body, sent once per connection to a client that asks (WANT_INFO)."""
        if self._server_info is None:
            b = self.backend
            cuda = bool(getattr(b, "is_cuda", False))
            name = self.server_name or ("PC GPU" if cuda else "PC CPU")
            extra = dict(program="reefwatch_runtime", backend=getattr(b, "name", "?"),
                         device=str(getattr(b, "device", "")), fp16=bool(getattr(b, "fp16", False)),
                         classes=self.scheme.num_classes, streaming=True,
                         health_classes=P.class_table(HEALTH_NAMES, HEALTH_PALETTE_RGBA),
                         mask_default=(7 if self.native_supported and not self.scheme.mask_uses_health
                                       else 4))
            if self.native_supported:        # WANT_NATIVE_CLASSES is honoured
                extra["native_classes"] = P.class_table(self.scheme.native_names, SEVEN_PALETTE_RGBA)
            meta = getattr(b, "ckpt_meta", None) or {}
            if "model" in meta:
                extra["model"] = meta["model"]
            if cuda:
                try:
                    import torch
                    extra["gpu"] = torch.cuda.get_device_name(b.device)
                except Exception:                   # informational only
                    pass
            self._server_info = P.pack_server_info(name, "pc", **extra)
        return self._server_info

    def log(self, msg):
        if not self.quiet:
            print(msg, flush=True)

    # ------------------------------------------------------------------ per frame
    def colourize(self, ids):
        """Native ids (h, w) -> (rgba (h, w, 4) uint8, class_frac float32[4]).

        One uint32 gather per pixel through a palette indexed by NATIVE id (the 7->4 collapse
        is folded into the table when the mask is coloured in health classes), and the health
        fractions from the 7-bin native histogram, so no per-pixel health image is needed.
        """
        rgba, frac, _ = self.colourize_req(ids, False)
        return rgba, frac

    @property
    def native_supported(self):
        """WANT_NATIVE_CLASSES is honoured: the model has its own (7) classes, not just health."""
        return self.scheme.num_classes == 7

    def colourize_req(self, ids, want_native):
        """As `colourize`, per request: with `want_native` (WANT_NATIVE_CLASSES) and a 7-class
        model the mask is in the 7 native colours whatever `--mask-classes` says, and the 7
        native fractions come back too.
        -> (rgba (h, w, 4), health frac float32[4], native frac float32[7] | None)."""
        sc = self.scheme
        if self._pal32 is None:
            pal = sc.mask_palette[sc.to_health] if sc.mask_uses_health else sc.mask_palette
            self._pal32 = np.ascontiguousarray(pal, np.uint8).view(np.uint32).reshape(-1)
            self._pal32_native = np.ascontiguousarray(SEVEN_PALETTE_RGBA, np.uint8).view(np.uint32).reshape(-1)
        native = bool(want_native) and self.native_supported
        pal32 = self._pal32_native if native else self._pal32
        rgba = pal32[ids].view(np.uint8).reshape(ids.shape + (4,))
        counts = np.bincount(ids.reshape(-1), minlength=sc.num_classes)[:sc.num_classes]
        # count * float32(1/n): the same rounding as the original on-GPU `counts / n` (torch
        # divides by a scalar as a multiply by its float32 reciprocal), so CLASS_FRAC is bit-identical
        inv_n = np.float32(1.0) / np.float32(ids.size)
        native_frac = counts.astype(np.float32) * inv_n if native else None
        if not self._identity:
            counts = np.bincount(sc.to_health, weights=counts, minlength=4)
        frac = counts[:4].astype(np.float32) * inv_n
        return rgba, frac, native_frac

    def health_ids(self, ids):
        """Native ids -> health ids (0..3), the map's input. A fresh array."""
        return ids.copy() if self._identity else np.take(self.scheme.to_health, ids)

    def fold(self, d_ids, d_pose, d_fov, d_fid, want_minimap=False):
        """Fold one frame into the map; render the minimap if wanted and due; build MAP_METRICS.
        Best effort: a map failure never takes segmentation down.
        -> (metrics bytes | None, minimap png | None, map_ms, error bytes | None)"""
        runner = self.runner
        t_map = time.perf_counter()
        minimap = None
        try:
            runner.update(d_ids, d_pose, fov_h_deg=d_fov)
            # the rate cap is timed from when the render STARTS
            if want_minimap and runner.minimap_due(now=t_map):
                runner.note_minimap_sent(now=t_map)
                minimap = runner.minimap_png()
            m = runner.metrics(frame_id=d_fid)
            map_ms = (time.perf_counter() - t_map) * 1000.0
            m["map_ms"] = round(map_ms, 3)
            if minimap is not None and self.recorder is not None:
                self.recorder.minimap(minimap, dict(
                    t=time.time(), frame_id=int(d_fid), map_ms=round(map_ms, 1),
                    **{k: m.get(k) for k in ("frames", "coverage_fraction", "surveyed_area_m2",
                                             "bleached_area_m2", "class_area_m2")}))
            return json.dumps(m, separators=(",", ":")).encode("utf-8"), minimap, map_ms, None
        except Exception as exc:
            map_ms = (time.perf_counter() - t_map) * 1000.0
            self.log(f"[map] update FAILED on frame {d_fid}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            err = (f"health map update failed on frame {d_fid}: "
                   f"{type(exc).__name__}: {exc}").encode("utf-8")[:1024]
            return None, minimap, map_ms, err

    def serve_client(self, conn, addr, pending=lambda: False):
        """Serve one client until it disconnects, misbehaves, or is replaced."""
        backend, runner = self.backend, self.runner
        hdr = bytearray(HDR_SCRATCH)
        hdr_mv = memoryview(hdr)
        self.log(f"[seg] client connected {addr}")
        with self.stats.lock:
            self.stats.state = f"connected {addr[0]}:{addr[1]}"
        deferred = None                  # (health ids, pose, fov, frame_id) for the map
        cached_metrics = None            # MAP_METRICS bytes from the last folded frame
        cached_minimap = None            # MINIMAP_PNG bytes waiting to ride out
        minimap_wanted = False
        last_map_ms = 0.0
        warned_no_map = False
        map_error = None                 # ERROR text for the next response
        n_rx = 0                         # requests on this connection (for FRAME_INFO)
        info_sent = False                # SERVER_INFO goes out once per connection
        worker = MapWorker(self) if (self.map_async and runner is not None) else None
        self.worker = worker
        try:
            while not self.stop_event.is_set():
                conn.settimeout(0.25)                    # only the header read is pre-emptible
                st = recv_header(conn, hdr_mv, P.MAGIC_SIZE, pending)
                if st == "eof":
                    self.log("[seg] client disconnected (EOF)")
                    return
                if st == "replaced":
                    self.log("[seg] pre-empting idle client for a new connection")
                    return
                t_recv = time.perf_counter()
                conn.settimeout(None)                    # payload + response never time out

                magic = bytes(hdr[:P.MAGIC_SIZE])
                if magic == P.MAGIC_V1:
                    v2, req = False, None
                    if not recv_exact(conn, hdr_mv[P.MAGIC_SIZE:P.REQ_V1_SIZE],
                                      P.REQ_V1_SIZE - P.MAGIC_SIZE):
                        self.log("[seg] client disconnected mid-header")
                        return
                    r = P.unpack_request_v1(hdr)
                    fid, w, h, fmt, plen = (r["frame_id"], r["width"], r["height"], r["fmt"],
                                            r["payload_len"])
                elif magic == P.MAGIC_V2:
                    v2 = True
                    if not recv_exact(conn, hdr_mv[P.MAGIC_SIZE:P.REQ_V2_SIZE],
                                      P.REQ_V2_SIZE - P.MAGIC_SIZE):
                        self.log("[seg] client disconnected mid-header")
                        return
                    req = P.unpack_request_v2(hdr)
                    fid, w, h, fmt, plen = (req["frame_id"], req["width"], req["height"],
                                            req["fmt"], req["payload_len"])
                    if req["version"] != P.VERSION_V2:
                        self.log(f"[seg] MALFORMED CSG2 version={req['version']} -- dropping client")
                        return
                else:
                    self.log(f"[seg] MALFORMED header magic={magic!r} -- dropping client")
                    return

                if (not (0 < w <= P.MAX_DIM) or not (0 < h <= P.MAX_DIM)
                        or plen > P.MAX_PAYLOAD or fmt not in (P.FMT_RGB8, P.FMT_JPEG)
                        or (fmt == P.FMT_RGB8 and plen != w * h * 3)):
                    self.log(f"[seg] MALFORMED header magic={magic!r} {w}x{h} fmt={fmt} "
                             f"len={plen} -- dropping client")
                    return

                need = h * w * 3
                if fmt == P.FMT_RGB8:
                    buf = backend.staging(need)
                    if not recv_exact(conn, memoryview(buf), plen):
                        self.log("[seg] client disconnected mid-payload")
                        return
                    raw = buf                            # the request payload as received
                    rgb = buf.reshape(h, w, 3)
                else:
                    jbuf = bytearray(plen)
                    if plen and not recv_exact(conn, memoryview(jbuf), plen):
                        self.log("[seg] client disconnected mid-payload")
                        return
                    raw = jbuf
                    try:
                        img = decode_jpeg(bytes(jbuf))
                    except Exception as exc:
                        self.log(f"[seg] JPEG decode failed: {exc} -- dropping client")
                        return
                    if img.shape[0] != h or img.shape[1] != w:
                        from PIL import Image
                        img = np.array(Image.fromarray(img).resize((w, h), Image.BILINEAR))
                    buf = backend.staging(need)
                    buf[:] = np.ascontiguousarray(img, np.uint8).reshape(-1)
                    rgb = buf.reshape(h, w, 3)
                t_rx = time.perf_counter()               # whole request received
                n_rx += 1

                if v2 and (req["flags"] & P.FLAG_STREAM_REPLIES):
                    # STREAM_REPLIES: from here on this connection runs newest-frame processing
                    # with asynchronous replies (a client does not mix modes on one connection)
                    self._serve_streaming(conn, pending, worker, bytes(hdr[:P.REQ_V2_SIZE]), req,
                                          rgb, raw, t_rx, info_sent, n_rx - 1)
                    return

                # No per-connection warm-up: shapes are pre-warmed at startup (--warmup-res).
                ids, stats3, infer_ms = timed_predict(backend, rgb)
                rgba, frac, native_frac = self.colourize_req(
                    ids, v2 and P.wants_native(req["flags"]))
                frac_bytes = frac.astype("<f4").tobytes()
                s3 = stats3 if stats3 is not None else np.zeros(3, np.float32)
                stats_bytes = np.array([s3[0], s3[1], s3[2], self.fps], dtype="<f4").tobytes()
                mask_mv = memoryview(rgba.reshape(-1))

                if not v2:
                    total_ms = (time.perf_counter() - t_recv) * 1000.0
                    head = P.pack_response_header_v1(fid, w, h, infer_ms, total_ms)
                    send_parts(conn, (head, mask_mv, frac_bytes + stats_bytes))
                    payload_len = P.v1_payload_len(w, h)
                    req_hdr, resp_hdr = P.REQ_V1_SIZE, P.RESP_V1_SIZE
                else:
                    reset = bool(req["reset_map"])
                    if reset and not self._prev_reset:     # sticky flag: count rising edges
                        self.reset_gen += 1
                    self._prev_reset = reset
                    if req["reset_map"] and runner is not None:
                        if worker is not None:
                            worker.reset()
                        else:
                            runner.reset()
                        deferred = cached_metrics = cached_minimap = None
                        self.log(f"[map] RESET_MAP at frame {fid}")
                    if worker is not None:
                        w_metrics, w_minimap, last_map_ms, w_err = worker.take()
                        cached_metrics = w_metrics
                        if w_minimap is not None:
                            cached_minimap = w_minimap
                        if w_err is not None:
                            map_error = w_err
                    blocks = [(P.BLOCK_MASK_RGBA, mask_mv), (P.BLOCK_CLASS_FRAC, frac_bytes),
                              (P.BLOCK_STATS, stats_bytes)]
                    if native_frac is not None:          # WANT_NATIVE_CLASSES honoured
                        blocks.append((P.BLOCK_CLASS_FRAC_NATIVE,
                                       P.pack_class_frac_native(native_frac)))
                    if cached_metrics is not None:
                        blocks.append((P.BLOCK_MAP_METRICS, cached_metrics))
                    if cached_minimap is not None:
                        # rendered because the client asked; rides out on the first response
                        # after the render, whether or not this request asked again
                        blocks.append((P.BLOCK_MINIMAP_PNG, cached_minimap))
                        cached_minimap = None
                    if runner is None and req["pose_valid"] and not warned_no_map:
                        blocks.append((P.BLOCK_ERROR,
                                       b"health map disabled on this server (--no-map or DEM missing)"))
                        warned_no_map = True
                    if map_error is not None:
                        blocks.append((P.BLOCK_ERROR, map_error))
                        map_error = None
                    if P.wants_info(req["flags"]):       # only on request: flag off = same bytes
                        blocks.append((P.BLOCK_FRAME_INFO, P.pack_frame_info(
                            fid, req["world_time_s"], 0.0, (time.perf_counter() - t_rx) * 1e3,
                            n_rx, n_rx, 0)))
                        if not info_sent:
                            blocks.append((P.BLOCK_SERVER_INFO, self.server_info()))
                            info_sent = True
                    total_ms = (time.perf_counter() - t_recv) * 1000.0
                    head, parts = P.build_response_v2(fid, w, h, infer_ms, last_map_ms,
                                                      total_ms, blocks)
                    payload_len = struct.unpack_from("<I", head, 28)[0]
                    send_parts(conn, [head] + parts)
                    req_hdr, resp_hdr = P.REQ_V2_SIZE, P.RESP_V2_SIZE

                    # ---- everything below happens AFTER the client has its mask ----
                    if self.recorder is not None:
                        # the receive buffer is reused only by the next request, so the
                        # request bytes are still intact here; the recorder copies them
                        t_sent = time.perf_counter()
                        self.recorder.request(hdr_mv[:P.REQ_V2_SIZE], raw, t_rx)
                        self.recorder.mask(ids, dict(
                            frame_id=int(fid), world_time_s=float(req["world_time_s"]),
                            t_done=time.time(), rx_to_done_ms=round((t_sent - t_rx) * 1e3, 2),
                            infer_ms=round(infer_ms, 2),
                            pose=(dict(location_cm=list(req["cam"]), rotation_deg=list(req["rot"]))
                                  if req["pose_valid"] else None),
                            fov_h_deg=float(req["fov_h_deg"]), reset_gen=self.reset_gen,
                            class_frac=[round(float(v), 4) for v in frac], backend="pc"))
                    if worker is not None:
                        if req["pose_valid"]:
                            worker.post((self.health_ids(ids),
                                         dict(location_cm=req["cam"], rotation_deg=req["rot"]),
                                         float(req["fov_h_deg"]), fid),
                                        bool(req["want_minimap"]))
                    else:
                        minimap_wanted = minimap_wanted or bool(req["want_minimap"])
                        if runner is not None and req["pose_valid"]:
                            deferred = (self.health_ids(ids),
                                        dict(location_cm=req["cam"], rotation_deg=req["rot"]),
                                        float(req["fov_h_deg"]), fid)
                    if deferred is not None:
                        d_metrics, d_minimap, last_map_ms, d_err = self.fold(
                            *deferred, want_minimap=minimap_wanted)
                        deferred = None
                        if d_metrics is not None:
                            cached_metrics = d_metrics
                        if d_minimap is not None:
                            cached_minimap = d_minimap
                            minimap_wanted = False
                        if d_err is not None:
                            map_error = d_err

                self.stats.add(infer_ms, total_ms, req_hdr + plen, resp_hdr + payload_len,
                               f"{w}x{h}",
                               map_ms=(last_map_ms if (v2 and runner is not None) else None))
                inst = 1000.0 / max(total_ms, 1e-3)
                self.fps = inst if self.fps <= 0 else 0.9 * self.fps + 0.1 * inst
                if pending():            # a busy client is also replaced, at a frame boundary
                    self.log("[seg] new connection replaces the current client")
                    return
        except (ConnectionResetError, ConnectionAbortedError) as exc:
            self.log(f"[seg] client dropped: {type(exc).__name__}")
        except OSError as exc:
            self.log(f"[seg] socket error: {exc}")
        finally:
            try:
                conn.close()
            except OSError:
                pass
            if worker is not None:
                worker.close()
                if worker.folded or worker.dropped:
                    self.log(f"[map] async: {worker.folded} frames folded, {worker.dropped} "
                             f"superseded while the map was busy")
            with self.stats.lock:
                self.stats.state = "waiting"
            self.fps = 0.0

    # ------------------------------------------------------------------ streaming
    def _stream_reader(self, conn, sess, prev_reset):
        """Reader thread of a streaming connection: drain the socket, parse and validate every
        request, keep only the newest in the session slot. Never writes on the socket."""
        backend = self.backend
        hdr = bytearray(P.REQ_V2_SIZE)
        mv = memoryview(hdr)
        stopped = lambda: sess.closed or self.stop_event.is_set()   # noqa: E731
        reason = "EOF"
        try:
            while not stopped():
                if not recv_until(conn, mv, P.MAGIC_SIZE, stopped):
                    return
                magic = bytes(hdr[:P.MAGIC_SIZE])
                if magic != P.MAGIC_V2:
                    reason = (f"MALFORMED: {'CSEG v1' if magic == P.MAGIC_V1 else repr(magic)} "
                              f"request on a streaming connection")
                    return
                if not recv_until(conn, mv[P.MAGIC_SIZE:], P.REQ_V2_SIZE - P.MAGIC_SIZE, stopped):
                    return
                req = P.unpack_request_v2(hdr)
                w, h, fmt, plen = req["width"], req["height"], req["fmt"], req["payload_len"]
                if req["version"] != P.VERSION_V2:
                    reason = f"MALFORMED CSG2 version={req['version']}"
                    return
                if (not (0 < w <= P.MAX_DIM) or not (0 < h <= P.MAX_DIM)
                        or plen > P.MAX_PAYLOAD or fmt not in (P.FMT_RGB8, P.FMT_JPEG)
                        or (fmt == P.FMT_RGB8 and plen != w * h * 3)):
                    reason = f"MALFORMED header {w}x{h} fmt={fmt} len={plen}"
                    return
                raw = np.empty(plen, np.uint8)          # this frame's own buffer
                if plen and not recv_until(conn, memoryview(raw), plen, stopped):
                    return
                t_rx = time.perf_counter()
                if fmt == P.FMT_RGB8:
                    rgb = raw.reshape(h, w, 3)
                else:
                    try:
                        img = decode_jpeg(raw.tobytes())
                    except Exception as exc:
                        reason = f"JPEG decode failed: {exc}"
                        return
                    if img.shape[0] != h or img.shape[1] != w:
                        from PIL import Image
                        img = np.array(Image.fromarray(img).resize((w, h), Image.BILINEAR))
                    rgb = np.ascontiguousarray(img, np.uint8)
                reset = bool(req["reset_map"])
                if reset and not prev_reset:            # sticky on the client: rising edges only
                    sess.reset_gen += 1
                    self.reset_gen += 1
                prev_reset = reset
                if self.recorder is not None:           # every request, inferred or not
                    self.recorder.request(mv[:P.REQ_V2_SIZE], raw, t_rx)
                sess.put(_StreamItem(bytes(hdr), req, rgb, raw, t_rx, sess.reset_gen))
        except OSError as exc:
            reason = f"{type(exc).__name__}: {exc}"
        finally:
            sess.close(reason)

    def _serve_streaming(self, conn, pending, worker, first_hdr, first_req, first_rgb, first_raw,
                         first_t_rx, info_sent, frames_before):
        """STREAM_REPLIES: newest-frame processing with asynchronous replies (FRAME_INFO on each).
        Runs on the client's serve thread; returns when the client goes, misbehaves, is replaced
        or the server stops. `worker` is the connection's MapWorker (map_async) or None."""
        runner = self.runner
        sess = _StreamSession()
        sess.frames_rx = frames_before          # requests answered before streaming began
        sess.frames_done = frames_before
        with self.stats.lock:
            self.stats.state = self.stats.state.replace("connected", "streaming")
        self.log(f"[seg] STREAM_REPLIES: newest-frame processing, async replies "
                 f"(send timeout {self.stream_send_timeout:g} s)")
        st = dict(cached_metrics=None, cached_minimap=None, minimap_wanted=False, last_map_ms=0.0,
                  warned_no_map=False, map_error=None, info_sent=info_sent)
        # the first flagged request is already in hand (the serve loop read it)
        prev_reset = bool(first_req["reset_map"])
        if prev_reset and not self._prev_reset:
            self.reset_gen += 1
        if prev_reset:
            sess.reset_gen = 1
        self._prev_reset = False
        if self.recorder is not None:
            self.recorder.request(memoryview(first_hdr), first_raw, first_t_rx)
        first = _StreamItem(first_hdr, first_req, np.array(first_rgb, copy=True), first_raw,
                            first_t_rx, sess.reset_gen)
        sess.put(first)
        conn.settimeout(self.stream_send_timeout)     # bounds each send; reads retry on timeout
        reader = threading.Thread(target=self._stream_reader, args=(conn, sess, prev_reset),
                                  daemon=True, name="stream-reader")
        reader.start()
        try:
            while True:
                with sess.cond:
                    while (sess.item is None and not sess.closed and not self.stop_event.is_set()
                           and not pending()):
                        sess.cond.wait(0.25)
                    if sess.closed:
                        self.log(f"[seg] streaming client gone ({sess.reason})")
                        return
                    if self.stop_event.is_set() or pending():
                        self.log("[seg] new connection replaces the streaming client")
                        return
                    item, sess.item = sess.item, None
                if not self._stream_one(conn, sess, item, worker, st):
                    return
        except (ConnectionResetError, ConnectionAbortedError) as exc:
            self.log(f"[seg] streaming client dropped: {type(exc).__name__}")
        except OSError as exc:
            self.log(f"[seg] streaming socket error: {exc}")
        finally:
            sess.close()
            try:
                conn.shutdown(socket.SHUT_RDWR)       # ends the reader
            except OSError:
                pass
            reader.join(5.0)
            self.log(f"[seg] streaming session: {sess.frames_rx} received, {sess.frames_done} "
                     f"inferred, {sess.frames_skipped} skipped (newest wins)")

    def _stream_one(self, conn, sess, item, worker, st):
        """Infer one streamed frame, answer it, then fold it into the map. False = close."""
        backend, runner, req = self.backend, self.runner, item.req
        fid, w, h = req["frame_id"], req["width"], req["height"]
        t_start = time.perf_counter()
        ids, stats3, infer_ms = timed_predict(backend, item.rgb)
        t_done = time.perf_counter()
        with sess.cond:
            sess.frames_done += 1
            n_rx, n_done, n_skip = sess.frames_rx, sess.frames_done, sess.frames_skipped
        rgba, frac, native_frac = self.colourize_req(ids, P.wants_native(req["flags"]))
        frac_bytes = frac.astype("<f4").tobytes()
        s3 = stats3 if stats3 is not None else np.zeros(3, np.float32)
        stats_bytes = np.array([s3[0], s3[1], s3[2], self.fps], dtype="<f4").tobytes()

        if item.reset_gen > sess.applied_gen and runner is not None:
            sess.applied_gen = item.reset_gen
            if worker is not None:
                worker.reset()
            else:
                runner.reset()
            st["cached_metrics"] = st["cached_minimap"] = None
            self.log(f"[map] RESET_MAP at frame {fid} (streaming, generation {item.reset_gen})")
        sess.applied_gen = max(sess.applied_gen, item.reset_gen)
        if worker is not None:
            w_metrics, w_minimap, st["last_map_ms"], w_err = worker.take()
            st["cached_metrics"] = w_metrics
            if w_minimap is not None:
                st["cached_minimap"] = w_minimap
            if w_err is not None:
                st["map_error"] = w_err

        blocks = [(P.BLOCK_MASK_RGBA, memoryview(rgba.reshape(-1))),
                  (P.BLOCK_CLASS_FRAC, frac_bytes), (P.BLOCK_STATS, stats_bytes)]
        if native_frac is not None:                      # WANT_NATIVE_CLASSES honoured
            blocks.append((P.BLOCK_CLASS_FRAC_NATIVE, P.pack_class_frac_native(native_frac)))
        if st["cached_metrics"] is not None:
            blocks.append((P.BLOCK_MAP_METRICS, st["cached_metrics"]))
        if st["cached_minimap"] is not None:
            blocks.append((P.BLOCK_MINIMAP_PNG, st["cached_minimap"]))
            st["cached_minimap"] = None
        if runner is None and req["pose_valid"] and not st["warned_no_map"]:
            blocks.append((P.BLOCK_ERROR, b"health map disabled on this server (--no-map or DEM missing)"))
            st["warned_no_map"] = True
        if st["map_error"] is not None:
            blocks.append((P.BLOCK_ERROR, st["map_error"]))
            st["map_error"] = None
        blocks.append((P.BLOCK_FRAME_INFO, P.pack_frame_info(
            fid, req["world_time_s"], (t_start - item.t_rx) * 1e3, (t_done - item.t_rx) * 1e3,
            n_rx, n_done, n_skip, streamed=True)))
        if not st["info_sent"]:
            blocks.append((P.BLOCK_SERVER_INFO, self.server_info()))
            st["info_sent"] = True
        total_ms = (time.perf_counter() - item.t_rx) * 1000.0
        head, parts = P.build_response_v2(fid, w, h, infer_ms, st["last_map_ms"], total_ms, blocks)
        payload_len = struct.unpack_from("<I", head, 28)[0]
        try:
            send_parts(conn, [head] + parts)
        except socket.timeout:
            self.log(f"[seg] streaming reply took longer than {self.stream_send_timeout:g} s "
                     f"(client not reading) - closing")
            return False

        # ---- everything below happens AFTER the client has its mask ----
        if self.recorder is not None:
            self.recorder.mask(ids, dict(
                frame_id=int(fid), world_time_s=float(req["world_time_s"]), t_done=time.time(),
                rx_to_done_ms=round((time.perf_counter() - item.t_rx) * 1e3, 2),
                infer_ms=round(infer_ms, 2),
                pose=(dict(location_cm=list(req["cam"]), rotation_deg=list(req["rot"]))
                      if req["pose_valid"] else None),
                fov_h_deg=float(req["fov_h_deg"]), reset_gen=self.reset_gen,
                class_frac=[round(float(v), 4) for v in frac], backend="pc", streamed=True))
        if runner is not None and req["pose_valid"]:
            item_map = (self.health_ids(ids), dict(location_cm=req["cam"], rotation_deg=req["rot"]),
                        float(req["fov_h_deg"]), fid)
            if worker is not None:
                worker.post(item_map, item.want_minimap)
            else:
                st["minimap_wanted"] = st["minimap_wanted"] or item.want_minimap
                d_metrics, d_minimap, st["last_map_ms"], d_err = self.fold(
                    *item_map, want_minimap=st["minimap_wanted"])
                if d_metrics is not None:
                    st["cached_metrics"] = d_metrics
                if d_minimap is not None:
                    st["cached_minimap"] = d_minimap
                    st["minimap_wanted"] = False
                if d_err is not None:
                    st["map_error"] = d_err
        self.stats.add(infer_ms, total_ms, P.REQ_V2_SIZE + req["payload_len"],
                       P.RESP_V2_SIZE + payload_len, f"{w}x{h}",
                       map_ms=(st["last_map_ms"] if runner is not None else None))
        inst = 1000.0 / max(total_ms, 1e-3)
        self.fps = inst if self.fps <= 0 else 0.9 * self.fps + 0.1 * inst
        return True

    # ------------------------------------------------------------------ lifecycle
    def bind(self):
        ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        ls.bind((self.host, self.port))
        ls.listen(4)
        self.listener = ls
        self.port = ls.getsockname()[1]
        return self.port

    def _acceptor(self):
        while not self.stop_event.is_set():
            try:
                conn, addr = self.listener.accept()
            except OSError:
                return
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.q.put((conn, addr))

    def _autosave(self):
        while not self.stop_event.wait(self.map_save_every):
            try:
                self.runner.save_artifacts(self.map_log, extra=dict(reason="autosave"))
                self.log(f"[map] autosaved ({self.runner.hm.frames} frames)")
            except Exception as exc:
                self.log(f"[map] autosave FAILED: {exc}")

    def _write_ready_file(self):
        """`--ready-file`: written at READY (pid, host, port); deleting it stops the server cleanly
        (map saved), which is how tools/run_demo.bat waits for and shuts down the server."""
        os.makedirs(os.path.dirname(os.path.abspath(self.ready_file)) or ".", exist_ok=True)
        with open(self.ready_file, "w", encoding="utf-8") as fh:
            json.dump(dict(pid=os.getpid(), host=self.host, port=self.port), fh)
        t = threading.Thread(target=self._watch_ready_file, daemon=True)
        t.start()
        self._threads.append(t)

    def _watch_ready_file(self):
        while not self.stop_event.wait(0.5):
            if not os.path.exists(self.ready_file):
                self.log(f"[seg] ready file {self.ready_file} removed - shutting down")
                self.stop()
                return

    def _newest(self, first):
        """Keep only the most recent queued connection (a reconnecting client queues several)."""
        conn, addr = first
        while True:
            try:
                nxt = self.q.get_nowait()
            except queue.Empty:
                return conn, addr
            self.log(f"[seg] superseding queued connection from {addr[0]}:{addr[1]}")
            try:
                conn.close()
            except OSError:
                pass
            conn, addr = nxt

    def _save_map(self, reason):
        if self.runner is not None and self.map_log and self.runner.hm.frames > 0:
            try:
                paths = self.runner.save_artifacts(self.map_log, extra=dict(reason=reason))
                self.log(f"[map] saved ({reason}, {self.runner.hm.frames} frames) -> {paths['state']}")
            except Exception as exc:
                self.log(f"[map] save FAILED ({reason}): {exc}")

    def start_threads(self):
        if self.listener is None:
            self.bind()
        cuda = bool(getattr(self.backend, "is_cuda", False))
        for target, args in ((status_thread, (self.stats, self.stop_event, self.log_json, cuda,
                                              1.0, self.quiet)),
                             (self._acceptor, ())):
            t = threading.Thread(target=target, args=args, daemon=True)
            t.start()
            self._threads.append(t)
        if self.runner is not None and self.map_log and self.map_save_every > 0:
            os.makedirs(self.map_log, exist_ok=True)
            t = threading.Thread(target=self._autosave, daemon=True)
            t.start()
            self._threads.append(t)

    def serve_forever(self):
        """Accept loop; returns when `stop()` is called. Saves the map on disconnect/exit."""
        self.start_threads()
        self.log(f"READY on {self.host}:{self.port}")
        if self.ready_file:
            self._write_ready_file()
        # a waiting connection, or shutdown, pre-empts the current client at a frame boundary
        pending = lambda: not self.q.empty() or self.stop_event.is_set()   # noqa: E731
        try:
            while not self.stop_event.is_set():
                try:
                    first = self.q.get(timeout=0.25)
                except queue.Empty:
                    continue
                conn, addr = self._newest(first)
                self.serve_client(conn, addr, pending)
                self._save_map("client_disconnect")
        finally:
            self.stop()
            self._save_map("shutdown")
            if self.recorder is not None:
                self.recorder.close()            # flush the session before the ready file goes
            if self.ready_file:
                try:
                    os.remove(self.ready_file)
                except OSError:
                    pass

    def stop(self):
        self.stop_event.set()
        if self.listener is not None:
            try:
                self.listener.close()
            except OSError:
                pass


# --------------------------------------------------------------------------- priority
def set_process_priority(level="high"):
    """Windows: raise this process's GPU scheduling priority class (WDDM time-slices the GPU
    between the server and Unreal), its CPU priority class, and opt it out of EcoQoS power
    throttling (Windows 11 runs a background console process on efficiency cores/clocks).
    The cross-process lever for a dev PC that renders and detects on one GPU; on the real
    system the KV260 runs detection, so none of this applies there. Returns a log string.
    """
    if os.name != "nt" or level == "normal":
        return "unchanged"
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    proc = k32.GetCurrentProcess()
    out = []
    # GPU: D3DKMT_SCHEDULINGPRIORITYCLASS_ABOVE_NORMAL = 3, _HIGH = 4 (REALTIME needs admin)
    try:
        gdi = ctypes.WinDLL("gdi32")
        fn = gdi.D3DKMTSetProcessSchedulingPriorityClass
        fn.argtypes, fn.restype = [wintypes.HANDLE, ctypes.c_int], ctypes.c_long
        st = fn(proc, 4 if level == "high" else 3)
        out.append(f"gpu {level}" if st == 0 else f"gpu FAILED (0x{st & 0xffffffff:08x})")
    except (OSError, AttributeError) as exc:
        out.append(f"gpu n/a ({exc})")
    # CPU: HIGH_PRIORITY_CLASS 0x80, ABOVE_NORMAL_PRIORITY_CLASS 0x8000
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    ok = k32.SetPriorityClass(proc, 0x80 if level == "high" else 0x8000)
    out.append(f"cpu {level}" if ok else "cpu FAILED")
    # EcoQoS off: PROCESS_POWER_THROTTLING_STATE{Version 1, ControlMask EXECUTION_SPEED, StateMask 0}
    try:
        class PPTS(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                        ("StateMask", wintypes.ULONG)]
        st = PPTS(1, 0x1, 0x0)
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                              wintypes.DWORD]
        ok = k32.SetProcessInformation(proc, 4, ctypes.byref(st), ctypes.sizeof(st))  # ProcessPowerThrottling
        out.append("ecoqos off" if ok else "ecoqos FAILED")
    except (OSError, AttributeError):
        out.append("ecoqos n/a")
    return ", ".join(out)


# --------------------------------------------------------------------------- setup
def parse_res_list(spec):
    shapes = []
    for tok in (spec or "").split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        try:
            ww, hh = tok.split("x")
            shapes.append((int(ww), int(hh)))
        except ValueError:
            print(f"[seg] ignoring bad --warmup-res entry {tok!r}", flush=True)
    return shapes


def build_map_runner(dem=None, gt=None, no_map=False, no_gt=False, map_range=None,
                     reliable_only=False, subsample=4, min_obs=None, min_votes=None,
                     minimap_px=512, minimap_hz=5.0):
    """The health map from a DEM (+ optional GT), or None. Never fatal."""
    if no_map:
        print("[map] disabled (--no-map): CSG2 clients get blocks 1-3 only", flush=True)
        return None
    from .healthmap import MapRunner, engine as E
    dem = str(dem or config.DEFAULT_DEM)
    if not os.path.isfile(dem):
        print(f"[map] DISABLED - DEM not found: {dem} (pass --dem or --no-map)", flush=True)
        return None
    gt_path = None
    if not no_gt:
        gt_path = str(gt or config.DEFAULT_GT)
        if not os.path.isfile(gt_path):
            if gt:
                print(f"[map] ground truth not found: {gt_path} - continuing without it", flush=True)
            gt_path = None
    t0 = time.perf_counter()
    try:
        runner = MapRunner(
            dem=dem, gt=gt_path,
            max_range_m=map_range if map_range else (E.RELIABLE_RANGE_M if reliable_only
                                                     else E.DEFAULT_MAX_RANGE_M),
            subsample=subsample, minimap_px=minimap_px, reliable_only=reliable_only,
            # 5 % slack: a client asking at exactly the cap would lose every other request
            minimap_min_interval_s=0.95 / max(minimap_hz, 0.01),
            min_obs=E.DEFAULT_MIN_OBS if min_obs is None else min_obs,
            min_votes=E.DEFAULT_MIN_VOTES if min_votes is None else min_votes)
    except Exception as exc:
        print(f"[map] DISABLED - could not build the map: {exc}", flush=True)
        return None
    g = runner.grid_info
    print(f"[map] DEM {dem}: {g['nx']}x{g['ny']} @ {g['cell_cm']:g} cm, origin {g['origin_cm']}, "
          f"{g['reef_cells']} reef cells (loaded in {(time.perf_counter()-t0)*1000:.0f} ms)", flush=True)
    print(f"[map] range {runner.hm.max_range_m:g} m, subsample {runner.subsample}, min_obs "
          f"{runner.min_obs}, min_votes {runner.min_votes:g}, minimap {runner.minimap_px} px "
          f"<= {minimap_hz:g} Hz, ground truth: {gt_path or 'none'}", flush=True)
    return runner


def make_parser():
    ap = argparse.ArgumentParser(prog="reefwatch_runtime",
                                 description="ReefWatch detection server (CSEG v1 / CSG2 v2).")
    ap.add_argument("--host", default=config.DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=config.DEFAULT_PORT)
    ap.add_argument("--ckpt", default=str(config.DEFAULT_CKPT),
                    help="segmentation checkpoint (default: the 7-class milestone R34-DAPPM; "
                         "env REEFWATCH_CKPT)")
    ap.add_argument("--device", default=None, help="cuda | cuda:0 | cpu (default: cuda if available)")
    ap.add_argument("--precision", choices=["auto", "fp16", "fp32"], default="auto",
                    help="auto = fp16 autocast only if >= 99.5%% of argmax pixels agree with fp32 "
                         "on the bundled test frame (CUDA only)")
    ap.add_argument("--pad-multiple", type=int, default=None,
                    help="pad input sides to a multiple of this (default: the model's own; 256 "
                         "for DAPPM, 32 for plain FPN). Raised to the model's need if smaller")
    ap.add_argument("--mask-classes", choices=["4", "native"], default="4",
                    help="7-class models: colour the mask in the 4 HUD health colours (default, "
                         "matches the Unreal HUD legend) or the 7 native label colours. A startup "
                         "default for requests without WANT_NATIVE_CLASSES; requests with it "
                         "always get the 7 colours + CLASS_FRAC_NATIVE")
    ap.add_argument("--seven-to-health", choices=["health", "readme"], default="health",
                    help="7-class collapse to LIVE/BLEACHED/DEGRADED/OTHER (health: DEAD+ROCK -> "
                         "DEGRADED; readme: ROCK -> OTHER)")
    ap.add_argument("--warmup-res", default=config.DEFAULT_WARMUP,
                    help="comma-separated WxH shapes run once before READY; MUST include the "
                         "Unreal capture size (640x360)")
    ap.add_argument("--log-json", default=None, help="append the per-second stats as JSON lines")
    ap.add_argument("--ready-file", default=None,
                    help="write this file (pid, host, port) once READY; delete it to stop the "
                         "server cleanly (used by tools/run_demo.bat)")
    ap.add_argument("--record", default=None, metavar="DIR",
                    help="record this session into DIR: every CSG2 request byte for byte "
                         "(recording.csgrec, replay_stream.py plays it to the board) and every "
                         "mask + minimap in the board's --log-frames format (pc/frames/); the "
                         "map is saved to DIR/pc/map unless --map-log. Written on a separate "
                         "thread; used by tools/play.bat")
    ap.add_argument("--server-name", default=None,
                    help="name sent in SERVER_INFO to clients that ask (the HUD's mask-source "
                         "label); default 'PC GPU' / 'PC CPU'")
    ap.add_argument("--stream-send-timeout", type=float, default=2.0,
                    help="streaming clients (STREAM_REPLIES): max seconds one reply may take to "
                         "send before the client is dropped")
    pg =ap.add_argument_group("sharing the GPU with Unreal (dev PC only; the KV260 does detection on the real system)")
    pg.add_argument("--priority", choices=["high", "above_normal", "normal"], default="high",
                    help="Windows GPU-scheduling + CPU priority class of the server process, and "
                         "EcoQoS off (default high)")
    pg.add_argument("--cudnn-benchmark", dest="cudnn_benchmark", action="store_true", default=True,
                    help="let cuDNN pick the fastest kernels for the fixed input shape (default on)")
    pg.add_argument("--no-cudnn-benchmark", dest="cudnn_benchmark", action="store_false")
    mg = ap.add_argument_group("health map (CSG2 only)")
    mg.add_argument("--dem", default=None, help=f"DEM npz (default {config.DEFAULT_DEM})")
    mg.add_argument("--gt", default=None,
                    help=f"bleached ground-truth npz, adds IoU/P/R (default {config.DEFAULT_GT})")
    mg.add_argument("--no-map", action="store_true", help="no health map; CSG2 gets blocks 1-3")
    mg.add_argument("--no-gt", action="store_true", help="load the DEM but not the ground truth")
    mg.add_argument("--map-log", default=None,
                    help="directory for healthmap_state.npz / class_map.png / minimap_final.png / "
                         "metrics.json, written every --map-save-every s, on disconnect and on exit")
    mg.add_argument("--map-save-every", type=float, default=60.0)
    mg.add_argument("--map-subsample", type=int, default=4,
                    help="pixel stride for the ray cast (4 = 160x90 rays at 640x360)")
    mg.add_argument("--map-range", type=float, default=None, help="max voting range, m (default 3.5)")
    mg.add_argument("--map-reliable-only", action="store_true",
                    help="clamp voting to 1.5 m, where bleaching calls are reliable")
    mg.add_argument("--map-min-obs", type=int, default=None, help="rays a cell needs (default 3)")
    mg.add_argument("--map-min-votes", type=float, default=None,
                    help="optional extra vote-weight gate (default 0 = off)")
    mg.add_argument("--map-async", dest="map_async", action="store_true", default=True,
                    help="fold frames into the map on a worker thread, off the request path "
                         "(default on; MAP_METRICS then lags by >= 1 frame, and a frame that "
                         "arrives while the map is busy replaces the one waiting for the map)")
    mg.add_argument("--map-sync", dest="map_async", action="store_false",
                    help="fold every frame inline after its reply (the original behaviour)")
    mg.add_argument("--minimap-px", type=int, default=512)
    mg.add_argument("--minimap-hz", type=float, default=5.0,
                    help="server-side cap on minimap renders, whatever the client asks")
    return ap


def choose_precision(backend, mode, threshold=0.995):
    """Resolve --precision; the auto gate runs on the bundled real AUV frame."""
    if not backend.is_cuda:
        return False, "cpu"
    if mode != "auto":
        return mode == "fp16", "forced"
    if not config.TEST_FRAME.is_file():
        return False, "auto: test frame missing, fp32"
    from PIL import Image
    img = np.asarray(Image.open(config.TEST_FRAME).convert("RGB"))
    backend.warmup(img.shape[1], img.shape[0])
    agree = backend.fp16_agreement(img)
    print(f"[seg] fp16 vs fp32 argmax agreement {agree:.6f} on {config.TEST_FRAME.name} "
          f"(threshold {threshold})", flush=True)
    return agree >= threshold, "auto"


def main(argv=None):
    args = make_parser().parse_args(argv)
    import torch
    print(f"[seg] process priority: {set_process_priority(args.priority)}", flush=True)
    t0 = time.perf_counter()
    backend = TorchBackend(args.ckpt, device=args.device, pad_multiple=args.pad_multiple,
                           cudnn_benchmark=args.cudnn_benchmark, stream_priority=True)
    print(f"[seg] torch {torch.__version__}, device {backend.device}"
          + (f" ({torch.cuda.get_device_name(backend.device)})" if backend.is_cuda else ""),
          flush=True)
    scheme = class_scheme(backend.num_classes, args.seven_to_health, args.mask_classes)
    print(f"[seg] checkpoint {args.ckpt} loaded in {(time.perf_counter()-t0)*1000:.0f} ms "
          f"{backend.ckpt_meta} {scheme.meta}, pad multiple {backend.pad_multiple}", flush=True)
    backend.fp16, why = choose_precision(backend, args.precision)
    print(f"[seg] precision: {'fp16 autocast' if backend.fp16 else 'fp32'} ({why}), cudnn benchmark "
          f"{'on' if backend.cudnn_benchmark else 'off'}, high-priority CUDA stream "
          f"{'on' if backend.stream is not None else 'off'}", flush=True)

    shapes = parse_res_list(args.warmup_res)
    for ww, hh in shapes:
        t = time.perf_counter()
        backend._warmed.discard((ww, hh))            # re-warm in the chosen precision
        backend.warmup(ww, hh)
        print(f"[seg] warmed {ww}x{hh} in {(time.perf_counter()-t)*1000:.0f} ms", flush=True)
    if backend.is_cuda:
        free, total = torch.cuda.mem_get_info()
        print(f"[seg] VRAM reserved {torch.cuda.memory_reserved()/2**20:.0f} MiB, GPU free "
              f"{free/2**20:.0f} of {total/2**20:.0f} MiB", flush=True)

    runner = build_map_runner(args.dem, args.gt, args.no_map, args.no_gt, args.map_range,
                              args.map_reliable_only, args.map_subsample, args.map_min_obs,
                              args.map_min_votes, args.minimap_px, args.minimap_hz)
    recorder = None
    if args.record:
        from .session import SessionRecorder
        if not args.map_log:
            args.map_log = os.path.join(args.record, "pc", "map")
        recorder = SessionRecorder(args.record, info=dict(
            source="pc", ckpt=args.ckpt, model=backend.ckpt_meta, scheme=scheme.meta,
            fp16=backend.fp16, pad_multiple=backend.pad_multiple, host=args.host, port=args.port,
            map=runner is not None, map_log=args.map_log,
            map_async=args.map_async, argv=list(argv) if argv is not None else sys.argv[1:])).start()
        print(f"[record] recording the session into {os.path.abspath(args.record)} "
              f"(created at the first frame)", flush=True)
    server = Server(backend, scheme, runner, args.host, args.port, map_log=args.map_log,
                    map_save_every=args.map_save_every, log_json=args.log_json,
                    ready_file=args.ready_file, map_async=args.map_async, recorder=recorder,
                    stream_send_timeout=args.stream_send_timeout, server_name=args.server_name)
    server.bind()

    def _signal(signum, _frame):
        print(f"\n[seg] signal {signum} - shutting down", flush=True)
        server.stop()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        s = getattr(signal, name, None)
        if s is not None:
            try:
                signal.signal(s, _signal)
            except (ValueError, OSError):
                pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[seg] shutting down", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
