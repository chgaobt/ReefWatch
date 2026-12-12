"""Session recording (`--record DIR`): everything the PC run saw and produced, for a later replay
of the same frames on the KV260 and a frame-by-frame comparison (board/tools/make_compare_video.py).

    DIR/recording.csgrec     every CSG2 request Unreal sent, byte for byte, with its arrival time,
                             in board/tools/record_stream.py's format (replay_stream.py plays it):
                             b"CSGREC01", then per message <d t_s> <I blob_len> zlib(header + payload)
                             (t_s = seconds since the first message, zlib level 0 = stored)
    DIR/pc/frames/           the PC model's output, in the board's `--log-frames` format
                             (board/reefwatch_board/framelog.py), so both sides read the same way:
        masks.bin            b"RWMASK01", then per frame <I frame_id> <H h> <H w> <I len> zlib(ids)
                             (the model's own class ids, before the 7 -> 4 health collapse)
        frames.jsonl         one line per frame: frame_id, sim time, receive -> done ms, infer ms,
                             pose, fov, reset generation, class fractions
        minimaps.jsonl       one line per minimap the map rendered (serial, time, frame_id, metrics)
        minimap/NNNNN.png
    DIR/session.json         what produced it (model, scheme, server options) and the counts

All writing happens on one thread behind a bounded queue, like framelog.py: the request loop only
copies the request bytes it already holds and enqueues them. If the disk cannot keep up an entry
is dropped and counted (`dropped`), the server never waits. Files are created on the first frame,
so a session nobody played leaves no folder behind. Standard library + numpy only.
"""
from __future__ import annotations

import json
import os
import queue
import struct
import threading
import time
import zlib

import numpy as np

# = board/tools/record_stream.py (the .csgrec "bag")
REC_MAGIC = b"CSGREC01"
REC_RECORD = struct.Struct("<dI")
# = board/reefwatch_board/framelog.py
MASK_MAGIC = b"RWMASK01"
MASK_RECORD = struct.Struct("<IHHI")


class SessionRecorder:
    def __init__(self, session_dir, info=None, max_queue=96, rec_level=0, mask_level=1, log=print):
        self.dir = os.path.abspath(session_dir)
        self.frames_dir = os.path.join(self.dir, "pc", "frames")
        self.info = dict(info or {})
        self.rec_level, self.mask_level = int(rec_level), int(mask_level)
        self.log = log
        self.q = queue.Queue(maxsize=max_queue)
        self.t0 = None                       # perf_counter of the first recorded message
        self.closed = False
        self.thread = None
        self.dropped = dict(request=0, mask=0, minimap=0)
        self.counts = dict(requests=0, request_bytes=0, masks=0, minimaps=0)
        self.started = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name="session-recorder")
        self.thread.start()
        return self

    # ------------------------------------------------------------------ producers (any thread)
    def _put(self, kind, item):
        if self.closed:
            return
        try:
            self.q.put_nowait(item)
        except queue.Full:
            self.dropped[kind] += 1

    def request(self, header, payload, t_rx):
        """One CSG2 request as it arrived: header bytes + payload (copied here, because the
        server's receive buffer is reused for the next frame), `t_rx` = perf_counter on arrival."""
        if self.closed:
            return
        if self.t0 is None:
            self.t0 = t_rx
        self._put("request", ("request", t_rx - self.t0, bytes(header) + bytes(payload)))

    def mask(self, ids, meta):
        self._put("mask", ("mask", np.ascontiguousarray(ids, np.uint8), meta))

    def minimap(self, png, meta):
        self._put("minimap", ("minimap", png, meta))

    # ------------------------------------------------------------------ writer thread
    def _open(self):
        os.makedirs(os.path.join(self.frames_dir, "minimap"), exist_ok=True)
        self.started = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._write_info()
        fr = open(os.path.join(self.dir, "recording.csgrec"), "wb")
        fr.write(REC_MAGIC)
        fm = open(os.path.join(self.frames_dir, "masks.bin"), "wb")
        fm.write(MASK_MAGIC)
        fj = open(os.path.join(self.frames_dir, "frames.jsonl"), "w", encoding="utf-8")
        fmm = open(os.path.join(self.frames_dir, "minimaps.jsonl"), "w", encoding="utf-8")
        self.log(f"[record] session -> {self.dir}")
        return fr, fm, fj, fmm

    def _write_info(self, final=False):
        doc = dict(self.info, started=self.started, recording="recording.csgrec",
                   pc_frames="pc/frames", counts=self.counts, dropped=self.dropped,
                   complete=bool(final))
        if final:
            doc["closed"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(os.path.join(self.dir, "session.json"), "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, default=str)

    def _run(self):
        files = None
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                try:
                    if files is None:
                        files = self._open()
                    fr, fm, fj, fmm = files
                    kind = item[0]
                    if kind == "request":
                        _, t, msg = item
                        blob = zlib.compress(msg, self.rec_level)
                        fr.write(REC_RECORD.pack(t, len(blob)))
                        fr.write(blob)
                        self.counts["requests"] += 1
                        self.counts["request_bytes"] += len(msg)
                    elif kind == "mask":
                        _, ids, meta = item
                        blob = zlib.compress(ids.tobytes(), self.mask_level)
                        h, w = ids.shape
                        fm.write(MASK_RECORD.pack(int(meta["frame_id"]), h, w, len(blob)))
                        fm.write(blob)
                        fj.write(json.dumps(meta) + "\n")
                        self.counts["masks"] += 1
                    else:
                        _, png, meta = item
                        self.counts["minimaps"] += 1
                        meta = dict(meta, serial=self.counts["minimaps"])
                        with open(os.path.join(self.frames_dir, "minimap",
                                               f"{self.counts['minimaps']:05d}.png"), "wb") as f:
                            f.write(png)
                        fmm.write(json.dumps(meta) + "\n")
                except Exception as exc:                        # never take the server down
                    self.log(f"[record] write FAILED: {type(exc).__name__}: {exc}")
        finally:
            if files is not None:
                for f in files:
                    try:
                        f.close()
                    except OSError:
                        pass
                try:
                    self._write_info(final=True)
                except OSError as exc:
                    self.log(f"[record] session.json FAILED: {exc}")

    def close(self, timeout=60.0):
        """Flush everything queued, close the files, write the final session.json."""
        if self.thread is None or self.closed:
            return
        self.closed = True
        self.q.put(None)                                        # blocking: drain what is queued
        self.thread.join(timeout)
        if self.started is not None:
            c, d = self.counts, self.dropped
            self.log(f"[record] {c['requests']} frames ({c['request_bytes'] / 1e6:.0f} MB), "
                     f"{c['masks']} masks, {c['minimaps']} minimaps, dropped {d} -> {self.dir}")
