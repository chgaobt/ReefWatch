"""`--record`: the server writes every CSG2 request byte for byte (.csgrec, read back with the
board's replay_stream.records) and every mask + minimap in the board's --log-frames format (read
back with the board's framelog.read_masks). A fake backend keeps it fast; the map is the real one.
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
SIM_ROOT = os.path.dirname(RUNTIME)
sys.path.insert(0, RUNTIME)
sys.path.insert(0, os.path.join(RUNTIME, "tools"))
sys.path.insert(0, os.path.join(SIM_ROOT, "board"))
sys.path.insert(0, os.path.join(SIM_ROOT, "board", "tools"))
from reefwatch_runtime import config, protocol as P  # noqa: E402
from reefwatch_runtime.backend import Backend  # noqa: E402
from reefwatch_runtime.session import SessionRecorder  # noqa: E402
from fake_client import SegClient, load_frame  # noqa: E402
from reefwatch_board.framelog import read_masks  # noqa: E402
from replay_stream import records  # noqa: E402

W, H = 640, 360
POSE = ((442.1152, -9.9996, -535.1036), (-60.0, 0.0021, 0.0))


class FakeBackend(Backend):
    """7 classes, ids = a deterministic function of the pixels (so frames differ)."""

    name = "fake"
    num_classes = 7
    bleached_idx = 0

    def predict_with_stats(self, rgb):
        ids = (rgb[..., 0].astype(np.uint16) // 37 % 7).astype(np.uint8)
        return ids, np.array([0.9, 0.3, 0.1], np.float32)


class TestSessionRecord(unittest.TestCase):
    def setUp(self):
        from reefwatch_runtime.model import class_scheme
        from reefwatch_runtime.server import Server, build_map_runner
        self.tmp = tempfile.mkdtemp(prefix="rw_session_")
        self.session = os.path.join(self.tmp, "20260101_000000")
        runner = build_map_runner() if config.DEFAULT_DEM.is_file() else None
        self.has_map = runner is not None
        self.rec = SessionRecorder(self.session, info=dict(source="test"), log=lambda m: None).start()
        self.srv = Server(FakeBackend(), class_scheme(7, "health", "4"), runner, port=0, quiet=True,
                          map_async=True, recorder=self.rec)
        self.srv.bind()
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.stop()
        self.thread.join(timeout=30)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_requests_masks_and_minimaps_are_recorded(self):
        img = load_frame(None, W, H)
        frames = [img, np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(255 - img), img]
        sent, replies = [], []
        c = SegClient(port=self.srv.port, timeout=30.0)
        try:
            for k, f in enumerate(frames):
                flags = P.FLAG_POSE_VALID | P.FLAG_WANT_MINIMAP | (P.FLAG_RESET_MAP if k < 2 else 0)
                payload = f.tobytes()
                head = P.pack_request_v2(c.frame_id + 1, W, H, len(payload), flags=flags,
                                         cam=POSE[0], rot=POSE[1], world_time_s=1.5 + k)
                sent.append(head + payload)
                replies.append(c.request(payload, W, H, v2=True, flags=flags, cam=POSE[0],
                                         rot=POSE[1], world_time_s=1.5 + k))
                time.sleep(0.25)                          # let the map worker render a minimap
            c.request(img.tobytes(), W, H, v2=False)      # CSEG v1: answered, not recorded
        finally:
            c.close()
        self.assertTrue(all(r["problems"] == [] for r in replies))
        self.srv.stop()
        self.thread.join(timeout=30)                      # serve_forever closes the recorder

        # .csgrec: byte for byte, in order, with non-decreasing arrival times from 0
        recs = list(records(os.path.join(self.session, "recording.csgrec")))
        self.assertEqual([m for _, m in recs], sent)
        ts = [t for t, _ in recs]
        self.assertEqual(ts[0], 0.0)
        self.assertEqual(ts, sorted(ts))

        # pc/frames: one mask per recorded frame, the backend's native ids, the board's meta keys
        fdir = os.path.join(self.session, "pc", "frames")
        masks = list(read_masks(os.path.join(fdir, "masks.bin")))
        self.assertEqual([fid for fid, _ in masks], [1, 2, 3, 4])
        backend = FakeBackend()
        for (fid, ids), f in zip(masks, frames):
            np.testing.assert_array_equal(ids, backend.predict_with_stats(f)[0])
        with open(os.path.join(fdir, "frames.jsonl"), encoding="utf-8") as fh:
            metas = [json.loads(line) for line in fh]
        self.assertEqual([m["frame_id"] for m in metas], [1, 2, 3, 4])
        for k, m in enumerate(metas):
            for key in ("world_time_s", "t_done", "rx_to_done_ms", "infer_ms", "pose", "fov_h_deg",
                        "reset_gen", "class_frac"):
                self.assertIn(key, m)
            self.assertAlmostEqual(m["world_time_s"], 1.5 + k, places=5)
            self.assertAlmostEqual(sum(m["class_frac"]), 1.0, places=3)
            self.assertEqual(m["class_frac"], [round(v, 4) for v in replies[k]["class_frac"]])
        self.assertEqual(metas[0]["pose"]["location_cm"], [np.float32(v).item() for v in POSE[0]])
        # RESET_MAP is sticky on the client: frames 1 and 2 carry it, one reset = generation 1
        self.assertEqual([m["reset_gen"] for m in metas], [1, 1, 1, 1])

        if self.has_map:
            with open(os.path.join(fdir, "minimaps.jsonl"), encoding="utf-8") as fh:
                mms = [json.loads(line) for line in fh]
            self.assertGreaterEqual(len(mms), 1)
            self.assertEqual(mms[0]["serial"], 1)
            for key in ("t", "frame_id", "map_ms", "frames", "coverage_fraction", "surveyed_area_m2",
                        "bleached_area_m2", "class_area_m2"):
                self.assertIn(key, mms[0])
            with open(os.path.join(fdir, "minimap", "00001.png"), "rb") as fh:
                self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n")

        with open(os.path.join(self.session, "session.json"), encoding="utf-8") as fh:
            info = json.load(fh)
        self.assertTrue(info["complete"])
        self.assertEqual(info["counts"]["requests"], 4)
        self.assertEqual(info["counts"]["masks"], 4)
        self.assertEqual(info["dropped"], dict(request=0, mask=0, minimap=0))

    def test_nothing_is_written_without_frames(self):
        self.srv.stop()
        self.thread.join(timeout=30)
        self.assertFalse(os.path.exists(self.session))


class TestRecorderQueue(unittest.TestCase):
    def test_full_queue_drops_instead_of_blocking(self):
        tmp = tempfile.mkdtemp(prefix="rw_session_q_")
        try:
            rec = SessionRecorder(os.path.join(tmp, "s"), max_queue=2, log=lambda m: None)
            # not started: nothing drains the queue, so the third put must drop, not block
            t0 = time.perf_counter()
            for k in range(5):
                rec.request(b"CSG2" + bytes(60), b"\x00" * 16, t0 + k)
            self.assertLess(time.perf_counter() - t0, 1.0)
            self.assertEqual(rec.dropped["request"], 3)
            rec.start()
            rec.close()
            recs = list(records(os.path.join(tmp, "s", "recording.csgrec")))
            self.assertEqual(len(recs), 2)
            self.assertEqual([t for t, _ in recs], [0.0, 1.0])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
