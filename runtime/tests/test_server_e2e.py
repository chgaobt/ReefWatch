"""End to end: the real milestone model behind the real server, driven by the fake Unreal client
with a real 640x360 frame from an Unreal AUV flight. Checks the reply format, the palette, the
map blocks, v1, JPEG, reconnects and a malformed client. GPU if available, else CPU (slower).
"""
import io
import os
import socket
import sys
import threading
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
sys.path.insert(0, RUNTIME)
sys.path.insert(0, os.path.join(RUNTIME, "tools"))
from reefwatch_runtime import config, protocol as P  # noqa: E402
from reefwatch_runtime.model import (HEALTH_PALETTE_RGBA, SEVEN_NAMES, SEVEN_PALETTE_RGBA,  # noqa: E402
                                     class_scheme)
from fake_client import SegClient, load_frame  # noqa: E402

POSE = ((442.1152, -9.9996, -535.1036), (-60.0, 0.0021, 0.0))    # this frame's capture pose
W, H = 640, 360


def colours(mask_bytes):
    return {tuple(c) for c in np.unique(np.frombuffer(mask_bytes, np.uint8).reshape(-1, 4), axis=0)}


def start(server):
    server.bind()
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return t


@unittest.skipUnless(config.DEFAULT_CKPT.is_file(), f"checkpoint missing: {config.DEFAULT_CKPT}")
class TestServerE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from reefwatch_runtime.backend import TorchBackend
        from reefwatch_runtime.server import Server, build_map_runner
        cls.backend = TorchBackend(config.DEFAULT_CKPT)          # fp32, model's own pad (256)
        cls.backend.warmup(W, H)
        runner = build_map_runner()
        cls.srv = Server(cls.backend, class_scheme(7, "health", "4"), runner, port=0, quiet=True)
        cls.srv_native = Server(cls.backend, class_scheme(7, "health", "native"), None, port=0,
                                quiet=True)
        # --map-async (the CLI default): the map folds on a worker thread
        cls.srv_async = Server(cls.backend, class_scheme(7, "health", "4"), build_map_runner(),
                               port=0, quiet=True, map_async=True)
        cls.threads = [start(cls.srv), start(cls.srv_native), start(cls.srv_async)]
        cls.img = load_frame(None, W, H)
        cls.rgb = cls.img.tobytes()

    @classmethod
    def tearDownClass(cls):
        for s in (cls.srv, cls.srv_native, cls.srv_async):
            s.stop()
        for t in cls.threads:
            t.join(timeout=5)

    def client(self, srv=None):
        return SegClient(port=(srv or self.srv).port, timeout=30.0)

    def test_v2_reply_format_and_palette(self):
        self.assertEqual(self.backend.pad_multiple, 256)
        c = self.client()
        try:
            r = c.request(self.rgb, W, H, v2=True)
        finally:
            c.close()
        self.assertEqual(r["problems"], [])
        self.assertEqual(set(r["blocks"]), {P.BLOCK_MASK_RGBA, P.BLOCK_CLASS_FRAC, P.BLOCK_STATS})
        cols = colours(r["mask_rgba"])
        self.assertTrue(cols <= {tuple(c) for c in HEALTH_PALETTE_RGBA}, cols)
        self.assertGreaterEqual(len(cols), 2)                     # sand, water and coral in view
        # CLASS_FRAC is exactly the share of each HUD colour in the mask
        px = np.frombuffer(r["mask_rgba"], np.uint8).reshape(-1, 4)
        for i, col in enumerate(HEALTH_PALETTE_RGBA):
            share = float(np.all(px == col, axis=1).mean())
            self.assertAlmostEqual(r["class_frac"][i], share, places=5)
        maxp, ent, pb, fps = r["stats"]
        self.assertTrue(0.0 < maxp <= 1.0 and 0.0 <= ent <= np.log(7) and 0.0 <= pb <= 1.0)
        self.assertGreater(r["infer_ms"], 0.0)
        self.assertGreaterEqual(r["total_ms"], r["infer_ms"])

    def test_v1_matches_v2(self):
        c = self.client()
        try:
            r1 = c.request(self.rgb, W, H, v2=False)
            r2 = c.request(self.rgb, W, H, v2=True)
        finally:
            c.close()
        self.assertEqual(r1["problems"], [])
        self.assertEqual(r1["payload_len"], W * H * 4 + 32)
        self.assertEqual(r1["mask_rgba"], r2["mask_rgba"])
        self.assertEqual(r1["class_frac"], r2["class_frac"])

    def test_native_seven_colour_mask(self):
        c = self.client(self.srv_native)
        try:
            r = c.request(self.rgb, W, H, v2=True)
        finally:
            c.close()
        self.assertEqual(r["problems"], [])
        cols = colours(r["mask_rgba"])
        self.assertTrue(cols <= {tuple(c) for c in SEVEN_PALETTE_RGBA}, cols)
        self.assertEqual(sum(r["class_frac"]) > 0.99, True)       # still 4 health fractions

    def test_want_native_classes_per_request(self):
        """WANT_NATIVE_CLASSES on a --mask-classes 4 server: that response is in the 7 native
        colours with CLASS_FRAC_NATIVE; the next request without it is health again."""
        c = self.client()
        try:
            r0 = c.request(self.rgb, W, H, v2=True, flags=P.FLAG_WANT_INFO)
            rn = c.request(self.rgb, W, H, v2=True, flags=P.FLAG_WANT_NATIVE_CLASSES)
            r4 = c.request(self.rgb, W, H, v2=True)
        finally:
            c.close()
        si = r0["server_info"]
        self.assertEqual(si["native_classes"]["names"], list(SEVEN_NAMES))
        self.assertEqual(len(si["health_classes"]["colors"]), 4)
        self.assertEqual(si["mask_default"], 4)
        self.assertEqual(rn["problems"], [])
        self.assertTrue(colours(rn["mask_rgba"]) <= {tuple(c) for c in SEVEN_PALETTE_RGBA})
        nat = rn["class_frac_native"]
        self.assertEqual(len(nat), 7)
        px = np.frombuffer(rn["mask_rgba"], np.uint8).reshape(-1, 4)
        for i, col in enumerate(SEVEN_PALETTE_RGBA):             # each share = its colour's share
            self.assertAlmostEqual(nat[i], float(np.all(px == col, axis=1).mean()), places=5)
        self.assertEqual(rn["class_frac"], r4["class_frac"])     # CLASS_FRAC stays health
        self.assertNotIn(P.BLOCK_CLASS_FRAC_NATIVE, r4["blocks"])
        self.assertTrue(colours(r4["mask_rgba"]) <= {tuple(c) for c in HEALTH_PALETTE_RGBA})

    def test_posed_frames_fold_into_the_map(self):
        c = self.client()
        flags = P.FLAG_POSE_VALID | P.FLAG_WANT_MINIMAP | P.FLAG_RESET_MAP
        try:
            rs = [c.request(self.rgb, W, H, v2=True, flags=flags if i == 0 else flags & ~P.FLAG_RESET_MAP,
                            cam=POSE[0], rot=POSE[1]) for i in range(4)]
        finally:
            c.close()
        self.assertTrue(all(r["problems"] == [] for r in rs))
        self.assertNotIn("map_metrics", rs[0])                   # the map lags one frame
        m = rs[-1]["map_metrics"]
        self.assertEqual(m["frames"], 3)
        self.assertEqual(m["frame_id"], rs[-2]["frame_id"])
        self.assertGreater(m["surveyed_cells"], 0)
        self.assertGreater(m["hit_rate"], 0.5)
        self.assertIn("gt", m)                                   # GT is loaded by default
        pngs = [r["minimap_png"] for r in rs if "minimap_png" in r]
        self.assertGreaterEqual(len(pngs), 1)
        from PIL import Image
        im = Image.open(io.BytesIO(pngs[0]))
        self.assertEqual((im.mode, im.size), ("RGBA", (512, 512)))

    def test_poseless_clip_frame_at_other_size_is_answered_not_folded(self):
        """A checkpoint-video frame (Unreal: no POSE_VALID, never RESET_MAP) at the clip's own
        640x480 is answered at that size and leaves the health map alone."""
        c = self.client()
        posed = P.FLAG_POSE_VALID | P.FLAG_WANT_INFO
        clip = np.ascontiguousarray(np.concatenate([self.img, self.img[:120]], axis=0)).tobytes()
        try:
            c.request(self.rgb, W, H, v2=True, flags=posed | P.FLAG_RESET_MAP, cam=POSE[0], rot=POSE[1])
            c.request(self.rgb, W, H, v2=True, flags=posed, cam=POSE[0], rot=POSE[1])
            rc = [c.request(clip, 640, 480, v2=True, flags=P.FLAG_WANT_INFO) for _ in range(3)]
            r = c.request(self.rgb, W, H, v2=True, flags=posed, cam=POSE[0], rot=POSE[1])
        finally:
            c.close()
        for x in rc:
            self.assertEqual(x["problems"], [])
            self.assertEqual((x["width"], x["height"]), (640, 480))
            self.assertEqual(len(x["mask_rgba"]), 640 * 480 * 4)
            self.assertNotIn("error", x)
            self.assertAlmostEqual(sum(x["class_frac"]), 1.0, places=4)
        self.assertEqual(r["map_metrics"]["frames"], 2)          # the two posed frames only

    def settle(self, folded):
        """The reply goes out before the frame is posted to the map worker, so wait for the
        fold count rather than just for an idle worker."""
        end = time.perf_counter() + 30.0
        while time.perf_counter() < end:
            w = self.srv_async.worker
            if w is not None and w.folded >= folded and w.wait_idle():
                return
            time.sleep(0.01)
        self.fail(f"map worker never reached {folded} folds")

    def test_async_map_folds_off_the_request_path(self):
        c = self.client(self.srv_async)
        flags = P.FLAG_POSE_VALID | P.FLAG_WANT_MINIMAP
        try:
            r0 = c.request(self.rgb, W, H, v2=True, flags=flags | P.FLAG_RESET_MAP,
                           cam=POSE[0], rot=POSE[1])
            self.assertNotIn("map_metrics", r0)                  # nothing folded yet
            for k in range(3):
                self.settle(k + 1)                               # deterministic for the test
                c.request(self.rgb, W, H, v2=True, flags=flags, cam=POSE[0], rot=POSE[1])
            self.settle(4)
            r = c.request(self.rgb, W, H, v2=True, flags=flags, cam=POSE[0], rot=POSE[1])
            self.assertEqual(r["problems"], [])
            m = r["map_metrics"]
            self.assertEqual(m["frames"], 4)                     # every frame folded once idle
            self.assertGreater(m["surveyed_cells"], 0)
            self.assertIn("gt", m)
            self.settle(5)
            # RESET_MAP is ordered: the metrics after it count only post-reset frames
            c.request(self.rgb, W, H, v2=True, flags=flags | P.FLAG_RESET_MAP,
                      cam=POSE[0], rot=POSE[1])
            self.settle(6)
            r = c.request(self.rgb, W, H, v2=True, flags=flags, cam=POSE[0], rot=POSE[1])
            self.assertEqual(r["map_metrics"]["frames"], 1)
        finally:
            c.close()

    # ---------------------------------------------------------------- streaming (STREAM_REPLIES)
    def stream(self, srv, n, flags, pace_s=0.0, settle_s=60.0):
        """Send n CSG2 frames without waiting (a reader thread collects the replies, as the
        Unreal client's receive thread does). -> list of parsed replies in arrival order."""
        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=60)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        replies, err = [], []

        def exact(k):
            buf = bytearray(k)
            mv, got = memoryview(buf), 0
            while got < k:
                r = sock.recv_into(mv[got:], k - got)
                if r == 0:
                    raise ConnectionError("closed")
                got += r
            return bytes(buf)

        def reader():
            try:
                while True:
                    head = exact(P.RESP_V2_SIZE)
                    plen = P.unpack_response_header_v2(head)["payload_len"]
                    replies.append(P.parse_response_v2(head, exact(plen)))
                    if replies[-1]["frame_id"] == n:
                        return
            except Exception as exc:                          # noqa: BLE001
                err.append(exc)

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        for fid in range(1, n + 1):
            f = flags | (P.FLAG_RESET_MAP if fid == 1 else 0)
            sock.sendall(P.pack_request_v2(fid, W, H, len(self.rgb), flags=f, cam=POSE[0],
                                           rot=POSE[1], world_time_s=fid * 0.1) + self.rgb)
            if pace_s:
                time.sleep(pace_s)
        t.join(settle_s)
        sock.close()
        self.assertEqual(err, [])
        return replies

    def test_streaming_answers_newest_frames_async_with_frame_info(self):
        flags = P.FLAG_STREAM_REPLIES | P.FLAG_POSE_VALID | P.FLAG_WANT_MINIMAP
        n = 24
        rs = self.stream(self.srv_async, n, flags)            # a burst: the server must skip
        ids = [r["frame_id"] for r in rs]
        self.assertEqual(ids, sorted(set(ids)))               # each frame once, in order
        self.assertEqual(ids[0], 1)                           # the first flagged request
        self.assertEqual(ids[-1], n)                          # the newest is always answered
        self.assertLess(len(ids), n, "a burst of 24 frames should be partly skipped")
        for r in rs:
            fi = r["frame_info"]
            self.assertTrue(fi["streamed"])
            self.assertEqual(fi["frame_id"], r["frame_id"])
            self.assertAlmostEqual(fi["world_time_s"], r["frame_id"] * 0.1, places=5)
            self.assertGreaterEqual(fi["done_ms"], fi["queue_ms"])
            self.assertEqual(len(r["mask_rgba"]), W * H * 4)
        last = rs[-1]["frame_info"]
        self.assertEqual(last["frames_rx"], n)
        self.assertEqual(last["frames_done"], len(rs))
        self.assertEqual(last["frames_done"] + last["frames_skipped"], n)
        self.assertEqual(rs[0]["server_info"]["kind"], "pc")       # once per connection
        self.assertTrue(rs[0]["server_info"]["name"].startswith("PC "))
        self.assertTrue(all("server_info" not in r for r in rs[1:]))

    def test_streaming_paced_folds_the_map_and_sends_minimaps(self):
        flags = P.FLAG_STREAM_REPLIES | P.FLAG_POSE_VALID | P.FLAG_WANT_MINIMAP
        rs = self.stream(self.srv, 12, flags, pace_s=0.25)      # map-sync server, slow camera
        self.assertEqual(rs[-1]["frame_id"], 12)
        self.assertTrue(any("map_metrics" in r for r in rs))
        self.assertTrue(any("minimap_png" in r for r in rs))
        m = [r["map_metrics"] for r in rs if "map_metrics" in r][-1]
        self.assertGreater(m["surveyed_cells"], 0)
        self.assertLessEqual(m["frames"], len(rs))            # reset on frame 1, folded once each

    def test_want_info_adds_blocks_only_on_request(self):
        c = self.client()
        try:
            plain = c.request(self.rgb, W, H, v2=True, flags=P.FLAG_WANT_MINIMAP)
            r1 = c.request(self.rgb, W, H, v2=True, flags=P.FLAG_WANT_INFO, world_time_s=3.5)
            r2 = c.request(self.rgb, W, H, v2=True, flags=P.FLAG_WANT_INFO)
        finally:
            c.close()
        self.assertEqual(set(plain["blocks"]), {P.BLOCK_MASK_RGBA, P.BLOCK_CLASS_FRAC, P.BLOCK_STATS})
        self.assertEqual(r1["frame_info"]["frame_id"], r1["frame_id"])
        self.assertFalse(r1["frame_info"]["streamed"])
        self.assertEqual(r1["frame_info"]["world_time_s"], 3.5)
        self.assertIn("server_info", r1)
        self.assertNotIn("server_info", r2)
        self.assertEqual(r2["frame_info"]["frames_rx"], 3)

    def test_jpeg_input(self):
        from PIL import Image
        bio = io.BytesIO()
        Image.fromarray(self.img).save(bio, format="JPEG", quality=95)
        c = self.client()
        try:
            r = c.request(bio.getvalue(), W, H, v2=True, fmt=P.FMT_JPEG)
        finally:
            c.close()
        self.assertEqual(r["problems"], [])

    def test_new_client_replaces_old_and_bad_client_is_dropped(self):
        a = self.client()
        self.assertEqual(a.request(self.rgb, W, H)["problems"], [])
        b = self.client()                                        # Unreal reconnecting
        try:
            self.assertEqual(b.request(self.rgb, W, H)["problems"], [])
        finally:
            b.close()
        with self.assertRaises((OSError, ConnectionError, ValueError)):
            for _ in range(3):                                   # a was closed by the server
                a.request(self.rgb, W, H)
                time.sleep(0.1)
        a.close()
        bad = socket.create_connection(("127.0.0.1", self.srv.port), timeout=10)
        try:
            bad.sendall(b"JUNK" + bytes(60))
            try:
                got = bad.recv(16)                               # dropped, no reply: EOF ...
            except ConnectionResetError:
                got = b""                                        # ... or RST (unread bytes)
            self.assertEqual(got, b"")
        finally:
            bad.close()
        c = self.client()                                        # and the server lives on
        try:
            self.assertEqual(c.request(self.rgb, W, H)["problems"], [])
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main()
