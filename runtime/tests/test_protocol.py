"""Wire format: sizes, field offsets (as SegNetClient.cpp writes/reads them), round trips, TLV rules."""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reefwatch_runtime import protocol as P  # noqa: E402


class TestProtocol(unittest.TestCase):
    def test_sizes_match_the_cpp_client(self):
        # SegNetClient.cpp: RequestHeaderBytes = 4+5*4, ResponseHeaderBytes = 4+6*4,
        # RequestHeaderBytesV2 = 4+7*4+8*4, ResponseHeaderBytesV2 = 4+7*4
        self.assertEqual((P.REQ_V1_SIZE, P.RESP_V1_SIZE, P.REQ_V2_SIZE, P.RESP_V2_SIZE),
                         (24, 28, 64, 32))
        self.assertEqual((P.FLAG_POSE_VALID, P.FLAG_WANT_MINIMAP, P.FLAG_RESET_MAP), (1, 2, 4))
        self.assertEqual((P.BLOCK_MASK_RGBA, P.BLOCK_CLASS_FRAC, P.BLOCK_STATS,
                          P.BLOCK_MAP_METRICS, P.BLOCK_MINIMAP_PNG, P.BLOCK_ERROR),
                         (1, 2, 3, 4, 5, 6))

    def test_v2_request_round_trip_and_offsets(self):
        flags = P.FLAG_POSE_VALID | P.FLAG_RESET_MAP
        b = P.pack_request_v2(1234, 640, 360, 640 * 360 * 3, flags=flags,
                              cam=(442.125, -10.0, -535.5), rot=(-60.0, 90.5, 0.25),
                              fov_h_deg=78.0, world_time_s=154.5)
        self.assertEqual(len(b), 64)
        # the exact offsets the C++ client writes (WriteU32/WriteF32 in ExchangeFrameV2)
        self.assertEqual(b[0:4], b"CSG2")
        self.assertEqual(struct.unpack_from("<7I", b, 4), (2, 1234, 640, 360, 0, 691200, flags))
        self.assertEqual(struct.unpack_from("<f", b, 32)[0], 442.125)
        self.assertEqual(struct.unpack_from("<f", b, 44)[0], -60.0)
        self.assertEqual(struct.unpack_from("<f", b, 48)[0], 90.5)
        self.assertEqual(struct.unpack_from("<f", b, 56)[0], 78.0)
        self.assertEqual(struct.unpack_from("<f", b, 60)[0], 154.5)
        r = P.unpack_request_v2(b)
        self.assertEqual((r["frame_id"], r["width"], r["height"], r["payload_len"]),
                         (1234, 640, 360, 691200))
        self.assertEqual(r["cam"], (442.125, -10.0, -535.5))
        self.assertEqual(r["rot"], (-60.0, 90.5, 0.25))
        self.assertTrue(r["pose_valid"] and r["reset_map"] and not r["want_minimap"])

    def test_v1_request_and_response_round_trip(self):
        b = P.pack_request_v1(7, 4, 2, 24)
        self.assertEqual(len(b), 24)
        self.assertEqual(P.unpack_request_v1(b)["frame_id"], 7)
        mask = bytes(range(32))
        payload = mask + struct.pack("<4f", 0.5, 0.25, 0.125, 0.125) + struct.pack("<4f", 1, 2, 3, 4)
        head = P.pack_response_header_v1(7, 4, 2, 3.5, 4.5)
        self.assertEqual(struct.unpack_from("<I", head, 24)[0], 4 * 2 * 4 + 32)
        r = P.parse_response_v1(head, payload)
        self.assertEqual((r["frame_id"], r["mask_rgba"], r["class_frac"], r["stats"]),
                         (7, mask, [0.5, 0.25, 0.125, 0.125], [1.0, 2.0, 3.0, 4.0]))

    def test_v2_response_round_trip_skips_unknown_blocks(self):
        mask = bytes(range(16))
        blocks = [(P.BLOCK_MASK_RGBA, memoryview(mask)),
                  (P.BLOCK_CLASS_FRAC, struct.pack("<4f", 0.25, 0.25, 0.25, 0.25)),
                  (P.BLOCK_STATS, struct.pack("<4f", 0.9, 0.3, 0.1, 15.0)),
                  (99, b"from the future"),
                  (P.BLOCK_MAP_METRICS, b'{"frames":3}'),
                  (P.BLOCK_ERROR, b"oops")]
        head, parts = P.build_response_v2(5, 2, 2, 1.5, 2.5, 3.5, blocks)
        payload = b"".join(bytes(p) for p in parts)
        self.assertEqual(len(head), 32)
        self.assertEqual(struct.unpack_from("<I", head, 28)[0], len(payload))
        r = P.parse_response_v2(head, payload)
        self.assertEqual((r["frame_id"], r["width"], r["height"]), (5, 2, 2))
        self.assertAlmostEqual(r["map_ms"], 2.5)
        self.assertEqual(r["mask_rgba"], mask)
        self.assertEqual(r["class_frac"], [0.25] * 4)
        self.assertEqual(r["map_metrics"], {"frames": 3})
        self.assertEqual(r["error"], "oops")
        self.assertEqual(r["blocks"][99], b"from the future")

    def test_streaming_flags_and_info_blocks(self):
        # bits 3 and 4; bits 8..11 stay the water look (SegNetClient.cpp Flag_StreamReplies/WantInfo)
        self.assertEqual((P.FLAG_STREAM_REPLIES, P.FLAG_WANT_INFO), (8, 16))
        self.assertEqual((P.BLOCK_FRAME_INFO, P.BLOCK_SERVER_INFO), (7, 8))
        self.assertFalse(P.wants_info(P.FLAG_POSE_VALID | P.FLAG_WANT_MINIMAP | (1 << 8)))
        self.assertTrue(P.wants_info(P.FLAG_WANT_INFO))
        self.assertTrue(P.wants_info(P.FLAG_STREAM_REPLIES))
        fi = P.pack_frame_info(77, 12.5, 3.0, 40.0, 10, 8, 2, streamed=True)
        self.assertEqual(len(fi), P.FRAME_INFO_SIZE)
        self.assertEqual(P.FRAME_INFO_SIZE, 32)
        # the offsets SegNetClient.cpp reads
        self.assertEqual(struct.unpack_from("<II", fi, 0), (77, P.INFO_STREAMED))
        self.assertEqual(struct.unpack_from("<f", fi, 8)[0], 12.5)
        self.assertEqual(struct.unpack_from("<3I", fi, 20), (10, 8, 2))
        # a longer (future) FRAME_INFO still parses; the tail is ignored
        d = P.unpack_frame_info(fi + b"\x00" * 8)
        self.assertEqual((d["frame_id"], d["streamed"], d["reused"], d["frames_skipped"]),
                         (77, True, False, 2))
        with self.assertRaises(ValueError):
            P.unpack_frame_info(fi[:20])
        head, parts = P.build_response_v2(77, 1, 1, 0, 0, 0, [
            (P.BLOCK_MASK_RGBA, b"abcd"), (P.BLOCK_FRAME_INFO, fi),
            (P.BLOCK_SERVER_INFO, P.pack_server_info("KV260 DPU", "board", backend="vart"))])
        r = P.parse_response_v2(head, b"".join(bytes(p) for p in parts))
        self.assertEqual(r["frame_info"]["done_ms"], 40.0)
        self.assertEqual(r["server_info"], {"name": "KV260 DPU", "kind": "board", "backend": "vart"})

    def test_native_classes_flag_and_block(self):
        # bit 5 / block 9 (SegNetClient.cpp Flag_WantNativeClasses / Block_ClassFracNative)
        self.assertEqual((P.FLAG_WANT_NATIVE_CLASSES, P.BLOCK_CLASS_FRAC_NATIVE), (32, 9))
        self.assertFalse(P.wants_native(P.FLAG_WANT_INFO | P.FLAG_STREAM_REPLIES | (15 << 8)))
        self.assertTrue(P.wants_native(P.FLAG_WANT_NATIVE_CLASSES))
        fr = [0.5, 0.25, 0.125, 0.0625, 0.0625, 0.0, 0.0]
        b = P.pack_class_frac_native(fr)
        self.assertEqual(len(b), 4 + 7 * 4)
        self.assertEqual(struct.unpack_from("<I", b, 0)[0], 7)
        head, parts = P.build_response_v2(5, 1, 1, 0, 0, 0, [
            (P.BLOCK_MASK_RGBA, b"abcd"), (P.BLOCK_CLASS_FRAC, struct.pack("<4f", 1, 0, 0, 0)),
            (P.BLOCK_CLASS_FRAC_NATIVE, b)])
        r = P.parse_response_v2(head, b"".join(bytes(p) for p in parts))
        self.assertEqual(r["class_frac_native"], fr)
        self.assertEqual(r["class_frac"], [1.0, 0.0, 0.0, 0.0])
        for bad in (b"", b[:-1], struct.pack("<I", 0), struct.pack("<If", 2, 1.0)):
            with self.assertRaises(ValueError):
                P.unpack_class_frac_native(bad)
        t = P.class_table(["A", "B"], [(244, 236, 117, 255), (0, 200, 80)])
        self.assertEqual(t, {"names": ["A", "B"], "colors": ["#f4ec75", "#00c850"]})

    def test_truncated_tlv_raises(self):
        head, parts = P.build_response_v2(1, 1, 1, 0, 0, 0, [(P.BLOCK_MASK_RGBA, b"abcd")])
        payload = b"".join(bytes(p) for p in parts)
        with self.assertRaises(ValueError):
            P.parse_response_v2(head, payload[:-1])
        with self.assertRaises(ValueError):
            P.parse_response_v2(head, payload + b"\x01\x00")


if __name__ == "__main__":
    unittest.main()
