"""Colour statistics of the frames the model actually received, read from a session recording
(out/sessions/<id>/recording.csgrec, written by the detection server with --record).

Recorded frames carry no labels or depth, so only the whole-frame statistics are computed (L*, rms
contrast, p1-p99 span, sRGB R/G, R/B, linear mean chromaticity). Survey frames (pitch -60, 1.2 m) are
reef-only, so whole-frame chromaticity there is the reef chromaticity. Also prints the water look the
client reported in CSG2 flags bits 8..11 (0 = recorded before the look was reported).

    python tools/water/measure_recording.py out/sessions/<id>/recording.csgrec [--every 10] [--json out.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import struct
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import water_stats as WS  # noqa: E402

REQ_V2 = struct.Struct("<4s7I8f")
RECORD = struct.Struct("<dI")
WATER_NAMES = {0: "unreported", 1: "training", 2: "tabuhan", 3: "clear", 4: "off", 15: "other"}


def frames(path, every=1):
    with open(path, "rb") as f:
        f.read(8)
        k = 0
        while True:
            head = f.read(RECORD.size)
            if len(head) < RECORD.size:
                return
            t, n = RECORD.unpack(head)
            blob = f.read(n)
            if len(blob) < n:
                return
            k += 1
            if (k - 1) % every:
                continue
            msg = zlib.decompress(blob)
            h = REQ_V2.unpack_from(msg, 0)
            if h[0] != b"CSG2":
                continue
            w, hh, flags = h[3], h[4], h[7]
            rgb = np.frombuffer(msg, np.uint8, count=w * hh * 3, offset=REQ_V2.size).reshape(hh, w, 3)
            yield {"t": t, "frame_id": h[2], "flags": flags, "water": (flags >> 8) & 0xF,
                   "pitch": h[11], "z": h[10]}, rgb


def measure(path, every=10, max_frames=None, min_span=20.0):
    """min_span drops frames captured before the splats streamed in (flat haze, p1-p99 span ~2 LSB)."""
    rows, looks = [], collections.Counter()
    for meta, rgb in frames(path, every):
        st = WS.image_stats(rgb, np.zeros(rgb.shape[:2], bool), np.ones(rgb.shape[:2], bool))
        if st["span"] < min_span:
            continue
        st.update(meta)
        rows.append(st)
        looks[WATER_NAMES.get(meta["water"], str(meta["water"]))] += 1
        if max_frames and len(rows) >= max_frames:
            break
    return rows, looks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--min-span", type=float, default=20.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    rows, looks = measure(a.recording, a.every, min_span=a.min_span)
    s = WS.summarize(rows)
    print("%s: %d frames sampled, water look %s" % (a.recording, len(rows), dict(looks)))
    print("  " + WS.short(s))
    if a.json:
        json.dump({"recording": a.recording, "looks": dict(looks), "summary": s, "per_frame": rows},
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
