#!/usr/bin/env python
"""Stand-in for the Unreal client: speaks CSEG v1 or CSG2 v2 to the detection server.

It puts on the wire exactly what `SegNetClient.cpp` sends (raw RGB8, top-left origin; v2 adds
the capture pose, FOV, world time and the POSE_VALID / WANT_MINIMAP / RESET_MAP flags) and
checks every response the way the C++ parser does. Also the benchmark client.

    python tools/fake_client.py                                  # 1 frame, CSG2, bundled AUV frame
    python tools/fake_client.py --frames 300 --hz 10 --lawnmower # fly a survey over the DEM
    python tools/fake_client.py --seconds 20 --lawnmower --out-json bench.json   # max-rate bench
    python tools/fake_client.py --v1 --save-mask mask.png        # CSEG v1, write the mask
    python tools/fake_client.py --jpeg                           # fmt 1 (JPEG) instead of RGB8
"""
from __future__ import annotations

import argparse
import io
import json
import os
import socket
import statistics
import sys
import time

import numpy as np

_RUNTIME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _RUNTIME not in sys.path:
    sys.path.insert(0, _RUNTIME)
from reefwatch_runtime import config, protocol as P  # noqa: E402


class SegClient:
    """One TCP connection; `request()` sends a frame and returns the decoded response dict."""

    def __init__(self, host=config.DEFAULT_HOST, port=config.DEFAULT_PORT, timeout=2.0):
        self.timeout = timeout
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.frame_id = 0

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass

    def _recv(self, n):
        self.sock.settimeout(self.timeout)
        buf = bytearray(n)
        mv, got = memoryview(buf), 0
        while got < n:
            k = self.sock.recv_into(mv[got:], n - got)
            if k == 0:
                raise ConnectionError(f"server closed after {got}/{n} bytes")
            got += k
        return bytes(buf)

    def request(self, payload, w, h, *, v2=True, fmt=P.FMT_RGB8, flags=0, cam=(0, 0, 0),
                rot=(0, 0, 0), fov=78.0, world_time_s=0.0):
        self.frame_id += 1
        if v2:
            head = P.pack_request_v2(self.frame_id, w, h, len(payload), fmt=fmt, flags=flags,
                                     cam=cam, rot=rot, fov_h_deg=fov, world_time_s=world_time_s)
        else:
            head = P.pack_request_v1(self.frame_id, w, h, len(payload), fmt=fmt)
        t0 = time.perf_counter()
        self.sock.sendall(head + payload)
        if v2:
            rh = self._recv(P.RESP_V2_SIZE)
            hdr = P.unpack_response_header_v2(rh)
            if hdr["magic"] != P.MAGIC_V2:
                raise ValueError(f"bad CSG2 response magic {hdr['magic']!r}")
            resp = P.parse_response_v2(rh, self._recv(hdr["payload_len"]))
        else:
            rh = self._recv(P.RESP_V1_SIZE)
            plen = P.RESP_V1.unpack_from(rh)[6]
            resp = P.parse_response_v1(rh, self._recv(plen))
            if resp["magic"] != P.MAGIC_V1:
                raise ValueError(f"bad CSEG response magic {resp['magic']!r}")
        resp["rtt_ms"] = (time.perf_counter() - t0) * 1000.0
        resp["problems"] = check_response(resp, self.frame_id, w, h, v2)
        return resp


def check_response(r, frame_id, w, h, v2):
    """The checks SegNetClient.cpp applies, plus a few semantic ones. [] = all good."""
    p = []
    if r["frame_id"] != frame_id:
        p.append(f"frame_id {r['frame_id']} != {frame_id}")
    if (r["width"], r["height"]) != (w, h):
        p.append(f"resolution {r['width']}x{r['height']} != {w}x{h}")
    if len(r.get("mask_rgba", b"")) != w * h * 4:
        p.append("MASK_RGBA missing or wrong size")
    if v2 and (P.BLOCK_CLASS_FRAC not in r["blocks"] or len(r["blocks"][P.BLOCK_CLASS_FRAC]) != 16):
        p.append("CLASS_FRAC missing or not 16 B")
    if v2 and (P.BLOCK_STATS not in r["blocks"] or len(r["blocks"][P.BLOCK_STATS]) != 16):
        p.append("STATS missing or not 16 B")
    if abs(sum(r.get("class_frac", [0])) - 1.0) > 0.02:
        p.append(f"class_frac sums to {sum(r.get('class_frac', [0])):.3f}")
    return p


def load_frame(path, width, height):
    """-> (H, W, 3) uint8. The bundled AUV frame by default; a numpy reef-ish frame if no PIL."""
    try:
        from PIL import Image
        img = Image.open(path or config.TEST_FRAME).convert("RGB")
        if img.size != (width, height):
            img = img.resize((width, height), Image.BILINEAR)
        return np.asarray(img)
    except Exception as exc:
        print(f"[client] cannot read {path or config.TEST_FRAME} ({exc}); synthetic frame",
              file=sys.stderr)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u, v = xx / max(width - 1, 1), yy / max(height - 1, 1)
    img = np.stack([30 + 40 * u, 70 + 90 * (1 - v), 110 + 90 * (1 - v)], -1)
    for cx, cy, rad, col in ((0.3, 0.6, 0.10, (40, 160, 90)), (0.62, 0.45, 0.08, (230, 230, 225)),
                             (0.8, 0.72, 0.09, (170, 70, 50))):
        img[(u - cx) ** 2 + (v - cy) ** 2 < rad ** 2] = col
    return img.clip(0, 255).astype(np.uint8)


def survey_poses(dem, n, alt_m=1.2, pitch=-60.0, spacing=150.0, step=25.0):
    from reefwatch_runtime.healthmap import engine as E, lawnmower_path
    poses = lawnmower_path(E.HealthMap(dem), alt_cm=alt_m * 100.0, spacing_cm=spacing,
                           step_cm=step, pitch_deg=pitch)
    return [(poses[i % len(poses)]["location_cm"], poses[i % len(poses)]["rotation_deg"])
            for i in range(n)]


def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=config.DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=config.DEFAULT_PORT)
    ap.add_argument("--image", default=None, help="image to send (default: the bundled AUV frame)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="bench mode: send for this long (overrides --frames)")
    ap.add_argument("--warmup-frames", type=int, default=10, help="bench mode: not counted")
    ap.add_argument("--hz", type=float, default=0.0, help="send rate; 0 = as fast as possible")
    ap.add_argument("--v1", action="store_true", help="speak CSEG v1 instead of CSG2")
    ap.add_argument("--jpeg", action="store_true", help="send fmt 1 (JPEG q85) instead of RGB8")
    ap.add_argument("--timeout", type=float, default=2.0, help="response timeout, s (client: 2 s)")
    ap.add_argument("--lawnmower", action="store_true",
                    help="CSG2 with POSE_VALID: fly a terrain-following survey over --dem")
    ap.add_argument("--dem", default=str(config.DEFAULT_DEM))
    ap.add_argument("--minimap-every", type=int, default=2,
                    help="WANT_MINIMAP every N frames (2 at 10 Hz = the client's 5 Hz)")
    ap.add_argument("--reset-first", action="store_true", help="RESET_MAP on the first frame")
    ap.add_argument("--save-mask", default=None, help="write the last mask as PNG")
    ap.add_argument("--save-minimap", default=None, help="write the last minimap PNG")
    ap.add_argument("--out-json", default=None, help="write the summary here")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    v2 = not args.v1
    w, h = args.width, args.height
    img = load_frame(args.image, w, h)
    if args.jpeg:
        from PIL import Image
        bio = io.BytesIO()
        Image.fromarray(img).save(bio, format="JPEG", quality=85)
        payload, fmt = bio.getvalue(), P.FMT_JPEG
    else:
        payload, fmt = img.tobytes(), P.FMT_RGB8
    bench = args.seconds > 0
    n_frames = 10 ** 9 if bench else args.frames
    poses = survey_poses(args.dem, 5000 if bench else args.frames) if args.lawnmower else None

    try:
        cl = SegClient(args.host, args.port, args.timeout)
    except OSError as exc:
        print(f"[client] CONNECT FAILED to {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1
    print(f"[client] connected {args.host}:{args.port} {'CSG2' if v2 else 'CSEG v1'} {w}x{h} "
          f"fmt {fmt} ({len(payload)} B/frame)" + (f", bench {args.seconds:g} s" if bench else ""))

    rtts, infers, totals, map_ms = [], [], [], []
    minimaps = metrics_seen = bad = 0
    last = last_minimap = None
    interval = 1.0 / args.hz if args.hz > 0 else 0.0
    t_start = t_bench = time.perf_counter()
    i = 0
    while i < n_frames:
        flags, cam, rot = 0, (0, 0, 0), (0, 0, 0)
        if poses is not None:
            cam, rot = poses[i % len(poses)]
            flags |= P.FLAG_POSE_VALID
        if args.minimap_every > 0 and i % args.minimap_every == 0:
            flags |= P.FLAG_WANT_MINIMAP
        if args.reset_first and i == 0:
            flags |= P.FLAG_RESET_MAP
        t0 = time.perf_counter()
        try:
            r = cl.request(payload, w, h, v2=v2, fmt=fmt, flags=flags, cam=cam, rot=rot,
                           world_time_s=t0 - t_start)
        except (OSError, ValueError, ConnectionError) as exc:
            print(f"[client] frame {i + 1}: FAILED: {exc}", file=sys.stderr)
            bad += 1
            break
        last = r
        last_minimap = r.get("minimap_png", last_minimap)
        warm = bench and i < args.warmup_frames
        if warm and i == args.warmup_frames - 1:
            t_bench = time.perf_counter()
        if not warm:
            rtts.append(r["rtt_ms"])
            infers.append(r["infer_ms"])
            totals.append(r["total_ms"])
            if "map_metrics" in r:
                metrics_seen += 1
                map_ms.append(r["map_metrics"].get("map_ms", 0.0))
            minimaps += "minimap_png" in r
        bad += bool(r["problems"])
        if "error" in r:
            print(f"[client] server ERROR block: {r['error']}")
        if not args.quiet and not bench:
            print(f"frame {r['frame_id']}: rtt {r['rtt_ms']:.2f} ms infer {r['infer_ms']:.2f} "
                  f"total {r['total_ms']:.2f} | " + " ".join(
                      f"{n}={v * 100:.1f}%" for n, v in zip(P.CLASS_NAMES, r["class_frac"]))
                  + f" | stats {[round(s, 3) for s in r['stats']]}"
                  + (f" | {r['problems']}" if r["problems"] else " | OK"))
        i += 1
        if bench and time.perf_counter() - t_bench >= args.seconds and i > args.warmup_frames:
            break
        if interval:
            time.sleep(max(0.0, interval - (time.perf_counter() - t0)))
    elapsed = time.perf_counter() - (t_bench if bench else t_start)
    cl.close()

    if not rtts:
        print("[client] no responses")
        return 1
    summary = dict(protocol="CSG2" if v2 else "CSEG", res=f"{w}x{h}", fmt=fmt,
                   frames=len(rtts), bad=bad, elapsed_s=round(elapsed, 2),
                   fps=round(len(rtts) / elapsed, 2),
                   rtt_ms_mean=round(statistics.fmean(rtts), 2),
                   rtt_ms_median=round(statistics.median(rtts), 2),
                   rtt_ms_p95=round(pct(rtts, 0.95), 2),
                   infer_ms_mean=round(statistics.fmean(infers), 2),
                   infer_ms_median=round(statistics.median(infers), 2),
                   server_total_ms_mean=round(statistics.fmean(totals), 2),
                   map_metrics_frames=metrics_seen, minimaps=minimaps,
                   map_ms_median=round(statistics.median(map_ms), 2) if map_ms else None)
    if last is not None and "map_metrics" in last:
        m = last["map_metrics"]
        summary["final_map"] = {k: m.get(k) for k in ("frames", "surveyed_area_m2",
                                                       "coverage_fraction", "bleached_area_m2",
                                                       "hit_rate", "gt")}
    print("[client] " + json.dumps(summary))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    if args.save_mask and last is not None:
        from PIL import Image
        Image.frombytes("RGBA", (w, h), last["mask_rgba"]).save(args.save_mask)
    if args.save_minimap and last_minimap is not None:
        with open(args.save_minimap, "wb") as fh:
            fh.write(last_minimap)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
