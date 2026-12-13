"""Compare two recorded sessions of the same scripted autosurvey flown with different water looks:
the water look in each recording (CSG2 flags bits 8-11), the frame colour statistics, and the model's
per-frame 4-class fractions (pc/frames/frames.jsonl), paired by world time (same route, same start).

One short run per look: this shows what the model's output does on these frames, nothing about accuracy
(there is no ground truth here).

    python tools/water/compare_sessions.py out/sessions/water_ab_tabuhan out/sessions/water_ab_training
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import measure_recording as MR  # noqa: E402
import water_stats as WS  # noqa: E402

NAMES = ["LIVE", "BLEACHED", "DEGRADED", "OTHER"]


def frames_jsonl(d):
    rows = [json.loads(l) for l in open(os.path.join(d, "pc", "frames", "frames.jsonl"))]
    return {round(r["world_time_s"], 1): r for r in rows if "class_frac" in r}


def main():
    a, b = sys.argv[1], sys.argv[2]
    out = {}
    for d in (a, b):
        rows, looks = MR.measure(os.path.join(d, "recording.csgrec"), every=5)
        s = WS.summarize(rows)
        out[d] = {"looks": dict(looks), "n": len(rows), "L": s["L"]["median"], "rms": s["rms"]["median"],
                  "reef_RG": s["reef_RG"]["median"], "reef_BG": s["reef_BG"]["median"], "span": s["span"]["median"]}
        print("%s  looks %s  frames %d  L* %.1f  rms %.3f  R/G %.3f  B/G %.3f  span %.0f" % (
            os.path.basename(d), dict(looks), len(rows), out[d]["L"], out[d]["rms"], out[d]["reef_RG"], out[d]["reef_BG"], out[d]["span"]))
    fa, fb = frames_jsonl(a), frames_jsonl(b)
    # pair by world time (0.1 s bins), skipping the first 3 s (splat streaming / teleport)
    keys = sorted(k for k in set(fa) & set(fb) if k > 3.0)
    A = np.array([fa[k]["class_frac"] for k in keys]); B = np.array([fb[k]["class_frac"] for k in keys])
    res = {"paired_frames": len(keys), "mean_frac": {}, "per_class_diff": {}}
    print("paired frames (same world time): %d" % len(keys))
    for i, n in enumerate(NAMES):
        d = B[:, i] - A[:, i]
        res["mean_frac"][n] = [float(A[:, i].mean()), float(B[:, i].mean())]
        res["per_class_diff"][n] = {"mean": float(d.mean()), "sd": float(d.std()),
                                    "frames_up": int((d > 0.01).sum()), "frames_down": int((d < -0.01).sum())}
        print("  %-9s %s %.3f  ->  %s %.3f   (paired diff %+.3f, sd %.3f)" % (
            n, os.path.basename(a), A[:, i].mean(), os.path.basename(b), B[:, i].mean(), d.mean(), d.std()))
    out["class_fractions"] = res
    json.dump(out, open(os.path.join(os.path.dirname(a), "water_ab_compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
