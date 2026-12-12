"""Extract the checkpoint-video clips to JPEG frames and write the manifest Unreal reads.

    py -3 tools/prepare_checkpoint_clips.py            (only clips whose frames are missing)
    py -3 tools/prepare_checkpoint_clips.py --force    (re-extract everything)

Inputs:  data/checkpoint_clips/videos/<clip>.mp4 and the score files next to them
         (scores_15s.json, scores_pilot.json: location, verdict, pinned test photos).
Outputs: data/checkpoint_clips/frames/<clip>/0001.jpg ...  long side 640 px, aspect kept,
         JPEG q ~95, every source frame (24 fps, nothing dropped or duplicated);
         data/checkpoint_clips/manifest.json.

The simulator plays the frames at the clip's own fps during a survey checkpoint and sends each
one to the detection server like a camera frame, at this size (640x480, 640x640 for norfolk),
so the frames are prepared once here instead of decoding H.264 inside Unreal. Standard library
plus ffmpeg / ffprobe on PATH.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "checkpoint_clips"
LONG_SIDE = 640

#: the order checkpoints cycle through when -checkpointclips= is not given: the five 15 s
#: two-half clips, then the four 10 s Kling pilot clips
DEFAULT_PLAYLIST = ["k15_kenya", "k15_red_sea", "k15_chagos", "k15_norfolk", "k15_la_paz",
                    "k_ken_2f", "k_ken_3f", "k_ken_3f_min", "k_red_3f"]
#: kept on disk and in the manifest but never in the default playlist
EXCLUDED = {"s_ken_3f": "Seedance 2.5: keyframe order wrong (the middle photo lands on the last "
                        "frame, the end photo never appears)"}


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def probe(video: Path) -> dict:
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
               "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
               "-of", "json", str(video)])
    s = json.loads(out)["streams"][0]
    num, den = (int(v) for v in s["r_frame_rate"].split("/"))
    return dict(width=int(s["width"]), height=int(s["height"]), fps=num / den,
                frames=int(s.get("nb_read_frames") or 0))


def out_size(w: int, h: int) -> tuple[int, int]:
    """Long side LONG_SIDE, the other side rounded to an even number (H.264-style sources are
    even; 1660x1244 -> 640x480, 1440x1440 -> 640x640, 1112x834 -> 640x480)."""
    s = LONG_SIDE / max(w, h)
    return max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)


def load_scores() -> dict:
    scores = {}
    for name in ("scores_15s.json", "scores_pilot.json"):
        p = CLIPS / name
        if p.is_file():
            scores.update(json.loads(p.read_text(encoding="utf-8")))
    return scores


def pinned_photos(entry: dict, name: str = "") -> list[dict]:
    """Keys a/b/c = the start / middle / end Baseline test photo the clip was generated from,
    with the clip frame that matches it (status pinned / unmatched / not_requested). `gt`: the
    photo's labels in frame coordinates, if tools/prepare_checkpoint_gt.py has written them."""
    out = []
    for key in ("a", "b", "c"):
        k = (entry.get("keys") or {}).get(key)
        if not k:
            continue
        p = dict(key=key, image_id=str(k.get("iid", "")), frame=int(k.get("frame", 0)),
                 t=float(k.get("t", 0.0)), status=k.get("status", ""), ncc=k.get("ncc"))
        gt = f"gt/{name}_f{p['frame']}.png"
        if name and p["status"] == "pinned" and (CLIPS / gt).is_file():
            p["gt"] = gt
        out.append(p)
    return out


def extract(video: Path, dst: Path, w: int, h: int) -> int:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    # -fps_mode passthrough: one JPEG per decoded frame (no rate conversion); q:v 2 ~ quality 95
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-fps_mode", "passthrough",
                    "-vf", f"scale={w}:{h}:flags=lanczos", "-q:v", "2", "-start_number", "1",
                    str(dst / "%04d.jpg")], check=True)
    return len(list(dst.glob("*.jpg")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true", help="re-extract clips that already have frames")
    args = ap.parse_args(argv)
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"[clips] {tool} not found on PATH (winget install Gyan.FFmpeg)", file=sys.stderr)
            return 2

    scores = load_scores()
    videos = sorted((CLIPS / "videos").glob("*.mp4"))
    if not videos:
        print(f"[clips] no videos in {CLIPS / 'videos'}", file=sys.stderr)
        return 2
    names = [v.stem for v in videos]
    order = [n for n in DEFAULT_PLAYLIST if n in names] + [n for n in names if n not in DEFAULT_PLAYLIST]

    clips = []
    for name in order:
        video = CLIPS / "videos" / f"{name}.mp4"
        info = probe(video)
        w, h = out_size(info["width"], info["height"])
        dst = CLIPS / "frames" / name
        have = len(list(dst.glob("*.jpg"))) if dst.is_dir() else 0
        if args.force or have == 0 or (info["frames"] and have != info["frames"]):
            have = extract(video, dst, w, h)
            print(f"[clips] {name}: {info['width']}x{info['height']} -> {w}x{h}, {have} frames")
        else:
            print(f"[clips] {name}: {have} frames already extracted (--force to redo)")
        e = scores.get(name, {})
        clips.append(dict(
            name=name,
            video=f"videos/{name}.mp4",
            frames_dir=f"frames/{name}",
            frame_pattern="%04d.jpg",
            first_frame=1,
            fps=round(info["fps"], 6),
            frames=have,
            duration_s=round(have / info["fps"], 3),
            w=w, h=h,
            source_w=info["width"], source_h=info["height"],
            location=e.get("loc", ""),
            generator=e.get("model", ""),
            verdict=e.get("verdict", ""),
            note=EXCLUDED.get(name) or e.get("mid_note", ""),
            # 15 s clips: two pinned 8 s halves joined on the middle photo (frame 192, 8.0 s)
            join=e.get("join"),
            pinned_photos=pinned_photos(e, name),
            in_default_playlist=name in DEFAULT_PLAYLIST and name not in EXCLUDED,
        ))

    manifest = dict(
        about="Checkpoint videos for the ReefWatch survey (tools/prepare_checkpoint_clips.py; "
              "see data/checkpoint_clips/README.md). Frame i of a clip is "
              "frames_dir/<frame_pattern % (first_frame + i)>; played at fps.",
        long_side_px=LONG_SIDE,
        default_playlist=[c["name"] for c in clips if c["in_default_playlist"]],
        clips=clips,
    )
    out = CLIPS / "manifest.json"
    out.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"[clips] wrote {out} ({len(clips)} clips, default playlist "
          f"{len(manifest['default_playlist'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
