"""Builds the videos and per-frame scores of the camera-track comparison.

    python scripts/build-tracks.py <track directory>

The track directory holds, per track and method, <track>/<method>/ with the frames of a run of
the public repository's renderer along a camera track (--camera-track, --dump-sequence 1), each
kept as a frame scaled to a third (full_NNNN.jpg) and a 1:1 detail crop (crop_NNNN.jpg), and the
scores of the run (--metrics-csv metrics.csv, --flicker-csv flicker.csv), and the scores of a
second run on the per-frame union of the holes of the paper's four methods (--metrics-csv
metrics_union.csv --hole-mask union/u_####.bmp). <track>/ground_truth/ holds the frames of the
target eye rendered directly. Writes to src/assets/tracks/:
  <track>__<method>_<region>.mp4   H.264 at 60 fps, region "full" or "crop"
  tracks.json                      tracks, their settings, and per method the per-frame scores
                                   and their means over the track
Needs ffmpeg on the PATH.
"""

import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

FPS = 60
TRACKS = [
    {
        "id": "sculpture",
        "dir": "sculpture2",
        "label": "Sculpture and cypress, eye moving sideways (8 s)",
        "track": "intel_sponza_sculpture_cypress.track",
        "scene": "intel-sponza-tree",
        "description": "The eye moves 1 m to the right and back while looking at the sculpture: the cypress enters the view and passes behind the sculpture's head.",
        "crop": [650, 700, 1200, 1200],
    },
    {
        "id": "hall",
        "dir": "hall2",
        "label": "Sponza hall walk (10 s)",
        "track": "intel_sponza_hall_v2.track",
        "scene": "intel-sponza-tree",
        "description": "From the cypress down the hall, turning toward the sculpture and ending on its default viewpoint.",
        "crop": [1017, 1313, 1200, 1200],
    },
]
# Ours first, then the paper's baselines, then the adaptive grids of the mesh-based warp.
METHODS = [
    ("ours", "Ours"),
    ("mesh", "Mesh-based warping (1:1 grid)"),
    ("splat2x2", "2×2 depth splatting"),
    ("iterative", "Iterative depth (single layer)"),
    ("mesh_adaptive_4", "Mesh-based warping (depth-range adaptive grid up to 1:4)"),
    ("mesh_adaptive_16", "Mesh-based warping (depth-range adaptive grid up to 1:16)"),
    ("mesh_collinear_4", "Mesh-based warping (collinearity adaptive grid up to 1:4)"),
    ("mesh_collinear_16", "Mesh-based warping (collinearity adaptive grid up to 1:16)"),
]
SETTINGS = {"width": 3234, "height": 3826, "fov_y_deg": 70, "eye_separation_m": 0.065, "source_widening": 0.35, "warp": "left-to-right"}


def encode(frames: Path, pattern: str, out: Path, crf: int, count: int) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / pattern), "-frames:v", str(count),
         "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out)],
        check=True,
    )


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def build_method(directory: Path, frames: int, pixels: int) -> dict:
    rows = {int(r["frame"]): r for r in read_csv(directory / "metrics.csv")}
    # The same frames scored on the union of the four methods' holes: only the region columns differ.
    region = {int(r["frame"]): r for r in read_csv(directory / "metrics_union.csv")}
    flicker = {int(r["frame"]): r for r in read_csv(directory / "flicker.csv")}
    missing = [n for n in range(frames) if n not in rows]
    missing += [n for n in range(frames) if n not in region]
    if missing:
        sys.exit(f"{directory}: no scores for frames {missing[:5]}...")
    seq = [rows[n] for n in range(frames)]
    reg = [region[n] for n in range(frames)]
    # The splatting and iterative baselines resolve some depth ties by the order of their atomic
    # writes, so two runs can differ by a few hundredths of a dB in a frame.
    for a, b in zip(seq, reg):
        if abs(a["psnr"] - b["psnr"]) > 0.05:
            sys.exit(f"{directory}: frame {int(a['frame'])} differs between the two runs")
    flick = [flicker[n] for n in range(1, frames) if n in flicker]
    mean = lambda key, src=seq: statistics.fmean(r[key] for r in src)  # noqa: E731
    return {
        "mean": {
            "psnr_db": mean("psnr"),
            "ssim": mean("ssim"),
            "flip": mean("flip"),
            "hole_percent": 100 * mean("hole_px") / pixels,
            "region_percent": 100 * mean("hole_px", reg) / pixels,
            "region_psnr_db": mean("hole_psnr", reg),
            "region_ssim": mean("hole_ssim", reg),
            "flicker": mean("flicker_frame", flick),
            "flicker_hole": mean("flicker_hole", flick),
            "worst_psnr_db": min(r["psnr"] for r in seq),
        },
        # Per frame, rounded: enough for the chart.
        "series": {
            "psnr_db": [round(r["psnr"], 2) for r in seq],
            "flip": [round(r["flip"], 4) for r in seq],
            "hole_percent": [round(100 * r["hole_px"] / pixels, 2) for r in seq],
            "region_psnr_db": [round(r["hole_psnr"], 2) for r in reg],
        },
    }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    out = Path(__file__).resolve().parent.parent / "src" / "assets" / "tracks"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.mp4"):
        old.unlink()
    pixels = SETTINGS["width"] * SETTINGS["height"]
    tracks = []
    for t in TRACKS:
        # The frames scored by every method; the renderer dumps one more than it scores.
        frames = min(len(read_csv(src / t.get("dir", t["id"]) / k / "metrics.csv")) for k, _ in METHODS)
        methods = []
        for key, name in [*METHODS, ("ground_truth", "Ground truth")]:
            d = src / t.get("dir", t["id"]) / key
            n = len(list(d.glob("full_*.jpg")))
            if n < frames:
                sys.exit(f"{d}: {n} frames, {frames} scored")
            for region, crf in (("full", 24), ("crop", 23)):
                encode(d, f"{region}_%04d.jpg", out / f"{t['id']}__{key}_{region}.mp4", crf, frames)
            if key != "ground_truth":
                methods.append({"key": key, "name": name, **build_method(d, frames, pixels)})
            print(t["id"], key, flush=True)
        tracks.append({k: t[k] for k in ("id", "label", "track", "scene", "description", "crop")}
                      | {"frames": frames, "fps": FPS, "settings": SETTINGS, "methods": methods})
    (out / "tracks.json").write_text(json.dumps({"tracks": tracks}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
