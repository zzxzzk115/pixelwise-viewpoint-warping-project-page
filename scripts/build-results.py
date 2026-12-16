"""Builds the images and scores of the static comparison from the output of
scripts/reproduce_quality_table in the public repository.

    python scripts/build-results.py <public repository>

Reads results/viewpoints.json and, for each viewpoint, results/<dir>/quality_table.json and the
images it names. Without viewpoints.json, results/ itself is one viewpoint (the quality table's,
the first Sculpture viewpoint of supplementary Table 3). Writes to src/assets/results/:
  <viewpoint>__<method>_<view>_<region>.webp   per viewpoint, method and view
  <viewpoint>__ground_truth_<region>.webp
  <viewpoint>__hole_region_<region>.webp        the shared hole region of the hole scores
  results.json                                  viewpoints, their settings and scores, and views
A viewpoint rendered with center warping as well (-Center; "center" in viewpoints.json names its
directory) also gets, with both eyes synthesized from the center view:
  <viewpoint>__center__<method>_<eye>_<view>_<region>.webp
  <viewpoint>__center__ground_truth_<eye>_<region>.webp
  <viewpoint>__center__hole_region_<eye>_<region>.webp
Regions: "crop" is a detail (the viewpoint's "crop" [x, y, width, height] in viewpoints.json, else
a centred square), "full" the whole frame scaled to at most FULL_MAX pixels on its longer side.
"""

import json
import math
import sys
from pathlib import Path

from PIL import Image

# The detail of the quality-table viewpoint: the disocclusion beside the sculpture.
QUALITY_TABLE_CROP = (1100, 800, 1200, 1200)
# Details chosen for the page where viewpoints.json gives none, by viewpoint id.
CROPS = {"sculpture-a": list(QUALITY_TABLE_CROP)}
FULL_MAX = 1280
# Views in display order: key in quality_table.json "images", label on the page.
VIEWS = [
    ("result", "After inpainting"),
    ("warped", "Before inpainting"),
    ("warped_holes", "Holes"),
    ("forward_depth", "Forward depth"),
    ("filled_depth", "Filled depth"),
    ("corrected_depth", "Corrected depth"),
    ("flip_error", "FLIP error"),
    # Not per method: the hole region on which every method's hole scores are taken, the union of
    # the pre-inpainting hole masks of the methods in "hole_region"/"methods" (paper Sec. VII).
    ("hole_region", "Scored hole region"),
]
# hole_px counts the method's own holes; hole_psnr_db, hole_ssim and hole_flip are taken on the
# shared hole region.
SCORES = ("psnr_db", "ssim", "flip", "hole_px", "hole_psnr_db", "hole_ssim", "hole_flip")
# Mesh-based warping only: the cells drawn, as a share of the cells of the 1:1 grid.
GRID_SCORES = ("grid_cells", "grid_cells_percent")


def scores_of(entry: dict) -> dict:
    return {k: entry[k] for k in SCORES + GRID_SCORES if k in entry}


def crop_box(size: tuple[int, int], crop: list[int] | None) -> tuple[int, int, int, int]:
    if crop:
        x, y, w, h = crop
        return (x, y, x + w, y + h)
    side = int(min(size) * 0.6)
    x, y = (size[0] - side) // 2, (size[1] - side) // 2
    return (x, y, x + side, y + side)


def save(image: Image.Image, stem: Path, box: tuple[int, int, int, int], quality: int = 92) -> None:
    image = image.convert("RGB")
    image.crop(box).save(f"{stem}_crop.webp", quality=quality)
    scale = max(1, math.ceil(max(image.size) / FULL_MAX))
    full = image.resize((image.width // scale, image.height // scale), Image.LANCZOS)
    full.save(f"{stem}_full.webp", quality=quality - 2)


def build_viewpoint(vp: dict, directory: Path, out: Path) -> dict:
    table = json.loads((directory / "quality_table.json").read_text(encoding="utf-8-sig"))
    gt = Image.open(directory / table["ground_truth"])
    box = crop_box(gt.size, vp.get("crop") or CROPS.get(vp["id"]))
    save(gt, out / f"{vp['id']}__ground_truth", box)
    region = table["hole_region"]
    save(Image.open(directory / region["image"]), out / f"{vp['id']}__hole_region", box)

    methods = []
    for m in table["methods"]:
        views = save_views(m["images"], directory, str(out / f"{vp['id']}__{m['key']}"), box)
        methods.append({"key": m["key"], "name": m["name"], "views": views, "scores": scores_of(m)})
    print(vp["id"], [(m["key"], len(m["views"])) for m in methods])
    settings = {**table["settings"], **vp.get("settings", {})}
    entry = {
        "id": vp["id"],
        "label": vp["label"],
        "scene": vp.get("scene", "sponza"),
        "settings": settings,
        "hole_region": {"px": region["px"], "methods": region["methods"]},
        "methods": methods,
    }
    if vp.get("center"):
        entry["center"] = build_center(vp, directory.parent / vp["center"], out, box)
    return entry


def save_views(images: dict, directory: Path, stem: str, box: tuple[int, int, int, int]) -> list[str]:
    views = []
    for key, _ in VIEWS:
        name = images.get(key)
        if not name:
            continue
        # FLIP maps are noise-like and compress poorly; a lower quality keeps them small.
        save(Image.open(directory / name), Path(f"{stem}_{key}"), box, 75 if key == "flip_error" else 92)
        views.append(key)
    return views


# Center warping: both eyes synthesized from the center view, each scored against its own directly
# rendered eye. The eyes are half an IPD either side of the viewpoint's camera, so these ground
# truths differ from the lateral ones. The crop of the lateral images is reused.
def build_center(vp: dict, directory: Path, out: Path, box: tuple[int, int, int, int]) -> dict:
    table = json.loads((directory / "quality_table.json").read_text(encoding="utf-8-sig"))
    stem = out / f"{vp['id']}__center_"
    for eye, name in table["ground_truth"].items():
        save(Image.open(directory / name), Path(f"{stem}_ground_truth_{eye}"), box)
    region = table["hole_region"]
    for eye in ("left", "right"):
        save(Image.open(directory / region[eye]["image"]), Path(f"{stem}_hole_region_{eye}"), box)
    methods = []
    for m in table["methods"]:
        eyes = {
            eye: {"views": save_views(e["images"], directory, f"{stem}_{m['key']}_{eye}", box), "scores": scores_of(e)}
            for eye, e in m["eyes"].items()
        }
        methods.append({"key": m["key"], "name": m["name"], "eyes": eyes})
    print(vp["id"], "center", [(m["key"], {e: len(v["views"]) for e, v in m["eyes"].items()}) for m in methods])
    hole_region = {"px": {eye: region[eye]["px"] for eye in ("left", "right")}, "methods": region["methods"]}
    return {"settings": table["settings"], "hole_region": hole_region, "methods": methods}


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    results = Path(sys.argv[1]) / "results"
    out = Path(__file__).resolve().parent.parent / "src" / "assets" / "results"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.webp"):
        old.unlink()

    index = results / "viewpoints.json"
    if index.exists():
        entries = json.loads(index.read_text(encoding="utf-8-sig"))
    else:
        entries = [{"id": "sculpture-t3-1", "label": "Sculpture · Table 3, view 1", "scene": "sponza", "dir": ".", "crop": list(QUALITY_TABLE_CROP)}]

    viewpoints = [build_viewpoint(vp, results / vp.get("dir", vp["id"]), out) for vp in entries]
    summary = {"views": [{"key": k, "label": l} for k, l in VIEWS], "viewpoints": viewpoints}
    (out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
