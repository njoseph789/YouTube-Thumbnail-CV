"""Make the OCR input: the fine-tuned detector's `overlayed text` boxes (val and test) with local image paths.

The local thumbnails live in `Thumbnail Images/<channel folder>/<video_id>.jpg`, but the channel folder names do
not always match the manifest's `file` column (e.g. `TheActionLab` vs `The Action Lab`), so images are found by
video id. Boxes whose image is missing locally, or whose local size differs from the size the detector saw, are
left out and counted.

Usage:
    python experiments/object_regression/prep_ocr_input.py
Then:
    python experiments/text_reading/read_overlay_text.py --detections experiments/object_regression/data/ocr_input.csv \
        --images "Thumbnail Images" --out experiments/object_regression/data/ocr
"""
from pathlib import Path

import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DETECTIONS = REPO / "experiments" / "object_detection" / "labeled_dataset" / "finetuned_detections.csv"
IMAGES = REPO / "Thumbnail Images"
OUT = HERE / "data" / "ocr_input.csv"


def main():
    det = pd.read_csv(DETECTIONS)
    det = det[det.label == "overlayed text"].copy()
    det["video_id"] = det.image.str.removesuffix(".jpg")
    local = {p.stem: p.relative_to(IMAGES).as_posix() for p in IMAGES.rglob("*.jpg")}
    det["path"] = det.video_id.map(local)
    missing = det.path.isna()

    ok = {}
    for vid, path, w, h in det[~missing].drop_duplicates("video_id")[["video_id", "path", "img_w", "img_h"]].itertuples(index=False):
        ok[vid] = Image.open(IMAGES / path).size == (w, h)
    wrong_size = det.video_id.map(ok).eq(False)

    keep = det[~missing & ~wrong_size].assign(image=lambda d: d.path).drop(columns=["path", "video_id"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    keep.to_csv(OUT, index=False)
    print(f"{len(det)} text boxes in {det.video_id.nunique()} images: "
          f"{missing.sum()} boxes with no local image, {wrong_size.sum()} with a different local size; "
          f"{len(keep)} boxes in {keep.image.nunique()} images -> {OUT}")


if __name__ == "__main__":
    main()
