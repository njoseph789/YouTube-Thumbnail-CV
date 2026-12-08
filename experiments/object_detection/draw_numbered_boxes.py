"""Draw the fine-tuned detector's boxes, numbered, on the val and test thumbnails for the agent check (D-112).

Reads finetuned_detections.csv (run_finetuned.py). Every val and test image gets an annotated copy, including images
with no detections (the agents still look for missed objects there). Boxes are numbered 1, 2, ... per image from the
highest score down, and drawn as "<number> <label> <score>", colored by label.

Writes under --out:
    annotated/<image>.jpg    the thumbnail with the numbered boxes
    boxes.csv                image, box_id, label, score, x1, y1, x2, y2 (what the numbers mean; the verdicts refer to it)

Usage:
    python experiments/object_detection/draw_numbered_boxes.py \
        --detections <OUT_DIR>/detections/finetuned_detections.csv --images <image folder>
    python experiments/object_detection/draw_numbered_boxes.py ... --limit 20      # the 20-image pilot
"""
import argparse
import colorsys
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from draw_boxes import get_font  # noqa: E402


def label_colors(labels):
    labels = sorted(labels)
    return {l: tuple(int(v * 255) for v in colorsys.hsv_to_rgb(i / max(len(labels), 1), 0.9, 1.0))
            for i, l in enumerate(labels)}


def draw(img, boxes, colors):
    """boxes: list of dicts with box_id, label, score, x1, y1, x2, y2."""
    img = img.convert("RGB")
    d = ImageDraw.Draw(img)
    font = get_font(max(12, img.height // 45))
    width = max(2, img.height // 360)
    for b in sorted(boxes, key=lambda b: b["score"]):  # confident boxes end up on top
        color = colors[b["label"]]
        d.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=color, width=width)
        text = f'{b["box_id"]} {b["label"]} {b["score"]:.2f}'
        tb = d.textbbox((b["x1"], b["y1"]), text, font=font)
        y = b["y1"] - (tb[3] - tb[1]) - 4
        if y < 0:
            y = b["y1"]
        tb = d.textbbox((b["x1"], y), text, font=font)
        d.rectangle((tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2), fill=color)
        d.text((b["x1"], y), text, fill="black", font=font)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True, type=Path, help="finetuned_detections.csv")
    ap.add_argument("--images", required=True, type=Path, help="folder with the thumbnails (<creator>/<id>.jpg or flat)")
    ap.add_argument("--manifest", type=Path, default=HERE / "labeled_dataset" / "manifest.csv")
    ap.add_argument("--out", type=Path, default=HERE / "agent_check")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="only N images, picked at random (pilot)")
    ap.add_argument("--seed", type=int, default=0, help="for the random pick with --limit")
    args = ap.parse_args(argv)

    by_image = defaultdict(list)
    with open(args.detections, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_image[r["image"]].append({"label": r["label"], "score": float(r["score"]),
                                         **{k: float(r[k]) for k in ("x1", "y1", "x2", "y2")}})
    colors = label_colors({b["label"] for bs in by_image.values() for b in bs})

    m = pd.read_csv(args.manifest)
    rows = list(m[m.split.isin(args.splits)].sort_values("image").itertuples())
    if args.limit:
        rows = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))

    (args.out / "annotated").mkdir(parents=True, exist_ok=True)
    table, missing = [], 0
    for r in rows:
        nested = args.images / r.file
        src = nested if nested.exists() else args.images / r.image
        if not src.exists():
            missing += 1
            continue
        boxes = sorted(by_image.get(r.image, []), key=lambda b: -b["score"])
        for i, b in enumerate(boxes, 1):
            b["box_id"] = i
            table.append({"image": r.image, "box_id": i, **{k: b[k] for k in ("label", "score", "x1", "y1", "x2", "y2")}})
        draw(Image.open(src), boxes, colors).save(args.out / "annotated" / r.image, quality=92)
    pd.DataFrame(table, columns=["image", "box_id", "label", "score", "x1", "y1", "x2", "y2"]).to_csv(
        args.out / "boxes.csv", index=False)
    if missing:
        print(f"WARNING: {missing} images not found in {args.images}; skipped")
    print(f"{len(rows) - missing} images, {len(table)} boxes -> {args.out}")


if __name__ == "__main__":
    main()
