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


def _overlap(a, b):
    """Overlap area of two (x1, y1, x2, y2) rectangles."""
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _candidates(b, w, h, gap):
    """Tag positions (top-left corner) for a w x h tag: the box corners first, then down the box's left edge."""
    x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
    out = [(x1, y1 - h - gap), (x2 - w, y1 - h - gap), (x1 + gap, y1 + gap), (x2 - w - gap, y1 + gap),
           (x1, y2 + gap), (x2 - w, y2 + gap), (x1 + gap, y2 - h - gap), (x2 - w - gap, y2 - h - gap)]
    k = 1
    while y1 + k * (h + gap) < y2 - h:
        out += [(x1 + gap, y1 + k * (h + gap)), (x2 - w - gap, y1 + k * (h + gap))]
        k += 1
    return out


def place_tags(d, boxes, font, size):
    """Tag position for every box so that no two tags overlap and every tag is inside the image.

    Boxes are handled from the highest score down (so they get the best spots). A tag is "n label score"; if no
    free spot is found it is shortened to just the number (the agent has the box list as text), and if even that
    does not fit, the position with the least overlap is used. Returns ({box_id: (x, y, text)}, number_of_overlaps).
    """
    gap = 2
    placed, tags, overlaps = [], {}, 0
    for b in sorted(boxes, key=lambda b: -b["score"]):
        full = f'{b["box_id"]} {b["label"]} {b["score"]:.2f}'
        best = None
        for text in (full, str(b["box_id"])):
            l, t, r, bt = d.textbbox((0, 0), text, font=font)
            w, h = r - l + 2 * gap, bt - t + 2 * gap
            for x, y in _candidates(b, w, h, gap):
                x, y = max(0, min(x, size[0] - w)), max(0, min(y, size[1] - h))
                rect = (x, y, x + w, y + h)
                cost = sum(_overlap(rect, q) for q in placed)
                if best is None or cost < best[0]:
                    best = (cost, rect, text, (l, t))
                if cost == 0:
                    break
            if best[0] == 0:
                break
        cost, rect, text, (l, t) = best
        overlaps += cost > 0
        placed.append(rect)
        tags[b["box_id"]] = (rect, text, (l, t))
    return tags, overlaps


def draw(img, boxes, colors):
    """boxes: list of dicts with box_id, label, score, x1, y1, x2, y2. Returns (image, tags that still overlap)."""
    img = img.convert("RGB")
    d = ImageDraw.Draw(img)
    font = get_font(max(12, img.height // 45))
    width = max(2, img.height // 360)
    for b in sorted(boxes, key=lambda b: b["score"]):  # confident boxes end up on top
        d.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=colors[b["label"]], width=width)
    tags, overlaps = place_tags(d, boxes, font, img.size)
    for b in boxes:
        rect, text, (l, t) = tags[b["box_id"]]
        d.rectangle(rect, fill=colors[b["label"]])
        d.text((rect[0] + 2 - l, rect[1] + 2 - t), text, fill="black", font=font)
    return img, overlaps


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
    table, missing, crowded = [], 0, 0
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
        annotated, overlaps = draw(Image.open(src), boxes, colors)
        annotated.save(args.out / "annotated" / r.image, quality=92)
        crowded += overlaps > 0
    pd.DataFrame(table, columns=["image", "box_id", "label", "score", "x1", "y1", "x2", "y2"]).to_csv(
        args.out / "boxes.csv", index=False)
    if missing:
        print(f"WARNING: {missing} images not found in {args.images}; skipped")
    print(f"{len(rows) - missing} images, {len(table)} boxes -> {args.out}")
    print(f"{crowded} images still have overlapping tags (no free spot for every tag)")


if __name__ == "__main__":
    main()
