"""Group the annotated thumbnails into batches of 10 for the agent check (D-109, D-112).

Run draw_numbered_boxes.py first. This reads its annotated/ folder and boxes.csv and writes under --out:
    batches/batch_0001.json   {"batch": 1, "labels": [...], "images": [{"image", "split", "original", "annotated",
                               "boxes": [{"id", "label", "score"}]}]}
    batches.csv               image, split, batch  (one row per image; the aggregation checks every image was judged)

`labels` is the final label list (the names in coco/train.json) and `original` / `annotated` are absolute paths, so an
agent needs only the batch file. Images are shuffled with a fixed seed so no agent sees one channel only.

Usage:
    python experiments/object_detection/make_agent_batches.py --images <image folder>
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="folder with the original thumbnails")
    ap.add_argument("--manifest", type=Path, default=HERE / "labeled_dataset" / "manifest.csv")
    ap.add_argument("--coco", type=Path, default=HERE / "labeled_dataset" / "coco" / "train.json",
                    help="only used to read the label names")
    ap.add_argument("--out", type=Path, default=HERE / "agent_check")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    labels = sorted({c["name"].lower() for c in json.loads(args.coco.read_text(encoding="utf-8"))["categories"]})
    boxes = pd.read_csv(args.out / "boxes.csv")
    by_image = {k: g.sort_values("box_id") for k, g in boxes.groupby("image")}

    m = pd.read_csv(args.manifest).set_index("image")
    names = sorted(p.name for p in (args.out / "annotated").glob("*.jpg"))
    random.Random(args.seed).shuffle(names)

    items = []
    for name in names:
        row = m.loc[name]
        nested = args.images / row.file
        original = nested if nested.exists() else args.images / name
        if not original.exists():
            raise SystemExit(f"original not found for {name} in {args.images}")
        g = by_image.get(name)
        items.append({
            "image": name, "split": row.split,
            "original": str(original.resolve()), "annotated": str((args.out / "annotated" / name).resolve()),
            "boxes": [] if g is None else [{"id": int(r.box_id), "label": r.label, "score": round(float(r.score), 4)}
                                           for r in g.itertuples()],
        })

    batches = args.out / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    for old in batches.glob("batch_*.json"):
        old.unlink()
    index = []
    for start in range(0, len(items), args.batch_size):
        chunk = items[start:start + args.batch_size]
        n = start // args.batch_size + 1
        (batches / f"batch_{n:04d}.json").write_text(
            json.dumps({"batch": n, "labels": labels, "images": chunk}, indent=1), encoding="utf-8")
        index += [(it["image"], it["split"], n) for it in chunk]
    pd.DataFrame(index, columns=["image", "split", "batch"]).to_csv(args.out / "batches.csv", index=False)
    print(f"{len(items)} images -> {-(-len(items) // args.batch_size)} batches in {batches}")


if __name__ == "__main__":
    main()
