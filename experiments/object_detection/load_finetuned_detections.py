"""Load the fine-tuned detector's val and test detections into BigQuery (D-114).

Reads labeled_dataset/finetuned_detections.csv (run_finetuned.py) and creates `youtube_thumbnails.finetuned_detections`:
one row per val and test image, boxes as a repeated record, the same layout as `pseudo_labels` (label_dataset.py).
Images without detections get an empty `boxes` list. Label names and category ids come from coco/train.json, so they
match `pseudo_labels`.

Usage:
    python experiments/object_detection/load_finetuned_detections.py --dry-run     # print one row, write nothing
    python experiments/object_detection/load_finetuned_detections.py               # create the table
    python experiments/object_detection/load_finetuned_detections.py --replace     # drop and recreate this table only
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from label_dataset import PROJECT, get_credentials  # noqa: E402

TABLE = f"{PROJECT}.youtube_thumbnails.finetuned_detections"
MODEL = "IDEA-Research/grounding-dino-base, fine-tuned (train_grounding_dino.py), 2 prompts, per-label NMS 0.5"


def build_rows(detections, manifest, coco):
    cats = {c["name"].lower(): (c["id"], c["name"]) for c in json.loads(Path(coco).read_text(encoding="utf-8"))["categories"]}
    det = pd.read_csv(detections)
    unknown = sorted(set(det.label) - set(cats))
    if unknown:
        sys.exit(f"labels not in {coco}: {unknown}")
    m = pd.read_csv(manifest, parse_dates=["published_at"])
    m = m[m.split.isin(["val", "test"])]
    extra = set(det.image) - set(m.image)
    if extra:
        sys.exit(f"{len(extra)} images in the CSV are not val or test images in the manifest, e.g. {sorted(extra)[:3]}")
    sizes = det.groupby("image")[["img_w", "img_h"]].first()
    by_image = {k: g for k, g in det.groupby("image")}
    now = pd.Timestamp.now(tz="UTC").isoformat()
    rows = []
    for r in m.itertuples():
        boxes = []
        for d in by_image.get(r.image, pd.DataFrame()).itertuples():
            w, h = d.x2 - d.x1, d.y2 - d.y1
            cid, name = cats[d.label]
            boxes.append({"label": name, "category_id": cid, "score": round(float(d.score), 5),
                          "x": round(float(d.x1), 1), "y": round(float(d.y1), 1),
                          "width": round(float(w), 1), "height": round(float(h), 1), "area": round(float(w * h), 1)})
        known = r.image in sizes.index
        rows.append({
            "video_id": r.video_id, "image_id": int(r.image_id), "file_name": r.image, "split": r.split,
            "channel_id": r.channel_id, "channel_title": r.channel_title, "published_at": r.published_at.isoformat(),
            "width": int(sizes.at[r.image, "img_w"]) if known else None,
            "height": int(sizes.at[r.image, "img_h"]) if known else None,
            "model": MODEL, "detected_at": now, "boxes": boxes,
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", type=Path, default=HERE / "labeled_dataset" / "finetuned_detections.csv")
    ap.add_argument("--manifest", type=Path, default=HERE / "labeled_dataset" / "manifest.csv")
    ap.add_argument("--coco", type=Path, default=HERE / "labeled_dataset" / "coco" / "train.json")
    ap.add_argument("--replace", action="store_true", help="drop and recreate the table if it exists")
    ap.add_argument("--dry-run", action="store_true", help="print one row, write nothing")
    args = ap.parse_args(argv)

    rows = build_rows(args.detections, args.manifest, args.coco)
    n_boxes = sum(len(r["boxes"]) for r in rows)
    print(f"bigquery: {len(rows)} images, {n_boxes} boxes -> {TABLE}")
    if args.dry_run:
        print(json.dumps(next((r for r in rows if r["boxes"]), rows[0]), indent=1)[:1500])
        return

    from google.cloud import bigquery
    S = bigquery.SchemaField
    schema = [
        S("video_id", "STRING", "REQUIRED"), S("image_id", "INTEGER"), S("file_name", "STRING"),
        S("split", "STRING"), S("channel_id", "STRING"), S("channel_title", "STRING"),
        S("published_at", "TIMESTAMP"), S("width", "INTEGER"), S("height", "INTEGER"),
        S("model", "STRING"), S("detected_at", "TIMESTAMP"),
        S("boxes", "RECORD", "REPEATED", fields=[
            S("label", "STRING"), S("category_id", "INTEGER"), S("score", "FLOAT"), S("x", "FLOAT"), S("y", "FLOAT"),
            S("width", "FLOAT"), S("height", "FLOAT"), S("area", "FLOAT"),
        ]),
    ]
    bq = bigquery.Client(project=PROJECT, credentials=get_credentials(write=True))
    try:
        bq.get_table(TABLE)
        exists = True
    except Exception:
        exists = False
    if exists and not args.replace:
        sys.exit(f"{TABLE} already exists; nothing was written. Use --replace to drop and recreate this table "
                 "(no other table is touched).")
    if exists:
        bq.delete_table(TABLE)
    bq.create_table(bigquery.Table(TABLE, schema=schema))
    job = bq.load_table_from_json(rows, TABLE, job_config=bigquery.LoadJobConfig(
        schema=schema, write_disposition="WRITE_EMPTY"))
    job.result()
    print(f"bigquery: loaded {job.output_rows} rows into {TABLE}")


if __name__ == "__main__":
    main()
