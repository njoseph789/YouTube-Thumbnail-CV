"""Load the agent-check verdicts into BigQuery (D-112, D-118).

Reads agent_check/verdict_boxes.csv and verdict_missed.csv (flatten_verdicts.py) and creates two flat tables next to
`finetuned_detections` (load_finetuned_detections.py):

    youtube_thumbnails.finetuned_verdict_boxes   one row per detected box: video_id, file_name, split, batch, box_id
                                                 (the number drawn on the annotated image), label, score, x1, y1, x2, y2,
                                                 verdict, correct_label
    youtube_thumbnails.finetuned_verdict_missed  one row per missed object: video_id, file_name, split, batch, label

Join with finetuned_detections on video_id (and label and the box position; the detections table has no box_id).
A table that already exists is never overwritten unless --replace is passed (that drops and recreates only that table).

Usage:
    python experiments/object_detection/load_verdicts.py --dry-run     # print counts and a sample row, write nothing
    python experiments/object_detection/load_verdicts.py               # create both tables
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from label_dataset import PROJECT, get_credentials  # noqa: E402

DATASET = f"{PROJECT}.youtube_thumbnails"
BOXES_TABLE = f"{DATASET}.finetuned_verdict_boxes"
MISSED_TABLE = f"{DATASET}.finetuned_verdict_missed"
VERDICTS = {"right_object_right_label", "right_object_wrong_label", "wrong_object", "ignored"}


def build(out, manifest):
    boxes = pd.read_csv(out / "verdict_boxes.csv")
    missed = pd.read_csv(out / "verdict_missed.csv")
    m = pd.read_csv(manifest)[["image", "video_id"]].drop_duplicates("image").set_index("image")
    unknown = (set(boxes.image) | set(missed.image)) - set(m.index)
    if unknown:
        sys.exit(f"{len(unknown)} images are not in the manifest, e.g. {sorted(unknown)[:3]}")
    bad = set(boxes.verdict) - VERDICTS
    if bad:
        sys.exit(f"unexpected verdicts: {sorted(bad)}")
    for df in (boxes, missed):
        df.insert(0, "video_id", df.image.map(m.video_id))
        df.rename(columns={"image": "file_name"}, inplace=True)
    boxes = boxes.astype({"box_id": "int64", "batch": "int64"})
    missed = missed.astype({"batch": "int64"})
    boxes["correct_label"] = boxes.correct_label.astype("object").where(boxes.correct_label.notna(), None)
    return boxes, missed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "agent_check")
    ap.add_argument("--manifest", type=Path, default=HERE / "labeled_dataset" / "manifest.csv")
    ap.add_argument("--replace", action="store_true", help="drop and recreate the two tables if they exist")
    ap.add_argument("--dry-run", action="store_true", help="print counts and one row, write nothing")
    args = ap.parse_args(argv)

    boxes, missed = build(args.out, args.manifest)
    print(f"{BOXES_TABLE}: {len(boxes)} boxes from {boxes.file_name.nunique()} images")
    print(f"{MISSED_TABLE}: {len(missed)} missed objects from {missed.file_name.nunique()} images")
    if args.dry_run:
        print(json.dumps(boxes.iloc[0].where(boxes.iloc[0].notna(), None).to_dict(), indent=1, default=str))
        return

    from google.cloud import bigquery
    S = bigquery.SchemaField
    box_schema = [
        S("video_id", "STRING", "REQUIRED"), S("file_name", "STRING"), S("split", "STRING"), S("batch", "INTEGER"),
        S("box_id", "INTEGER"), S("label", "STRING"), S("score", "FLOAT"),
        S("x1", "FLOAT"), S("y1", "FLOAT"), S("x2", "FLOAT"), S("y2", "FLOAT"),
        S("verdict", "STRING"), S("correct_label", "STRING"),
    ]
    missed_schema = [
        S("video_id", "STRING", "REQUIRED"), S("file_name", "STRING"), S("split", "STRING"), S("batch", "INTEGER"),
        S("label", "STRING"),
    ]
    bq = bigquery.Client(project=PROJECT, credentials=get_credentials(write=True))

    def exists(table):
        try:
            bq.get_table(table)
            return True
        except Exception:
            return False

    present = [t for t in (BOXES_TABLE, MISSED_TABLE) if exists(t)]
    if present and not args.replace:
        sys.exit(f"{present} already exist; nothing was written. Use --replace to drop and recreate them "
                 "(no other table is touched).")
    for table, schema, df in ((BOXES_TABLE, box_schema, boxes), (MISSED_TABLE, missed_schema, missed)):
        if exists(table):
            bq.delete_table(table)
        bq.create_table(bigquery.Table(table, schema=schema))
        rows = json.loads(df.to_json(orient="records"))
        job = bq.load_table_from_json(rows, table, job_config=bigquery.LoadJobConfig(
            schema=schema, write_disposition="WRITE_EMPTY"))
        job.result()
        print(f"loaded {job.output_rows} rows into {table}")


if __name__ == "__main__":
    main()
