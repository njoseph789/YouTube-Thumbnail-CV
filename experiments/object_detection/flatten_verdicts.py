"""Flatten the agents' verdict files into CSV tables for the regression (D-112).

Reads, under --out (default agent_check/): batches/batch_NNNN.json (make_agent_batches.py), verdicts/batch_NNNN.json
(written by the agents, format in agent_check_schema.json) and boxes.csv (draw_numbered_boxes.py). Writes:
    verdict_boxes.csv    one row per box: image, split, batch, box_id, label, score, x1, y1, x2, y2, verdict,
                         correct_label
    verdict_missed.csv   one row per missed object: image, split, batch, label
    bad_batches.txt      batches whose verdict file is missing or does not match the batch (rerun these); their
                         boxes and missed objects are left out of the two tables

A verdict file is accepted only if every image of the batch appears once, every numbered box of every image appears
once, each verdict is one of the four allowed, `correct_label` is set only for right_object_wrong_label (and is a label
from the list or null), and every missed label is in the list.

Usage:
    python experiments/object_detection/flatten_verdicts.py [--out experiments/object_detection/agent_check]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
VERDICTS = {"right_object_right_label", "right_object_wrong_label", "wrong_object", "ignored"}


def problems(batch, verdict):
    """What is wrong with a verdict file compared with its batch (empty list = fine)."""
    out = []
    if verdict.get("batch") != batch["batch"]:
        out.append(f"batch number {verdict.get('batch')!r}, expected {batch['batch']}")
    labels = set(batch["labels"])
    want = {i["image"]: sorted(b["id"] for b in i["boxes"]) for i in batch["images"]}
    names = [i.get("image") for i in verdict.get("images", [])]
    if sorted(names, key=str) != sorted(want):
        out.append(f"images differ: missing {sorted(set(want) - set(names))}, "
                   f"extra or repeated {sorted(set(n for n in names if names.count(n) > 1 or n not in want))}")
    for vi in verdict.get("images", []):
        name = vi.get("image")
        if name not in want:
            continue
        ids = sorted(b.get("id") for b in vi.get("boxes", []))
        if ids != want[name]:
            out.append(f"{name}: box ids {ids}, expected {want[name]}")
        for b in vi.get("boxes", []):
            v, cl = b.get("verdict"), b.get("correct_label")
            if v not in VERDICTS:
                out.append(f"{name} box {b.get('id')}: verdict {v!r} not allowed")
            elif v == "right_object_wrong_label":
                if cl is not None and cl not in labels:
                    out.append(f"{name} box {b.get('id')}: correct_label {cl!r} not in the label list")
            elif cl is not None:
                out.append(f"{name} box {b.get('id')}: correct_label must be null for {v}")
        for lab in vi.get("missed", []):
            if lab not in labels:
                out.append(f"{name}: missed label {lab!r} not in the label list")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "agent_check")
    args = ap.parse_args(argv)

    boxes = pd.read_csv(args.out / "boxes.csv").set_index(["image", "box_id"])
    box_rows, missed_rows, bad, n_ok = [], [], [], 0
    for bf in sorted((args.out / "batches").glob("batch_*.json")):
        batch = json.loads(bf.read_text(encoding="utf-8"))
        vf = args.out / "verdicts" / bf.name
        if not vf.exists():
            bad.append(f"{bf.name}: no verdict file")
            continue
        try:
            verdict = json.loads(vf.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            bad.append(f"{bf.name}: invalid JSON ({e})")
            continue
        errs = problems(batch, verdict)
        if errs:
            bad.append(f"{bf.name}: " + "; ".join(errs))
            continue
        n_ok += 1
        split = {i["image"]: i["split"] for i in batch["images"]}
        for vi in verdict["images"]:
            for b in vi["boxes"]:
                r = boxes.loc[(vi["image"], b["id"])]
                box_rows.append({"image": vi["image"], "split": split[vi["image"]], "batch": batch["batch"],
                                 "box_id": b["id"], "label": r.label, "score": r.score,
                                 "x1": r.x1, "y1": r.y1, "x2": r.x2, "y2": r.y2,
                                 "verdict": b["verdict"], "correct_label": b["correct_label"]})
            for lab in vi["missed"]:
                missed_rows.append({"image": vi["image"], "split": split[vi["image"]], "batch": batch["batch"],
                                    "label": lab})

    cols = ["image", "split", "batch", "box_id", "label", "score", "x1", "y1", "x2", "y2", "verdict", "correct_label"]
    pd.DataFrame(box_rows, columns=cols).to_csv(args.out / "verdict_boxes.csv", index=False)
    pd.DataFrame(missed_rows, columns=["image", "split", "batch", "label"]).to_csv(
        args.out / "verdict_missed.csv", index=False)
    (args.out / "bad_batches.txt").write_text("".join(b + "\n" for b in bad), encoding="utf-8")
    print(f"{n_ok} batches flattened, {len(box_rows)} boxes, {len(missed_rows)} missed objects; "
          f"{len(bad)} bad batches" + (" (see bad_batches.txt)" if bad else ""))


if __name__ == "__main__":
    main()
