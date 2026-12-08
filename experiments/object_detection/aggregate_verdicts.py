"""Precision, recall and label confusions of the fine-tuned detector from the agent verdicts (D-112).

Reads verdict_boxes.csv and verdict_missed.csv (flatten_verdicts.py) under --out (default agent_check/) and writes:
    summary_overall.csv   one row for all images and one per split
    summary_by_label.csv  one row per label
    confusion.csv         boxes the agents called right_object_wrong_label: detected label -> correct label

Definitions (D-112). Boxes the agents marked `ignored` (duplicates) are left out of everything.
    precision = right_object_right_label / boxes
    recall    = right_object_right_label / (right_object_right_label + missed objects)
Per label, the same formulas use that label's boxes and that label's missed objects. `found_as_other` counts objects of
that label that were boxed under a different label; it is information only and does not enter recall (D-112).
Recall is an estimate: it only counts objects the agents noticed, so it reads high. Agent verdicts are not ground truth.

Usage:
    python experiments/object_detection/aggregate_verdicts.py [--out experiments/object_detection/agent_check]
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RIGHT, WRONG_LABEL, WRONG_OBJECT = "right_object_right_label", "right_object_wrong_label", "wrong_object"


def ratio(a, b):
    return round(a / b, 4) if b else float("nan")


def overall(boxes, missed):
    n_right = int((boxes.verdict == RIGHT).sum())
    return {"images": boxes.image.nunique(), "boxes": len(boxes), "right_label": n_right,
            "wrong_label": int((boxes.verdict == WRONG_LABEL).sum()),
            "wrong_object": int((boxes.verdict == WRONG_OBJECT).sum()), "missed": len(missed),
            "precision": ratio(n_right, len(boxes)), "recall": ratio(n_right, n_right + len(missed))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "agent_check")
    args = ap.parse_args(argv)

    boxes = pd.read_csv(args.out / "verdict_boxes.csv")
    missed = pd.read_csv(args.out / "verdict_missed.csv")
    if boxes.empty and missed.empty:
        raise SystemExit("no verdicts: run flatten_verdicts.py after the agents have written their files")
    n_ignored = int((boxes.verdict == "ignored").sum())
    boxes = boxes[boxes.verdict != "ignored"]

    rows = [{"split": "all", **overall(boxes, missed)}]
    for s in sorted(set(boxes.split) | set(missed.split)):
        rows.append({"split": s, **overall(boxes[boxes.split == s], missed[missed.split == s])})
    pd.DataFrame(rows).to_csv(args.out / "summary_overall.csv", index=False)

    labels = sorted(set(boxes.label) | set(missed.label) | set(boxes.correct_label.dropna()))
    by_label = []
    for lab in labels:
        b, m = boxes[boxes.label == lab], missed[missed.label == lab]
        n_right = int((b.verdict == RIGHT).sum())
        by_label.append({"label": lab, "boxes": len(b), "right_label": n_right,
                         "wrong_label": int((b.verdict == WRONG_LABEL).sum()),
                         "wrong_object": int((b.verdict == WRONG_OBJECT).sum()), "missed": len(m),
                         "found_as_other": int((boxes.correct_label == lab).sum()),
                         "precision": ratio(n_right, len(b)), "recall": ratio(n_right, n_right + len(m))})
    pd.DataFrame(by_label).sort_values("boxes", ascending=False).to_csv(args.out / "summary_by_label.csv", index=False)

    wrong = boxes[boxes.verdict == WRONG_LABEL]
    conf = (wrong.assign(correct_label=wrong.correct_label.fillna("(none fits)"))
            .groupby(["label", "correct_label"]).size().reset_index(name="boxes")
            .sort_values("boxes", ascending=False))
    conf.to_csv(args.out / "confusion.csv", index=False)

    a = rows[0]
    print(f"{a['images']} images, {a['boxes']} boxes ({n_ignored} duplicates ignored), "
          f"precision {a['precision']}, recall {a['recall']}, {a['missed']} missed objects")


if __name__ == "__main__":
    main()
