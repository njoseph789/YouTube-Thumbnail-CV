"""Trial 3: take the trial 2 detections and drop every box that sits inside a larger box.

Rule (decisions.md D-072 to D-074): an inner box is contained when >= 0.9 of its area lies inside
the outer box and their IoU is < 0.8 (the same definition as Q18 in eda_base_owlv2.ipynb). The check
is done within one model (cross-model containment is not applied). Any box contained in any other
box is dropped, so only top-level boxes remain.

keyword_scores.csv is rebuilt: a keyword's score in an image stays the same unless a detection of
it was dropped. Then it becomes the best remaining detection score of that keyword, or 0 when none
remain.

Usage (compviz venv):
    python experiments/object_detection/drop_inner_boxes.py
    python experiments/object_detection/evaluate.py --trial 3
    python experiments/object_detection/draw_boxes.py --trial 3
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import TRIALS  # noqa: E402

CONTAIN_THR = 0.9
IOU_THR = 0.8


def inner_mask(df):
    """True for boxes of one image that are contained in another box of the same image."""
    b = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    union = area[:, None] + area[None, :] - inter
    iou = np.where(union > 0, inter / union, 0)
    frac_inside = np.where(area[:, None] > 0, inter / area[:, None], 0)  # [i, j]: share of i inside j
    contained = (frac_inside >= CONTAIN_THR) & (iou < IOU_THR) & (area[:, None] < area[None, :])
    return contained.any(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=HERE / "results" / TRIALS[2])
    ap.add_argument("--out", type=Path, default=HERE / "results" / TRIALS[3])
    ap.add_argument("--models", nargs="+", default=["base", "owlv2"])
    args = ap.parse_args()

    for m in args.models:
        det = pd.read_csv(args.src / m / "detections.csv")
        drop = pd.Series(False, index=det.index)
        for _, g in det.groupby("image"):
            drop[g.index] = inner_mask(g)
        kept = det[~drop]
        out = args.out / m
        out.mkdir(parents=True, exist_ok=True)
        kept.to_csv(out / "detections.csv", index=False)

        sc = pd.read_csv(args.src / m / "keyword_scores.csv")
        had = det.groupby(["image", "label"]).size().rename("n_before")
        left = kept.groupby(["image", "label"]).score.max().rename("best_left")
        key = list(zip(sc.image, sc.keyword))
        n_before = had.reindex(pd.MultiIndex.from_tuples(key)).to_numpy()
        n_left = left.reindex(pd.MultiIndex.from_tuples(key)).to_numpy()
        changed = ~np.isnan(n_before) & (np.isnan(n_left) | (n_left != sc.score.to_numpy()))
        sc.loc[changed, "score"] = np.nan_to_num(n_left[changed], nan=0.0)
        sc.to_csv(out / "keyword_scores.csv", index=False)
        shutil.copy(args.src / m / "run_id.txt", out / "source_run_id.txt")
        print(f"{m}: {len(det)} -> {len(kept)} boxes ({int(drop.sum())} inner dropped); "
              f"{int(changed.sum())} keyword scores changed")


if __name__ == "__main__":
    main()
