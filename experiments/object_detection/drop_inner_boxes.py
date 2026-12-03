"""Trial 3: take the trial 2 detections and drop every box that sits inside a larger box.

Rule (decisions.md D-072 to D-074): an inner box is contained when >= 0.9 of its area lies inside
the outer box and their IoU is < 0.8 (the same definition as Q18 in eda_base_owlv2.ipynb). The check
is done within one model (cross-model containment is not applied). Any box contained in any other
box is dropped, so only top-level boxes remain.

Trial 5 (--trial 5) is trial 4 plus `epic games logo` as an outer box that takes precedence: any other
label that is >= 0.9 inside it is dropped, even when it is nearly the same size (IoU >= 0.8).
(In trial 4 `epic games logo` is not an outer box.)

Trial 4 (--trial 4) uses the same rule but only boxes labelled `hand` or `head` count as outer boxes;
a box inside anything else is kept.

`cartoon character`, `anime character`, `dragon ball character`, `pixel art` and `dollar sign` are dropped as labels first (detections, keyword scores and ground truth), so its
boxes no longer count as outer boxes either.

The ground truth is image-level (no boxes), so it is filtered with the detections as a proxy: a
ground-truth label is dropped from an image when that label has boxes in the image (from either
model, before the inner-box filter) and every one of them is an inner box. A label with no boxes at
all stays. The filtered file is written to <out>/ground_truth.csv; ground_truth.csv itself is not
touched and evaluate.py --trial 3 reads the filtered copy.

keyword_scores.csv is rebuilt: a keyword's score in an image stays the same unless a detection of
it was dropped. Then it becomes the best remaining detection score of that keyword, or 0 when none
remain.

Usage (compviz venv):
    python experiments/object_detection/drop_inner_boxes.py --trial 3
    python experiments/object_detection/drop_inner_boxes.py --trial 4
    python experiments/object_detection/drop_inner_boxes.py --trial 5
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

DROP_LABELS = {"cartoon character", "anime character", "dragon ball character", "pixel art", "dollar sign"}
OUTER_LABELS_TRIAL4 = {"hand", "head"}
DROP_LABELS_TRIAL5 = {"exclamation mark", "youtube logo", "google logo", "border outline", "red circle",
                      "doordash logo", "iron man suit", "playstation logo", "armor suit",
                      "nintendo switch", "toy figures", "sticker"}  # on top of DROP_LABELS
DROP_LABELS_TRIAL6 = {"video game screenshot", "petri dish", "paint splatter", "3D printed part",
                      "question mark", "briefcase of cash", "speech bubble", "postmates logo",
                      "team logo", "thumbs up icon", "thumbs down icon"}  # on top of trial 5
PRECEDENCE_TRIAL5 = {"epic games logo"}
DROP_LABELS_TRIAL7 = {"plate of food"}  # on top of trial 6
# Trial 7: base boxes are relabelled after all filtering (original name kept in `original_label`).
RELABEL_TRIAL7 = {"woman": "person", "boy": "person", "child": "person",
                  "epic games logo": "overlayed text", "ubereats logo": "overlayed text"}
RELABEL_MODELS = {"base"}
ARROW_BEATS = {"ubereats logo", "epic games logo"}  # trial 5+: see arrow_beats_mask / arrow_inside_logo_mask
PRECEDENCE_EXEMPT = set()  # D-085 exempted red arrow; D-090 replaced that (see arrow_beats_mask)  # outer boxes that also win over near-identical boxes
CONTAIN_THR = 0.9
IOU_THR = 0.8


def inner_mask(df, outer_labels=None, precedence=()):
    """True for boxes of one image that are contained in another box of the same image.

    outer_labels: if given, only boxes with one of these labels count as outer boxes."""
    b = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    union = area[:, None] + area[None, :] - inter
    iou = np.where(union > 0, inter / union, 0)
    frac_inside = np.where(area[:, None] > 0, inter / area[:, None], 0)  # [i, j]: share of i inside j
    contained = (frac_inside >= CONTAIN_THR) & (iou < IOU_THR) & (area[:, None] < area[None, :])
    if outer_labels is not None:
        contained &= df.label.isin(outer_labels).to_numpy()[None, :]
    if precedence:
        # a precedence box wins over any other label that is >= 0.9 inside it, whatever the IoU
        lab = df.label.to_numpy()
        win = df.label.isin(precedence).to_numpy()[None, :] & (lab[:, None] != lab[None, :])
        contained |= (frac_inside >= CONTAIN_THR) & win
        # these labels are not dropped because of a precedence (epic games logo) box
        exempt = df.label.isin(PRECEDENCE_EXEMPT).to_numpy()[:, None] & df.label.isin(precedence).to_numpy()[None, :]
        contained &= ~exempt
    return contained.any(axis=1)


def overlap_matrix(df):
    """[i, j] True when boxes i and j overlap: IoU >= IOU_THR, or either box >= CONTAIN_THR inside the other."""
    b = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    union = area[:, None] + area[None, :] - inter
    iou = np.where(union > 0, inter / union, 0)
    share_i = np.where(area[:, None] > 0, inter / area[:, None], 0)  # [i, j]: share of i inside j
    share_j = np.where(area[None, :] > 0, inter / area[None, :], 0)  # share of j inside i
    return (iou >= IOU_THR) | (share_i >= CONTAIN_THR) | (share_j >= CONTAIN_THR)


def arrow_beats_mask(df):
    """True for ubereats/epic games logo boxes that are almost exactly the same box as a red arrow
    (IoU >= IOU_THR). The arrow wins only in that case."""
    b = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    union = area[:, None] + area[None, :] - inter
    iou = np.where(union > 0, inter / union, 0)
    logo = df.label.isin(ARROW_BEATS).to_numpy()
    arrow = (df.label == "red arrow").to_numpy()
    return logo & ((iou >= IOU_THR) & arrow[None, :]).any(axis=1)


def arrow_inside_logo_mask(df):
    """True for red arrow boxes that sit clearly inside an ubereats/epic games logo box (>= CONTAIN_THR of
    the arrow inside the logo, IoU < IOU_THR). The logo wins."""
    b = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    union = area[:, None] + area[None, :] - inter
    iou = np.where(union > 0, inter / union, 0)
    inside = np.where(area[:, None] > 0, inter / area[:, None], 0)  # [i, j]: share of i inside j
    logo = df.label.isin(ARROW_BEATS).to_numpy()
    arrow = (df.label == "red arrow").to_numpy()
    return arrow & ((inside >= CONTAIN_THR) & (iou < IOU_THR) & logo[None, :]).any(axis=1)


def epic_beats_ubereats_mask(df):
    """True for ubereats logo boxes that overlap an epic games logo box. The epic games logo stays."""
    uber = (df.label == "ubereats logo").to_numpy()
    epic = (df.label == "epic games logo").to_numpy()
    return uber & (overlap_matrix(df) & epic[None, :]).any(axis=1)


def trial_rules(trial):
    """(drop_labels, outer_labels, precedence) for a trial number (3 to 7)."""
    outer_labels, precedence = None, ()
    if trial >= 4:
        outer_labels = set(OUTER_LABELS_TRIAL4)
    if trial >= 5:
        outer_labels |= PRECEDENCE_TRIAL5
        precedence = PRECEDENCE_TRIAL5
    drop_labels = set(DROP_LABELS) | (DROP_LABELS_TRIAL5 if trial >= 5 else set()) | (
        DROP_LABELS_TRIAL6 if trial >= 6 else set()) | (DROP_LABELS_TRIAL7 if trial >= 7 else set())
    return drop_labels, outer_labels, precedence


def inner_flags(det, trial):
    """det (labels already filtered by trial_rules) -> bool Series, True for boxes the trial drops.
    One model's detections only; each image is handled on its own."""
    _, outer_labels, precedence = trial_rules(trial)
    drop = pd.Series(False, index=det.index)
    for _, g in det.groupby("image"):
        if trial >= 5:
            gone = arrow_beats_mask(g)
            drop[g.index[gone]] = True
            g = g[~gone]  # a logo removed for a red arrow no longer acts as an outer box
            gone = epic_beats_ubereats_mask(g)
            drop[g.index[gone]] = True
            g = g[~gone]
            gone = arrow_inside_logo_mask(g)
            drop[g.index[gone]] = True
            g = g[~gone]
        drop[g.index] = inner_mask(g, outer_labels, precedence)
    return drop


def relabel_boxes(kept):
    """Trial 7 relabelling (base only): returns a copy with the new labels and `original_label`."""
    written = kept.copy()
    written["original_label"] = written.label
    new_label = written.label.map(RELABEL_TRIAL7)
    hit = new_label.notna()
    written.loc[hit, "label"] = new_label[hit]
    written.loc[written.label == "overlayed text", "prompt_category"] = "overlays"
    return written, hit


def apply_trial(det, trial, model="base"):
    """Full pipeline on one model's raw detections: label drops, inner/logo/arrow rules, and (trial 7,
    base) relabelling. Returns (written, det_after_label_drops, drop_flags)."""
    drop_labels = trial_rules(trial)[0]
    det = det[~det.label.isin(drop_labels)].reset_index(drop=True)
    drop = inner_flags(det, trial)
    kept = det[~drop]
    written = kept
    if trial >= 7 and model in RELABEL_MODELS:
        written, _ = relabel_boxes(kept)
    return written, det, drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=HERE / "results" / TRIALS[2])
    ap.add_argument("--trial", type=int, default=3, choices=[3, 4, 5, 6, 7],
                    help="3 = drop boxes inside any box, 4 = only inside a hand or head box, "
                         "5 = trial 4 plus boxes inside an epic games logo and more dropped labels, "
                         "6 = trial 5 plus more dropped labels, "
                         "7 = trial 6 plus plate of food dropped and base boxes relabelled")
    ap.add_argument("--out", type=Path, default=None, help="default: results/<trial folder>")
    ap.add_argument("--truth", type=Path, default=HERE / "ground_truth.csv")
    ap.add_argument("--models", nargs="+", default=["base", "owlv2"])
    args = ap.parse_args()
    if args.out is None:
        args.out = HERE / "results" / TRIALS[args.trial]
    drop_labels = trial_rules(args.trial)[0]

    kept_by, all_boxes = {}, []
    for m in args.models:
        det = pd.read_csv(args.src / m / "detections.csv")
        det = det[~det.label.isin(drop_labels)].reset_index(drop=True)
        drop = inner_flags(det, args.trial)
        det["inner"] = drop
        all_boxes.append(det[["image", "label", "inner"]])
        kept = det[~drop].drop(columns="inner")
        kept_by[m] = (det, kept)
        out = args.out / m
        out.mkdir(parents=True, exist_ok=True)
        written = kept  # keyword_scores below keep the original labels; only detections.csv is relabelled
        if args.trial >= 7 and m in RELABEL_MODELS:
            written, hit = relabel_boxes(kept)
            print(f"{m}: relabelled {int(hit.sum())} boxes: {written[hit].original_label.value_counts().to_dict()}")
        written.to_csv(out / "detections.csv", index=False)

        sc = pd.read_csv(args.src / m / "keyword_scores.csv")
        sc = sc[~sc.keyword.isin(drop_labels)].reset_index(drop=True)
        had = det.groupby(["image", "label"]).size()
        left = kept.groupby(["image", "label"]).score.max()
        key = pd.MultiIndex.from_arrays([sc.image, sc.keyword])
        n_before = had.reindex(key).to_numpy()
        n_left = left.reindex(key).to_numpy()
        changed = ~np.isnan(n_before) & (np.isnan(n_left) | (n_left != sc.score.to_numpy()))
        sc.loc[changed, "score"] = np.nan_to_num(n_left[changed], nan=0.0)
        sc.to_csv(out / "keyword_scores.csv", index=False)
        shutil.copy(args.src / m / "run_id.txt", out / "source_run_id.txt")
        print(f"{m}: {len(det)} -> {len(kept)} boxes ({int(drop.sum())} inner dropped); "
              f"{int(changed.sum())} keyword scores changed")

    # Ground truth: drop (image, label) when every box for it, from either model, is an inner box.
    boxes = pd.concat(all_boxes)
    grp = boxes.groupby(["image", "label"]).inner.agg(["size", "all"])
    only_inner = set(grp.index[grp["all"]])
    gt = pd.read_csv(args.truth)
    is_cartoon = gt.label.isin(drop_labels)
    key = list(zip(gt.image, gt.label))
    gone = np.array([k in only_inner for k in key])
    gt_new = gt[~gone & ~is_cartoon]
    gt_new.to_csv(args.out / "ground_truth.csv", index=False)
    print(f"ground truth: {len(gt)} -> {len(gt_new)} rows "
          f"({int(is_cartoon.sum())} cartoon character, {int((gone & ~is_cartoon).sum())} only-inner labels dropped)")
    top = gt[gone & ~is_cartoon].label.value_counts().head(8)
    print("most dropped ground-truth labels:", dict(top))


if __name__ == "__main__":
    main()
