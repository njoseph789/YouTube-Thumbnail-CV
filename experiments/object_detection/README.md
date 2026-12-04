# Object detection experiments

Open-vocabulary detectors (Grounding DINO tiny/base, OWLv2) run over the 100-image labeled subset
(`images/labeled_subset`) and scored against `ground_truth.csv`.

## Trials

| Trial | Folder | What changed | Models |
|---|---|---|---|
| **1** | `results/trial_1_all_labels/` | Every keyword in `prompts.KEYWORDS` (153) for every model. | tiny, base, owlv2 |
| **2** | `results/trial_2_pruned_labels/` | Labels the EDA found redundant or unreliable are no longer searched for (`prompts.REMOVED_TRIAL2`): base 147 keywords, OWLv2 117. | base, owlv2 |
| **3** | `results/trial_3_no_inner_boxes/` | Trial 2 detections with every box dropped that sits inside a larger box of the same model (`drop_inner_boxes.py`; at least 0.9 of its area inside, IoU below 0.8). No model rerun. | base, owlv2 |
| **4** | `results/trial_4_inner_of_hand_head/` | Like trial 3, but only boxes inside a `hand` or `head` box are dropped. | base, owlv2 |
| **5** | `results/trial_5_epic_games_logo/` | Trial 4 plus: boxes inside an `epic games logo` are dropped (the logo takes precedence), and more labels are dropped (see `drop_inner_boxes.py`, `DROP_LABELS_TRIAL5`). | base, owlv2 |
| **6** | `results/trial_6_more_labels_dropped/` | Trial 5 plus 11 more labels dropped (`DROP_LABELS_TRIAL6` in `drop_inner_boxes.py`). | base, owlv2 |
| **7** | `results/trial_7_relabeled_for_training/` | Trial 6 plus `plate of food` dropped, and base boxes relabelled for training (`woman`/`boy`/`child` -> `person`, `epic games logo`/`ubereats logo` -> `overlayed text`). | base, owlv2 |

Trial 1 is the baseline and is never overwritten. Everything that differs between the trials is in
`prompts.py` (`TRIALS`, `REMOVED_TRIAL2`, `keywords_for`, `prompts_for`); the scripts take `--trial 1|2`
(default 2) and read/write the matching results folder.

### Which labels trial 2 drops

- **Both models:** `basketball player`, `emoji`, `action figure`, `astronaut`.
- **Base only:** `gyarados`, `man`.
- **OWLv2 only:** `man`, `woman`, `boy`, `child` (keep `person`); the logo labels `channel logo`, `youtube logo`,
  `google logo`, `postmates logo`, `sticker`, `ubereats logo`, `epic games logo`, `team logo`, `doordash logo`;
  `pixel art`, `dollar sign`, `demon`, `drawn monster`, `goku`, `dragon ball character`, `pokemon`;
  `ear protection`, `headphones`, `phone`, `smartphone`, `camera`, `lens`; `jersey`, `question mark`;
  `video game screenshot`, `money`, `armor suit`, `iron man suit`.
- **Kept on purpose:** `anime character`, `cartoon character`, `flames`.

Not part of the rerun: relabelling (`ubereats logo` as "overlayed text", `person` as `anime character` /
`cartoon character` when a character box matches). Those change labels after detection, not what the
models search for.

## Layout

```
experiments/object_detection/
  prompts.py            keyword lists, trial definitions
  run_baseline.py       Grounding DINO tiny/base      (--trial, --models)
  run_owlv2.py          OWLv2                         (--trial)
  evaluate.py           image-level mAP, F1, bootstrap (--trial)
  draw_boxes.py         annotated images              (--trial, --models)
  build_ground_truth.py, ground_truth.csv
  eda_base_owlv2.ipynb        EDA of trial 1: overlaps, people labels, containment (label removals applied)
  eda_overlap_examples.ipynb  EDA of trial 1: example images for each overlapping pair (unfiltered)
  results/
    trial_1_all_labels/     base/ owlv2/ tiny/  per_keyword_ap.csv  annotated/ annotated_owlv2/  mlflow.db
    trial_2_pruned_labels/  base/ owlv2/        per_keyword_ap.csv  annotated/  mlflow.db
```

Each model folder holds `detections.csv` (one row per box and keyword), `keyword_scores.csv` (best
score per keyword per image, used for mAP) and `run_id.txt` (MLflow run).

## Reproduce (compviz venv)

```
python experiments/object_detection/run_owlv2.py --trial 2
python experiments/object_detection/run_baseline.py --trial 2 --models base
python experiments/object_detection/evaluate.py --trial 2
python experiments/object_detection/draw_boxes.py --trial 2
```

The run scripts use CUDA if available, then an Intel XPU, then the CPU.

## Comparing trials

In trial 2 the models search for different keyword lists, so `evaluate.py` scores each model on the
keywords it searched for and prints `mAP_common`, the mAP over the keywords every model searched for.
Use `mAP_common` for a head-to-head comparison. Trial 2 mAP over its own keywords is not directly
comparable with trial 1 mAP, because several removed labels (for example `pokemon`, `phone`,
`headphones`, `money`) had high AP in trial 1.

## Results

Image-level mAP against `ground_truth.csv` (100 images; run on an Intel Arc B580 via XPU):

| | Base | OWLv2 |
|---|---|---|
| Trial 1: mAP, all 153 keywords | 0.542 | 0.719 |
| Trial 2: mAP, own keywords (base 147, OWLv2 117) | 0.552 | 0.739 |
| Trial 2: `mAP_common`, the 116 keywords both searched | 0.600 | 0.743 |
| Trial 1 vs 2 on the 103 keywords scored in both trials | 0.599 -> 0.600 | 0.743 -> 0.743 |
| Trial 2: micro F1 | 0.413 | 0.421 |
| Trial 2: seconds per image | 3.7 | 0.34 |

- OWLv2 beats base in trial 2 as well: 95% bootstrap interval of the mAP difference is [+0.071, +0.189].
- Removing keywords did not change how well the kept keywords score (last-but-two row), so the pruning
  does not hurt the labels that stay. The higher trial 2 numbers come from dropping low-AP keywords,
  not from better detection.
- Per-keyword AP is in `results/<trial folder>/per_keyword_ap.csv`; annotated images are in
  `results/<trial folder>/annotated/` (`compare/` has base on the left and OWLv2 on the right in trial 2).


## Trial 3 (inner boxes dropped)

`python experiments/object_detection/drop_inner_boxes.py`, then `evaluate.py --trial 3` and `draw_boxes.py --trial 3`.

- `cartoon character`, `anime character`, `dragon ball character`, `pixel art` and `dollar sign` are dropped as
  labels (detections, scores and ground truth), so their boxes are not outer boxes either.
- Every box inside a larger box of the same model is dropped (at least 0.9 inside, IoU below 0.8).
- The ground truth has no boxes, so it is filtered with the detections as a proxy: a label is removed
  from an image when it has boxes there (either model) and all of them are inner boxes. The filtered
  copy is `results/trial_3_no_inner_boxes/ground_truth.csv` (660 -> 344 rows); `ground_truth.csv` is untouched.
  Labels dropped most: hair 56, head 53, hand 43, beard 21, glasses 17.

| Trial 2 vs 3 | Base | OWLv2 |
|---|---|---|
| Boxes (trial 3 also without the dropped labels above) | 2003 -> 424 | 3930 -> 614 |
| mAP, own keywords | 0.552 -> 0.498 | 0.739 -> 0.594 |
| `mAP_common` | 0.600 -> 0.561 | 0.743 -> 0.596 |
| Micro F1 | 0.413 -> 0.338 | 0.421 -> 0.415 |

Scoring trial 3 against the unfiltered ground truth gave much lower mAP, because labels that only appear
inside a bigger box were still counted. Trial 3 scores use a different ground truth from trials 1 and 2,
so they are not directly comparable. The OWLv2 minus base mAP difference is within noise
(95% interval -0.10 to +0.14).

## Trial 4 (only inner boxes of `hand` and `head` dropped)

`python experiments/object_detection/drop_inner_boxes.py --trial 4`, then `evaluate.py --trial 4` and
`draw_boxes.py --trial 4`. Same containment rule, cartoon/anime character dropped, ground truth filtered
the same way (660 -> 562 rows, in `results/trial_4_inner_of_hand_head/ground_truth.csv`).

| Trial 4 | Base | OWLv2 |
|---|---|---|
| Boxes | 1558 -> 1244 | 3804 -> 3322 |
| mAP, own keywords | 0.540 | 0.724 |
| `mAP_common` | 0.582 | 0.729 |
| Micro F1 | 0.412 | 0.398 |

OWLv2 minus base mAP: +0.07 to +0.20 (significant). OWLv2 recall 0.92, base 0.59.

Trial 4 box counts start after the label drops (trial 2: base 2003 -> 1558, OWLv2 3930 -> 3804).

## Trial 5 (epic games logo takes precedence)

`python experiments/object_detection/drop_inner_boxes.py --trial 5`, then `draw_boxes.py --trial 5`.
Outer boxes are `hand`, `head` and `epic games logo`; a different label that is at least 0.9 inside an
`epic games logo` is dropped whatever the IoU. A `red arrow` that is almost exactly an `ubereats logo` or `epic games logo` box (IoU 0.8 or more) wins and the logo is dropped; a `red arrow` clearly inside such a logo (at least 0.9 inside) is dropped instead (trials 5 to 7). An `ubereats logo` that overlaps an `epic games logo` is dropped too. Also dropped as labels: exclamation mark, youtube logo,
google logo, border outline, red circle, doordash logo, iron man suit, playstation logo, armor suit,
nintendo switch, toy figures, sticker. Ground truth filtered the same way (660 -> 550 rows).

## Trial 6 (more labels dropped)

`python experiments/object_detection/drop_inner_boxes.py --trial 6`, then `draw_boxes.py --trial 6`. Trial 5 rules plus
these dropped labels: video game screenshot, petri dish, paint splatter, 3D printed part, question mark,
briefcase of cash, speech bubble, postmates logo, team logo, thumbs up icon, thumbs down icon.
Ground truth filtered the same way (660 -> 536 rows).

## Trial 7 (relabelled for training)

`python experiments/object_detection/drop_inner_boxes.py --trial 7`, then `draw_boxes.py --trial 7`. Trial 6 rules, plus
`plate of food` dropped. After all filtering, base `detections.csv` is relabelled: woman, boy and child become `person`,
epic games logo and ubereats logo become `overlayed text` (the old name stays in the `original_label` column).
`keyword_scores.csv` and the ground truth keep the original labels, so metrics for trial 7 are not meaningful.
Same-label duplicates (about 57 pairs at IoU 0.8 or more) are not merged yet.

## Trial 8 (logos only)

`python experiments/object_detection/run_baseline.py --trial 8 --models base`, then `draw_boxes.py --trial 8 --models base`.
Grounding DINO base searches the 100-image subset for only `epic games logo` and `ubereats logo` (one prompt,
`prompts.LOGOS_ONLY`), default thresholds (box 0.30, text 0.25), raw detections with no box filtering. Output in
`results/trial_8_logos_only/`.

| Label | Boxes | Images with a box | Mean score | Max score |
|---|---|---|---|---|
| epic games logo | 183 | 92 | 0.37 | 0.63 |
| ubereats logo | 163 | 89 | 0.35 | 0.51 |

Both labels fire on almost every image at low scores, so the two prompts are probably not separating the logos well.

## Labelling the full dataset

`label_dataset.py` pseudo-labels the thumbnail dataset with the trial 7 pipeline (Grounding DINO base, fp32,
trial 2 keywords, then `drop_inner_boxes.apply_trial`). Only the train split is labelled.

Drive (shared drive "Computer Vision"), folder `data/`: `raw` (the scraper's per-creator folders), `labelled training`
(labelled train images), `val` and `test` (images only). The images in the last three are flat `<video_id>.jpg` files
copied inside Drive. The labels go into a new BigQuery table, `youtube_thumbnails.pseudo_labels` (one row per labelled
image, boxes as a repeated record); a local COCO json (`file_name` = `<video_id>.jpg`) is also written by `export`.

Stages: `manifest` (BigQuery `videos` table, split per creator by `published_at`: oldest 70% train, next 15% val,
newest 15% test), `download` (train thumbnails to `images/full_dataset/`, git-ignored), `label` (resumable),
`export` (COCO json per labelled split in `labeled_dataset/coco/`), `publish` (copy images into the Drive folders),
`bigquery` (load the new `pseudo_labels` table; `--dry-run`, `--replace`). Needs `client_secret*.json` in the repo folder; the logins are saved
as `token_readonly.json` and `token_upload.json` (both git-ignored). Labelling takes about 3.7 s per image (about
14 hours for the train split).

Colab: `label_dataset_colab.ipynb` runs the `download` and `label` stages on a Colab GPU and keeps its progress in a
Drive folder (see the notebook for the steps). The label stage stops after 5 errors in a row, for example when the
GPU runs out of memory, instead of skipping through the dataset.
