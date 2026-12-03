# Object detection experiments

Open-vocabulary detectors (Grounding DINO tiny/base, OWLv2) run over the 100-image labeled subset
(`images/labeled_subset`) and scored against `ground_truth.csv`.

## Trials

| Trial | Folder | What changed | Models |
|---|---|---|---|
| **1** | `results/trial_1_all_labels/` | Every keyword in `prompts.KEYWORDS` (153) for every model. | tiny, base, owlv2 |
| **2** | `results/trial_2_pruned_labels/` | Labels the EDA found redundant or unreliable are no longer searched for (`prompts.REMOVED_TRIAL2`): base 147 keywords, OWLv2 117. | base, owlv2 |
| **3** | `results/trial_3_no_inner_boxes/` | Trial 2 detections with every box dropped that sits inside a larger box of the same model (`drop_inner_boxes.py`; at least 0.9 of its area inside, IoU below 0.8). No model rerun. | base, owlv2 |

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

| Trial 3 vs trial 2 | Base | OWLv2 |
|---|---|---|
| Boxes | 2003 -> 528 | 3930 -> 665 |
| mAP, own keywords | 0.552 -> 0.411 | 0.739 -> 0.364 |
| `mAP_common` | 0.600 -> 0.459 | 0.743 -> 0.362 |
| Micro F1 | 0.413 -> 0.191 | 0.421 -> 0.298 |

mAP falls because a keyword that only appears inside a larger box (glasses, beard, finger, hand) is
no longer detected in that image. OWLv2 loses more, since it labels many parts. Image-level scoring
does not reward keeping only the outer box.
