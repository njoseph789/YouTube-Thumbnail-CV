# Face detection and emotion: design decisions

Sections 1-7: why `scripts/face_boxes.py` uses an ensemble of detectors plus a CLIP real-vs-cartoon filter.
Face scores are against `images/face_labels.csv` (100 images in `images/labeled_subset`), at image level.
Sections 8-12: facial emotion (`emotion_bench.py`, `emotion_eval.py`, `expressiveness.py`): which model, how it was scored, consolidated categories, weak supervision, and expressiveness (arousal). Relating these features to views is not covered here.

## Goal

Face bounding boxes (x, y, w, h normalized 0-1) for thumbnails, used as training features and for Alex's generation evaluation (face placement).
Box convention: tight face, brow/hairline to chin, ear to ear, no hair.

## 1. Why an ensemble

- **No single detector won.** Candidates: YuNet, YOLOv8-face, SCRFD, MTCNN. Best single-detector F1 on `has_real_face` (best cutoff each): MTCNN@0.9 0.953, SCRFD@0.7 0.952, YuNet@0.7 0.948, YOLO@0.7 0.935. Differences are about one image.
- **Their weaknesses differ.** MTCNN: best recall, more false positives at low cutoffs. YOLO and SCRFD: precise but miss real faces at the cutoffs that keep precision high. YuNet: most false positives.
- **Agreement is informative.** A box found by 2+ detectors is much more likely a real face. Vote count also lets us review uncertain boxes (1-2 votes) first.
- **Result.** Ensemble at 2+ votes beat the best single detector on `has_face` (F1 0.959 vs 0.940, YOLO@0.3).

## 2. Why six detectors (animeface, gdino added)

The original four are trained on human faces and missed stylized faces (anime, 3D characters, cartoons) that the labels count as `has_face=1`.

- Added `animeface` (YOLOv8 anime-face model, Fuyucchi/yolov8_animeface) and `gdino` (Grounding DINO tiny, prompt "a face. a cartoon face. an anime face.").
- `has_face` missed faces at 2+ votes: 7 -> 4 (found 67 -> 70 of 74), false positives 1 -> 2.
- `gdino` is too noisy alone (at 0.3: all 74 faces found but 25 false positives; at 0.5 only 24 of 74 found). Kept only as one vote, cutoff 0.5.

## 3. Why a CLIP real-vs-cartoon filter

Detectors cannot tell real from cartoon faces, so adding cartoon-capable detectors lowers precision against `has_real_face` (false positives 4 -> 8 at 2+ votes).

- Zero-shot CLIP (ViT-B/32) scores each box crop: real-face prompts vs cartoon/illustration prompts, `p_real`, `is_real = p_real >= 0.3`.
- A first version (one real prompt vs three cartoon prompts in a single softmax) rejected too many real faces (F1 0.785 at 0.5). Grouping the prompts fixed it.
- Final: `has_real_face` F1 0.962 (63 of 65 found, 3 false positives). Stable for cutoffs 0.2-0.6 (F1 0.955-0.962).
- `faces_final.csv` keeps all boxes and flags `is_real`, so the team can choose the "any face" or "real face only" definition by filtering.

## 4. Box quality

A manual review of 36 boxes (all boxes with fewer than 4 votes or marked non-real, plus a random sample) found them tight and consistent. Image-level labels do not measure box position, so this is a spot check, not a metric.

## 5. Why SCRFD was dropped for the full run

SCRFD was the slowest detector (about 0.8 s per image on CPU; Colab's ONNX runtime had no GPU provider) and mostly redundant: it agrees with YuNet on 93% of images.

- On the 3,000-image sample, removing SCRFD changed the ensemble's any-face decision on 13 of 3,000 images (0.4%).
- On the held-out set (section 6), results were identical with and without it.
- The full run therefore uses five detectors: YuNet, YOLOv8-face, MTCNN, anime-face YOLOv8, Grounding DINO (2+ votes, then the CLIP filter).

## 6. Held-out check

50 images not in `labeled_subset`, spread across channels, labeled by hand (`has_face`, `has_real_face`) before any detector ran. 33 have a face of any kind; 25 have a real face. Settings were frozen (no retuning).

| Task | Result |
|---|---|
| Real face, ensemble (2+ votes) + CLIP filter at 0.3 | F1 0.960 (precision 0.96, recall 0.96; 24 of 25 found, 1 false positive) |
| Real face, ensemble only | F1 0.906 (4 false positives; the filter removes 3) |
| Any face, ensemble (2+ votes) | F1 0.918 (precision 1.00, recall 0.85; 28 of 33 found, 0 false positives) |

The 100-image subset gave 0.962 (real face) and 0.959 (any face), so real-face accuracy held up. Any-face recall was lower on this sample (5 misses of 33, probably stylized faces). With 50 images, one image moves F1 by about 3-4 points; this rules out a collapse in accuracy but cannot separate small differences.

## 7. Full-dataset run (18,768 images in `data/raw`)

- Ensemble finds a face of any kind in 61.6% of images (11,568 images, 21,116 boxes, 1.13 faces per image on average).
- 50.5% of images (9,482) have at least one box marked real; 11.1% (2,086) have only non-real (stylized) faces; 38.4% have no detected face.
- The 3,000-image sample estimated 62.5% (any face) and 49.7% (real face), channel-weighted, so the sample estimate held.
- The four real-face detectors agree with each other on 89-92% of images; Grounding DINO agrees at about 44% and acts only as a supporting vote.
- 24.7% of images are "uncertain" (a box with exactly 2 votes, or detections that did not reach 2 votes). Most uncertain channels: Domics, Scamboli Reviews, Casually Explained, Summoning Salt, EmpLemon (stylized or animated).
- Two channels make up 31% of the data (Nanogenix 3,538 images, Ironcane 2,199), so models trained on it will mostly reflect those channels.
- No accuracy figure exists for the full set (no labels); the held-out check above is the accuracy estimate.

## 8. Emotion: which model

Benchmark: 60 real-face crops spread across channels (`emotion_bench.py crops`), labeled by hand before seeing any prediction: one of 7 classes (angry, disgust, fear, happy, neutral, sad, surprise), plus `intensity` (low/medium/high) and `strain` (0/1). 47 had a usable class label: happy 16, neutral 16, surprise 6, disgust 4, fear 3, sad 1, angry 1. Majority-class baseline accuracy is 0.34.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| CLIP zero-shot | 0.298 | 0.217 |
| DeepFace (FER2013) | 0.255 | 0.175 |
| HSEmotion (AffectNet) | 0.553 | 0.424 |
| **HSEmotion-VA** (AffectNet, multi-task) | **0.638** | **0.456** |

- **Chosen: `hsemotion_va`.** It is the only candidate clearly above the baseline, and it also outputs continuous valence and arousal, which are more robust than the 7-class label. CLIP and DeepFace are at or below the baseline.
- **Arousal tracks the hand-labeled intensity:** mean arousal 0.11 / 0.21 / 0.53 for low / medium / high (n = 29 / 22 / 9), Spearman 0.36. Strained faces average 0.37 vs 0.20 (only 5 strained crops).
- **Plain `hsemotion` is not statistically worse** (accuracy diff -0.08, 95% CI [-0.21, +0.04]); the VA version is kept for the arousal/valence outputs.
- The model is accurate for happy and neutral. Rare classes have 1-6 crops each, so per-class accuracy for them is not reliable.
- Setup: HSEmotion's pickled timm models need `timm==0.9.16` and a `torch.load(weights_only=False)` patch (both handled in `emotion_bench.py`).

## 9. Emotion: similarity-aware scoring and consolidated categories

Plain accuracy treats all mistakes equally. `emotion_eval.py` places each emotion on a valence/arousal plane (approximate Russell-circumplex positions, editable in `VA`), and a miss costs the distance between true and predicted emotion (0 = perfect, 1 = worst). Skill = 1 - cost / cost of the best constant guess.

| Model | Cost [95% CI] | Skill | Top-2 accuracy |
|---|---|---|---|
| CLIP | 0.359 | -0.08 | 0.55 |
| DeepFace | 0.421 | -0.26 | 0.40 |
| HSEmotion | 0.244 [0.16, 0.33] | 0.27 | 0.77 |
| **HSEmotion-VA** | **0.178 [0.12, 0.25]** | **0.47** | **0.77** |

- `hsemotion_va`'s errors are cheap: 0.64 accuracy, but when wrong it is usually wrong toward a nearby emotion.
- CLIP and DeepFace are worse than always guessing the best single emotion (negative skill), so they are not useful as is.
- **Consolidated categories** (`coarse4`: positive / neutral / negative / surprise; `quad5`: positive / neutral / surprise / neg_high (angry, fear) / neg_low (sad, disgust)).
  - Summing the 7 probabilities within a group and taking the argmax gave 0.574 (`coarse4`) and 0.638 (`quad5`) for `hsemotion_va`, below or equal to the 7-class accuracy. Summing favors groups with many classes.
  - Mapping the 7-class argmax into the group gives 0.702 (`coarse4`) and 0.681 (`quad5`), computed by hand from the confusion matrix; the script currently reports only the summed version. Use the argmax mapping.

## 10. Emotion: weak supervision (model ensemble)

Treated HSEmotion, HSEmotion-VA, DeepFace and CLIP as noisy labelers and combined them without using the hand labels (mean probability, majority vote, Dawid-Skene EM), then scored against the 47 hand labels.

| Combination | Accuracy |
|---|---|
| Mean probability | 0.468 |
| Vote | 0.532 |
| Dawid-Skene | 0.553 (macro-F1 0.27: collapses rare classes) |
| `hsemotion_va` alone | 0.638 |

- No ensemble beat `hsemotion_va`. Mean probability was significantly worse (accuracy diff -0.17, 95% CI [-0.30, -0.02]); vote and Dawid-Skene were lower but not distinguishable from it.
- Reason: two of the four labelers are at or below baseline, and 47 labels cannot estimate how much to trust each one. A fair test needs labelers of comparable quality.
- The ensemble exists only on the benchmark crops; DeepFace and CLIP were not run on all faces.

## 11. Emotion: expressiveness as deviation from neutral

Specific classes are hard to validate (sad, angry, fear and disgust have 1-3 hand labels each), so `expressiveness.py` scores overall expressiveness instead, using the existing `hsemotion_va` outputs. Candidates: `not_neutral` (1 - p_neutral), `va_dist` (distance from the neutral point on the valence/arousal plane), `chan_dev` (distance from the channel's median face, to remove each creator's resting look), `combo` (mean of rank-normalised scores), and plain `arousal`. Validation is Spearman against the hand-labeled intensity (low/medium/high), 57 crops:

| Score | rho | 95% CI |
|---|---|---|
| arousal | +0.37 | [+0.13, +0.58] |
| not_neutral | +0.32 | [+0.09, +0.54] |
| va_dist | +0.32 | [+0.03, +0.54] |
| combo | +0.32 | [+0.06, +0.55] |
| chan_dev (48 crops) | +0.24 | [-0.07, +0.55] |

No score is distinguishable from another at this sample size. Decision: use `arousal` as the expressiveness measure, since it is the highest point estimate and the simplest. The per-channel baseline did not help and drops channels with fewer than 15 faces. Per-face scores are in `expressiveness.csv`. The correlation with labeled intensity is moderate, so this is a noisy measure.

## 12. Emotion: files and open items

- Outputs on Drive: `MyDrive/emotion_bench/` (labels, benchmark predictions, `emotion_eval_scores.csv`), `MyDrive/emotion_pilot/`, `MyDrive/emotion_holdout/` (`emotions_hsemotion_va.csv`: p_<class>, pred, conf, valence, arousal per face; together they cover all 16,920 real faces).
- Unexplained: every predicted-class count in the 2,121-face pilot is a multiple of 3. The checked output has no duplicate rows and no repeated values, so it looks harmless, but the cause was not found.
- `emotion_eval.py` now reports argmax-mapped category accuracy (default) alongside the summed-probability version (`*_sum_acc`), and includes the weak-supervision ensembles (sections 9 and 10).

## Caveats

- Cutoffs (`ENS_THR` in the script, `--real-thr 0.3`) were chosen on the 100-image subset; the held-out check (section 6) agrees but is small (50 images, wide uncertainty).
- On 100 images, one image is about 1.5 F1 points; gains between options are small.
- A bug where `faces_final.csv` was counted as a voter inflated an intermediate ensemble result; fixed (only per-detector CSVs vote). Results here are from after the fix.
- Label questions are in `LABEL_NOTES.md`.
- `animeface` weights are AGPL-3.0.
- Emotion benchmark: only 47 labeled crops, so one crop is about 2 accuracy points and differences under about 8 points are not distinguishable. `hsemotion_va` was chosen using these same labels, so its scores are optimistic.
- Emotion measure is noisy (arousal vs hand-labeled intensity r = 0.36), which would shrink any true correlation with a downstream target.
- The valence/arousal positions behind the similarity cost are approximate and editable (`VA` in `emotion_eval.py`).
