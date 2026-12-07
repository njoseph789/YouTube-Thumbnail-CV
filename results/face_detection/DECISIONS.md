# Face detection: design decisions

Why `scripts/face_boxes.py` uses an ensemble of detectors plus a CLIP real-vs-cartoon filter.
All scores are against `images/face_labels.csv` (100 images in `images/labeled_subset`), at image level.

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

## Caveats

- Cutoffs (`ENS_THR` in the script, `--real-thr 0.3`) were chosen on the 100-image subset; the held-out check (section 6) agrees but is small (50 images, wide uncertainty).
- On 100 images, one image is about 1.5 F1 points; gains between options are small.
- A bug where `faces_final.csv` was counted as a voter inflated an intermediate ensemble result; fixed (only per-detector CSVs vote). Results here are from after the fix.
- Label questions are in `LABEL_NOTES.md`.
- `animeface` weights are AGPL-3.0.
