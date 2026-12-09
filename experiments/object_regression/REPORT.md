# Objects, faces, emotion and overlay text vs views

**Question:** within a channel, do thumbnails with certain objects, faces, emotions or overlay text get more views
than that channel's other uploads?

**Short answer:** almost nothing does. Of 67 features, one survives FDR correction: thumbnails with a **car** get
about **24% fewer views** (95% CI −35% to −11%, q = 0.04 at detector score ≥ 0.25). It is nominally significant at
every score cutoff but loses FDR significance at 0.35 and 0.5. Faces, facial emotion, and the amount and style of overlay
text show no relationship with views that survives correction.

Taken as a whole, the thumbnail features do not predict views: on videos the model has not seen, adding objects,
faces or text to a guess of "what the channel usually gets" does not shrink the miss (×1.70 → ×1.71–1.72), and the
model calls whether a video beats its channel's usual views right 48% of the time (a coin flip: 50%).

## Data

| | |
|---|---|
| Sample | 3,804 val/test thumbnails with an eligible lift, 47 channels |
| Outcome | `lift` from D-104: log10(views) − log10(median views of the 10 uploads before and 10 after on the channel) |
| Objects | Nathan's fine-tuned Grounding DINO detections (`finetuned_detections.csv`, D-115) |
| Faces | Nick's `faces_final.csv` (full run), `is_real == 1` only |
| Emotion | Nick's `expressiveness.csv`, for the largest face in each image |
| Text | DINO's `overlayed text` boxes → Florence-2 OCR (`read_overlay_text.py`); 6,675 boxes, 3,425 images with readable text |

## Method

One feature at a time: lift and the feature are demeaned within channel, OLS, standard errors clustered by channel
(the D-104 setup). Binary features: the effect is the % difference in views between thumbnails with and without the
feature. Continuous features: % per 1 within-channel SD. Emotion features run on face images only (2,159); caps
share and punctuation run on images with read text only. Benjamini–Hochberg FDR across all features at each
detector score cutoff (0.25, 0.35, 0.5).

## Do the components predict views at all? (score ≥ 0.25)

Each component's features go into one within-channel model (`results/components_s25.csv`, from `regress.py`).

| Component | Features | Typical miss on unseen videos | Right side of the channel's usual | Real fit beats … of 2,000 scrambles |
|---|---:|---:|---:|---:|
| Channel's usual views (baseline, no thumbnail) | 0 | ×1.70 | | |
| Objects | 39 | ×1.71 | 50% | 66% |
| Faces & expression | 19 (16 in the model) | ×1.71 | 47% | 11% |
| On-screen text | 9 | ×1.71 | 47% | <1% |
| All together | 64 | ×1.72 | 48% | 22% |

- **Prediction:** 5-fold cross-validation over videos. The baseline guesses each held-out video's channel mean lift
  from the training videos; the model adds the component's within-channel OLS prediction. Typical miss = 10 to the
  mean absolute error in lift, i.e. a factor on views (×1.00 would be perfect).
- **Scrambles:** lift shuffled among each channel's own videos 2,000 times, which keeps channel size but removes any
  link between thumbnail and views; the column is the share of shuffled fits (R²) the real fit beats. A real
  component effect would beat at least 95%.
- Faces count 19 features in the per-feature tests; the middle face position on each axis and the neutral emotion are
  the left-out baselines in the joint model, so 16 enter it. Missing values (no face, no text) are set to 0 next to
  the has-face / has-text flags.

## Results per feature (score ≥ 0.25)

Top of the table, sorted by p. Full tables: `results/regression_s25.csv`, `_s35`, `_s50`.

| Feature | Images with it | % views | 95% CI | p | q |
|---|---:|---:|---|---:|---:|
| car | 107 | −23.7 | −35 to −11 | 0.0006 | **0.04** |
| lake | 67 | +27.2 | | 0.005 | 0.15 |
| arrow (not red) | 833 | −5.3 | | 0.03 | 0.60 |
| river | 65 | +19.7 | | 0.04 | 0.60 |
| largest face in right third | 714 of 2,159 | −4.8 | −9.3 to −0.1 | 0.045 | 0.60 |
| any face | 2,159 | −4.9 | −10.0 to +0.5 | 0.07 | 0.76 |
| hand area (per SD) | | +2.9 | −0.3 to +6.3 | 0.08 | 0.76 |

**Text (OCR):** nothing comes close. Having text −0.2% (CI −5.6 to +5.5), word count −0.1% per SD, all caps −2.5%,
question mark −1.3%, exclamation mark −1.9%, digits −0.5%; all p > 0.39.

**Emotion:** nothing. Arousal −0.9% per SD (CI −3.6 to +2.0), valence +1.1%, happy −0.2%, surprise −1.6%; all p > 0.45.

**Robustness to the detector score cutoff:** car is −22% at ≥ 0.35 (p = 0.003, q = 0.16) and −18% at ≥ 0.5
(p = 0.02, q = 0.90). Cars appear across many channels (Hacksmith 27, Colin Furze 12, Action Lab 6, Mark Rober 6, …),
so the result is not driven by a single channel.

## Caveats

- **Detections are not yet verified.** The agent check (D-109 to D-119) is not in yet; the car result should be
  rerun on verified boxes only when the verdicts land.
- **Correlation, not causation.** A car in the thumbnail likely marks a kind of video (builds, vehicle projects) that
  does worse than the channel's usual upload, not a thumbnail choice that costs views.
- **Small groups.** Lake, river and car have 50–110 images; their confidence intervals are wide.
- **OCR noise.** Misreads ("VOLTARE") do not affect counts much; ruler/scale hallucinations ("1/2/3/…/130") are
  dropped, and boxes with OCR confidence < 0.5 are not counted.
- 26 text boxes (23 images) had no local thumbnail and were not read.

## Reproduce

```
python experiments/object_regression/prep_ocr_input.py
python experiments/text_reading/read_overlay_text.py --detections experiments/object_regression/data/ocr_input.csv \
    --images "Thumbnail Images" --out experiments/object_regression/data/ocr
python experiments/object_regression/build_features.py
python experiments/object_regression/regress.py
```
Plots: `results_plots.ipynb` (run from `experiments/object_regression/`).
OCR needs torch + transformers with Florence-2 (about 9 minutes on an RTX 5070 Ti).
