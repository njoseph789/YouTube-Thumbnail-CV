# Overlay text reading

`read_overlay_text.py` reads the text inside the `overlayed text` boxes from the object detection pipeline
(trial 7 relabels `epic games logo` / `ubereats logo` to `overlayed text`). Each box is cropped (padding 0.1 x
its shorter side) and read on its own with Florence-2 `<OCR_WITH_REGION>`, so only the bounded overlay text is
read, not background text elsewhere in the thumbnail.

- Input: a trial `detections.csv` (default: trial 7 base) or a COCO json from `label_dataset.py export` (`--coco`).
- `<OCR_WITH_REGION>`, not `<OCR>`: plain `<OCR>` runs lines together ("Melting ice fromthe inside out").
- Beam search (3 beams) by default; greedy (`--beams 1`) read "LAKERS" as "JAKERS".
- `ocr_conf` = geometric mean of the text tokens' probabilities (location tokens left out). Boxes below
  `--min-conf` (0.5) keep their text in `overlay_text_boxes.csv` but are not counted in `overlay_text_images.csv`.
  Below 0.5 in the first 12 images: mislabelled non-text boxes (one hallucinated "1.1.2.3..."), and scene text
  clipped by the box (a "PHILA" jersey, a cut-off "OnlyFans" logo, a painted sign).

## Outputs (`results/` by default)

| File | One row per | Columns |
|---|---|---|
| `overlay_text_boxes.csv` | box | image, box_id, det_score, x1..y2, x1_norm..y2_norm, img_w, img_h, original_label, text, lines (" / "), n_lines, ocr_conf, n_chars, n_words |
| `crops/` (`--save-crops` or `--crops-only`) | box | `<image stem>__<box_id>.png`, exactly what the OCR model sees; `crop_file` column links a CSV row to its crop |
| `overlay_text_crops.csv` (`--crops-only`) | box | the box table with `crop_file`, no OCR (no model needed) |
| `overlay_text_images.csv` | image (all images in the input, also those without text boxes) | n_boxes, n_boxes_read, text (boxes top-to-bottom joined with " \| "), n_chars, n_words, text_area_frac |

## Run (needs transformers with native Florence-2, tested on transformers 5.25, torch 2.15)

```
python experiments/text_reading/read_overlay_text.py --limit 12
python experiments/text_reading/read_overlay_text.py --model large
python experiments/text_reading/read_overlay_text.py --crops-only      # just the crops in results/crops/
python experiments/text_reading/read_overlay_text.py --save-crops      # OCR + crops
python experiments/text_reading/read_overlay_text.py --coco labeled_dataset/coco/train.json --images images/full_dataset --out labeled_dataset/overlay_text
```

Florence-2 base on CPU: about 1.9 s per box with 3 beams, batch 8.
