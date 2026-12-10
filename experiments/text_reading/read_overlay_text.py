"""Read the overlay text inside the `overlayed text` boxes with Florence-2 OCR.

The boxes come from the object detection pipeline (trial 7 relabels `epic games logo` and
`ubereats logo` to `overlayed text`, see experiments/object_detection/README.md). Each box is
cropped with a small padding and passed to Florence-2's `<OCR_WITH_REGION>` task on its own, so the model only
reads the bounded overlay text and not background text elsewhere in the thumbnail.

Input is either a detections CSV (trial folder format: image, label, score, x1, y1, x2, y2, ...) or
a COCO json written by label_dataset.py export (file_name, bbox = [x, y, w, h], category names).

Outputs (in --out):
* overlay_text_boxes.csv   - one row per box: image, box_id, det_score, x1..y2 (pixels),
                             x1_norm..y2_norm, original_label, text (lines joined with spaces),
                             lines (joined with " / "), n_lines, ocr_conf, n_chars, n_words
                             (+ crop_file with --save-crops)
* crops/                   - with --save-crops or --crops-only: every box crop as
                             <image stem>__<box_id>.png, exactly what the OCR model sees
* overlay_text_crops.csv   - with --crops-only: the box table with crop_file, no OCR columns
* overlay_text_images.csv  - one row per image: n_boxes, n_boxes_read (text found, ocr_conf >=
                             --min-conf, repeated text counted once), text (boxes read top-to-bottom,
                             left-to-right, joined with " | "), n_chars, n_words, text_area_frac
                             (union of read boxes)

ocr_conf is the geometric mean of the text tokens' probabilities (location tokens left out); it is
0 when no text is found and low when a box holds no real text (a mislabelled arrow or logo).

Needs transformers with native Florence-2 support (Florence2ForConditionalGeneration, the
florence-community checkpoints); tested with transformers 5.25 and torch 2.15.

Usage (compviz venv):
    python experiments/text_reading/read_overlay_text.py --limit 5
    python experiments/text_reading/read_overlay_text.py --model large
    python experiments/text_reading/read_overlay_text.py --crops-only   # just the crops, no OCR
    python experiments/text_reading/read_overlay_text.py --coco labeled_dataset/coco/train.json \
        --images images/full_dataset --out labeled_dataset/overlay_text
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Florence2ForConditionalGeneration

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

DEFAULT_DETECTIONS = (REPO / "experiments" / "object_detection" / "results"
                      / "trial_7_relabeled_for_training" / "base" / "detections.csv")
DEFAULT_IMAGES = REPO / "images" / "labeled_subset"
DEFAULT_OUT = HERE / "results"
MODEL_IDS = {
    "base": "florence-community/Florence-2-base",
    "large": "florence-community/Florence-2-large",
}
TASK = "<OCR_WITH_REGION>"  # plain <OCR> runs lines together ("fromthe inside out")
TEXT_LABEL = "overlayed text"
BOX_COLS = ["image", "box_id", "det_score", "x1", "y1", "x2", "y2",
            "x1_norm", "y1_norm", "x2_norm", "y2_norm", "img_w", "img_h", "original_label"]


def pick_device():
    """cuda if available, else Intel xpu, else cpu (same as run_baseline.py)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


# ----------------------------------------------------------------------------- boxes
def boxes_from_detections(path, label):
    d = pd.read_csv(path)
    d = d[d.label == label].copy()
    if "original_label" not in d:
        d["original_label"] = d.label
    d = d.rename(columns={"score": "det_score"})
    d["box_id"] = d.groupby("image").cumcount()
    return d[BOX_COLS].reset_index(drop=True)


def boxes_from_coco(path, label):
    coco = json.loads(Path(path).read_text(encoding="utf-8"))
    cat_ids = {c["id"] for c in coco["categories"] if c["name"] == label}
    if not cat_ids:
        sys.exit(f"category {label!r} not in {path}")
    imgs = {i["id"]: i for i in coco["images"]}
    rows = []
    for a in coco["annotations"]:
        if a["category_id"] not in cat_ids:
            continue
        im = imgs[a["image_id"]]
        x, y, w, h = a["bbox"]
        W, H = im["width"], im["height"]
        rows.append({
            "image": im["file_name"], "det_score": a.get("score", 1.0),
            "x1": x, "y1": y, "x2": x + w, "y2": y + h,
            "x1_norm": x / W, "y1_norm": y / H, "x2_norm": (x + w) / W, "y2_norm": (y + h) / H,
            "img_w": W, "img_h": H, "original_label": a.get("original_label", label),
        })
    d = pd.DataFrame(rows, columns=[c for c in BOX_COLS if c != "box_id"])
    d["box_id"] = d.groupby("image").cumcount()
    return d[BOX_COLS]


def crop_name(r):
    """File name of a box's crop: <image stem>__<box_id>.png."""
    return f"{Path(r.image).stem}__{r.box_id}.png"


def iter_crops(boxes, image_dir, pad):
    """(row, crop) for every box; boxes of one image are consecutive, so one image is kept open."""
    cached, img = None, None
    for r in boxes.itertuples():
        if r.image != cached:
            cached, img = r.image, Image.open(image_dir / r.image).convert("RGB")
        yield r, crop(img, r, pad)


def crop(img, r, pad):
    """Box crop, padded by `pad` x the box's shorter side so edge letters are not clipped."""
    p = pad * min(r.x2 - r.x1, r.y2 - r.y1)
    W, H = img.size
    return img.crop((max(0, r.x1 - p), max(0, r.y1 - p), min(W, r.x2 + p), min(H, r.y2 + p)))


# ----------------------------------------------------------------------------- OCR
class FlorenceOCR:
    def __init__(self, model_id, device):
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            model_id, dtype=self.dtype).to(device).eval()

        tok = self.processor.tokenizer
        # ocr_conf only counts text tokens: not padding, <s>/</s> or the <loc_*> line coordinates
        self.skip_ids = torch.tensor(sorted(
            {tok.pad_token_id, tok.bos_token_id, tok.eos_token_id}
            | {i for t, i in tok.get_vocab().items() if t.startswith("<loc_")}), device=device)

    @torch.no_grad()
    def __call__(self, crops, num_beams=3):
        """[(lines, ocr_conf)] for a batch of PIL crops; lines are top-to-bottom text lines."""
        inputs = self.processor(text=[TASK] * len(crops), images=crops, return_tensors="pt")
        out = self.model.generate(
            input_ids=inputs["input_ids"].to(self.device),
            pixel_values=inputs["pixel_values"].to(self.device, self.dtype),
            max_new_tokens=256, num_beams=num_beams, do_sample=False,
            output_scores=True, return_dict_in_generate=True,
        )
        logp = self.model.compute_transition_scores(
            out.sequences, out.scores, out.get("beam_indices"), normalize_logits=num_beams == 1)
        gen = out.sequences[:, -logp.shape[1]:]
        results = []
        for seq, lp, g in zip(out.sequences, logp, gen):
            seq = seq[seq != self.processor.tokenizer.pad_token_id]
            raw = self.processor.batch_decode(seq[None], skip_special_tokens=False)[0]
            lines = self.processor.post_process_generation(raw, task=TASK, image_size=(1, 1))[TASK]["labels"]
            lines = [" ".join(s.replace("</s>", "").replace("<s>", "").split()) for s in lines]
            lines = [s for s in lines if s]
            keep = ~torch.isin(g, self.skip_ids)
            conf = float(lp[keep].float().mean().exp()) if lines and keep.any() else 0.0
            results.append((lines, round(conf, 4)))
        return results


# ----------------------------------------------------------------------------- summary
def union_area(boxes):
    """Area of the union of normalized (x1, y1, x2, y2) boxes, on a 200 x 200 grid."""
    grid = np.zeros((200, 200), bool)
    for x1, y1, x2, y2 in boxes:
        grid[int(y1 * 200):int(np.ceil(y2 * 200)), int(x1 * 200):int(np.ceil(x2 * 200))] = True
    return grid.mean()


def summarize(boxes, all_images, min_conf):
    read = boxes[(boxes.n_chars > 0) & (boxes.ocr_conf >= min_conf)]
    rows = []
    for image in all_images:
        g = read[read.image == image].sort_values(["y1_norm", "x1_norm"])
        area = union_area(g[["x1_norm", "y1_norm", "x2_norm", "y2_norm"]].to_numpy()) if len(g) else 0.0
        # duplicate detector boxes (trial 7 does not merge them) read the same text twice
        g = g[~g.text.str.lower().duplicated()]
        rows.append({
            "image": image,
            "n_boxes": int((boxes.image == image).sum()),
            "n_boxes_read": len(g),
            "text": " | ".join(g.text),
            "n_chars": int(g.n_chars.sum()),
            "n_words": int(g.n_words.sum()),
            "text_area_frac": round(float(area), 4),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--detections", type=Path, default=DEFAULT_DETECTIONS, help="detections CSV (trial format)")
    src.add_argument("--coco", type=Path, help="COCO json from label_dataset.py export")
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--label", default=TEXT_LABEL, help="box label to read")
    ap.add_argument("--model", choices=MODEL_IDS, default="base")
    ap.add_argument("--pad", type=float, default=0.1, help="padding as a fraction of the box's shorter side")
    ap.add_argument("--min-conf", type=float, default=0.5, help="ocr_conf below this is not counted in the image summary")
    ap.add_argument("--beams", type=int, default=3, help="beam search width (1 = greedy, faster)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, help="only the first N images that have text boxes")
    ap.add_argument("--save-crops", action="store_true", help="also save every box crop to <out>/crops/")
    ap.add_argument("--crops-only", action="store_true",
                    help="only save the crops (and overlay_text_crops.csv), no OCR and no model download")
    args = ap.parse_args()

    if args.coco:
        boxes = boxes_from_coco(args.coco, args.label)
        all_images = [i["file_name"] for i in json.loads(args.coco.read_text(encoding="utf-8"))["images"]]
    else:
        boxes = boxes_from_detections(args.detections, args.label)
        all_images = sorted(pd.read_csv(args.detections, usecols=["image"]).image.unique())
    if args.limit:
        keep = boxes.image.drop_duplicates().head(args.limit)
        boxes = boxes[boxes.image.isin(keep)].reset_index(drop=True)
        all_images = list(keep)
    print(f"{len(boxes)} {args.label!r} boxes in {boxes.image.nunique()} images")
    boxes = boxes.sort_values(["image", "box_id"], kind="stable").reset_index(drop=True)

    crop_dir = args.out / "crops"
    if args.save_crops or args.crops_only:
        crop_dir.mkdir(parents=True, exist_ok=True)
        boxes["crop_file"] = [f"crops/{crop_name(r)}" for r in boxes.itertuples()]
    if args.crops_only:
        for r, c in tqdm(iter_crops(boxes, args.images, args.pad), total=len(boxes), unit="box"):
            c.save(crop_dir / crop_name(r))
        boxes.to_csv(args.out / "overlay_text_crops.csv", index=False)
        print(f"{len(boxes)} crops -> {crop_dir} (index: {args.out / 'overlay_text_crops.csv'})")
        return

    device = pick_device()
    ocr = FlorenceOCR(MODEL_IDS[args.model], device)
    print(f"{MODEL_IDS[args.model]} on {device}")

    lines, confs = [], []
    t0 = time.perf_counter()
    crops = []

    def flush():
        for box_lines, conf in ocr(crops, args.beams):
            lines.append(box_lines)
            confs.append(conf)
        crops.clear()

    for r, c in tqdm(iter_crops(boxes, args.images, args.pad), total=len(boxes), unit="box"):
        if args.save_crops:
            c.save(crop_dir / crop_name(r))
        crops.append(c)
        if len(crops) == args.batch_size:
            flush()
    if crops:
        flush()
    dt = time.perf_counter() - t0

    boxes = boxes.assign(text=[" ".join(ls) for ls in lines], lines=[" / ".join(ls) for ls in lines],
                         n_lines=[len(ls) for ls in lines], ocr_conf=confs)
    boxes["n_chars"] = boxes.text.str.replace(" ", "").str.len()
    boxes["n_words"] = boxes.text.str.split().str.len().fillna(0).astype(int)
    for c in ["x1", "y1", "x2", "y2"]:
        boxes[c] = boxes[c].round(1)
    for c in ["x1_norm", "y1_norm", "x2_norm", "y2_norm"]:
        boxes[c] = boxes[c].round(5)

    args.out.mkdir(parents=True, exist_ok=True)
    boxes.to_csv(args.out / "overlay_text_boxes.csv", index=False)
    summary = summarize(boxes, all_images, args.min_conf)
    summary.to_csv(args.out / "overlay_text_images.csv", index=False)
    print(f"{len(boxes)} boxes in {dt:.1f} s ({dt / max(len(boxes), 1):.2f} s/box); "
          f"{(summary.n_boxes_read > 0).sum()} of {len(summary)} images have readable overlay text -> {args.out}")


if __name__ == "__main__":
    main()
