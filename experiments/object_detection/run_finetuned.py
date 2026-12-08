"""Run the fine-tuned Grounding DINO (output of train_grounding_dino.py) over the val and test thumbnails.

The label names do not fit in one 256-token prompt, so they are split over a few prompts (`label_chunks`), every
image is run once per prompt, and the detections are merged. Boxes use the same thresholds as the labelling run
(prompts.BOX_THRESHOLD and TEXT_THRESHOLD) and the output columns match raw_base_detections.csv
(without `model` and `prompt_category`), plus a per-label non-maximum suppression (`--nms`).

Resumable: finished images are listed in `<out>/finetuned_progress.txt`, so a disconnect only costs the last few.

Usage (Colab; needs the images, e.g. `label_dataset.py download --download-splits val test`):
    python experiments/object_detection/run_finetuned.py --final <OUT_DIR>/final --images /content/images \
        --out <OUT_DIR>/detections --splits val test
"""
import argparse
import csv
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision.ops import batched_nms
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import BOX_THRESHOLD, TEXT_THRESHOLD  # noqa: E402
from train_grounding_dino import label_chunks, load_coco  # noqa: E402

COLS = ["image", "label", "score", "x1", "y1", "x2", "y2", "x1_norm", "y1_norm", "x2_norm", "y2_norm", "img_w", "img_h"]


def phrase_spans(input_ids, dot_id, special_ids):
    """(start, end) token span of every phrase in a prompt like 'cat. dog.' (end exclusive)."""
    spans, start = [], None
    for i, t in enumerate(input_ids):
        if t in special_ids:
            continue
        if t == dot_id:
            if start is not None:
                spans.append((start, i))
            start = None
        elif start is None:
            start = i
    return spans


def detect(img, chunks, processor, model, device, box_thr, text_thr, nms_iou, dot_id, special_ids):
    w, h = img.size
    boxes, scores, labels = [], [], []
    for names in chunks:
        prompt = " ".join(f"{n}." for n in names)
        inputs = processor(images=img, text=prompt, return_tensors="pt").to(device)
        spans = phrase_spans(inputs["input_ids"][0].tolist(), dot_id, special_ids)
        assert len(spans) == len(names), f"prompt has {len(spans)} phrases, expected {len(names)}"
        with torch.no_grad():
            out = model(**inputs)
        probs = out.logits[0].float().sigmoid()  # (queries, tokens)
        ph = torch.stack([probs[:, a:b].max(dim=1).values for a, b in spans], dim=1)  # (queries, phrases)
        keep_q = (ph.max(dim=1).values >= box_thr).nonzero().flatten()
        for q in keep_q.tolist():
            cx, cy, bw, bh = out.pred_boxes[0, q].float().tolist()
            box = [max(cx - bw / 2, 0.0), max(cy - bh / 2, 0.0), min(cx + bw / 2, 1.0), min(cy + bh / 2, 1.0)]
            for p, name in enumerate(names):
                if ph[q, p].item() >= text_thr:
                    boxes.append(box)
                    scores.append(ph[q, p].item())
                    labels.append(name)
    if not boxes:
        return []
    b = torch.tensor(boxes)
    s = torch.tensor(scores)
    ids = {n: i for i, n in enumerate(dict.fromkeys(labels))}
    keep = batched_nms(b, s, torch.tensor([ids[n] for n in labels]), nms_iou).tolist()
    rows = []
    for k in keep:
        x1, y1, x2, y2 = boxes[k]
        rows.append([None, labels[k], f"{scores[k]:.5f}", f"{x1 * w:.1f}", f"{y1 * h:.1f}", f"{x2 * w:.1f}",
                     f"{y2 * h:.1f}", f"{x1:.5f}", f"{y1:.5f}", f"{x2:.5f}", f"{y2:.5f}", w, h])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", required=True, help="folder written by train_grounding_dino.py (OUT_DIR/final)")
    ap.add_argument("--images", required=True, help="folder with the thumbnails (<creator>/<video_id>.jpg or flat)")
    ap.add_argument("--out", required=True, help="folder for finetuned_detections.csv and the progress file")
    ap.add_argument("--manifest", default=str(HERE / "labeled_dataset" / "manifest.csv"))
    ap.add_argument("--coco", default=str(HERE / "labeled_dataset" / "coco" / "train.json"),
                    help="only used to read the label names")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--box-threshold", type=float, default=BOX_THRESHOLD)
    ap.add_argument("--text-threshold", type=float, default=TEXT_THRESHOLD)
    ap.add_argument("--nms", type=float, default=0.5, help="per-label NMS IoU; 1.0 turns it off")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (smoke test)")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.final)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.final).to(device).eval()
    tok = processor.tokenizer
    dot_id = tok.convert_tokens_to_ids(".")
    special_ids = set(tok.all_special_ids)
    _, _, names = load_coco(args.coco)
    chunks = label_chunks(names, tok)
    print(f"{len(names)} labels in {len(chunks)} prompts; device {device}")

    m = pd.read_csv(args.manifest)
    m = m[m.split.isin(args.splits)]
    images = Path(args.images)

    def path(r):
        nested = images / r.file
        return nested if nested.exists() else images / r.image

    todo = [(r.image, path(r)) for r in m.itertuples()]
    present = [(n, p) for n, p in todo if p.exists()]
    if len(present) < len(todo):
        print(f"WARNING: {len(todo) - len(present)} of {len(todo)} images are missing in {images}; skipped")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det_path, prog_path = out / "finetuned_detections.csv", out / "finetuned_progress.txt"
    done = set(prog_path.read_text(encoding="utf-8").split("\n")) if prog_path.exists() else set()
    present = [(n, p) for n, p in present if n not in done]
    if args.limit:
        present = present[: args.limit]
    print(f"{len(present)} images to run ({len(done) - 1 if done else 0} already done)")

    new_file = not det_path.exists()
    with open(det_path, "a", newline="", encoding="utf-8") as fd, open(prog_path, "a", encoding="utf-8") as fp:
        w = csv.writer(fd)
        if new_file:
            w.writerow(COLS)
        for i, (name, p) in enumerate(tqdm(present, desc="detect")):
            img = Image.open(p).convert("RGB")
            for row in detect(img, chunks, processor, model, device, args.box_threshold, args.text_threshold,
                              args.nms, dot_id, special_ids):
                row[0] = name
                w.writerow(row)
            fp.write(name + "\n")
            if (i + 1) % 20 == 0:
                fd.flush()
                fp.flush()
    print(f"detections -> {det_path}")


if __name__ == "__main__":
    main()
