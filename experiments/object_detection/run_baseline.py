"""Run baseline Grounding DINO models (Hugging Face) over the labeled subset.

For every model, every image and every category prompt in prompts.py it does one
forward pass and records:

* detections.csv      - long CSV, one row per (box, keyword) above the thresholds
                        (image, model, prompt_category, label, score, x1..y2 in
                        pixels, x1_norm..y2_norm, img_w, img_h)
* keyword_scores.csv  - threshold-free score for every keyword in every image
                        (image, model, category, keyword, score). This is what
                        image-level mAP is computed from.

Each model is one MLflow run in a single experiment so results compare directly.

Trials: --trial 1 searches for every keyword in prompts.KEYWORDS (results/trial_1_all_labels);
--trial 2 (default) drops the labels the EDA found redundant or unreliable, per model
(prompts.REMOVED_TRIAL2; results/trial_2_pruned_labels).

Usage (compviz venv):
    python experiments/object_detection/run_baseline.py --limit 3 --models base
    python experiments/object_detection/run_baseline.py --trial 2 --models base
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import BOX_THRESHOLD, TEXT_THRESHOLD, TRIALS, keywords_for, prompts_for  # noqa: E402

IMAGE_DIR = HERE.parents[1] / "images" / "labeled_subset"
MODEL_IDS = {
    "tiny": "IDEA-Research/grounding-dino-tiny",
    "base": "IDEA-Research/grounding-dino-base",
}
DET_COLS = [
    "image", "model", "prompt_category", "label", "score",
    "x1", "y1", "x2", "y2",
    "x1_norm", "y1_norm", "x2_norm", "y2_norm", "img_w", "img_h",
]


def pick_device():
    """cuda if available, else Intel xpu, else cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    if device.type == "xpu":
        return torch.xpu.get_device_name(0)
    return "cpu"


def phrase_spans(input_ids, dot_id, n_expected):
    """Token spans (start, end) for each '.'-separated phrase of the prompt."""
    spans, start = [], 1  # position 0 is [CLS]
    for i, tok in enumerate(input_ids):
        if tok == dot_id:
            spans.append((start, i))
            start = i + 1
    if len(spans) != n_expected:
        raise ValueError(f"expected {n_expected} phrases, found {len(spans)}")
    return spans


def load_detector(name, device, fp16=False):
    """(processor, model, dot_id) for a Grounding DINO model."""
    model_id = MODEL_IDS[name]
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    if fp16:
        model = model.half()
    dot_id = processor.tokenizer.convert_tokens_to_ids(".")
    return processor, model, dot_id


@torch.inference_mode()
def detect_image(name, img, image_name, keywords, prompts, detector, device,
                 box_threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD, fp16=False):
    """One image, every category prompt: (det_rows, score_rows) as written to detections.csv and
    keyword_scores.csv. Shared by run_model (the labelled subset) and label_dataset.py (the full dataset)."""
    processor, model, dot_id = detector
    w, h = img.size
    det_rows, score_rows = [], []
    for cat, prompt in prompts.items():
        kws = keywords[cat]
        inputs = processor(images=img, text=prompt, return_tensors="pt").to(device)
        if fp16:
            inputs["pixel_values"] = inputs["pixel_values"].half()
        spans = phrase_spans(inputs["input_ids"][0].tolist(), dot_id, len(kws))
        out = model(**inputs)
        probs = out.logits[0].float().sigmoid()  # (queries, tokens)
        boxes = out.pred_boxes[0].float()  # (queries, 4) cx, cy, w, h normalized
        ph = torch.stack([probs[:, a:b].max(dim=1).values for a, b in spans], dim=1)

        img_scores = ph.max(dim=0).values.cpu().tolist()
        for kw, sc in zip(kws, img_scores):
            score_rows.append([image_name, name, cat, kw, f"{sc:.5f}"])

        keep = (ph.max(dim=1).values >= box_threshold).nonzero().flatten().tolist()
        for q in keep:
            cx, cy, bw, bh = boxes[q].tolist()
            xn1, yn1 = max(cx - bw / 2, 0.0), max(cy - bh / 2, 0.0)
            xn2, yn2 = min(cx + bw / 2, 1.0), min(cy + bh / 2, 1.0)
            for p, kw in enumerate(kws):
                sc = ph[q, p].item()
                if sc >= text_threshold:
                    det_rows.append([
                        image_name, name, cat, kw, f"{sc:.5f}",
                        f"{xn1 * w:.1f}", f"{yn1 * h:.1f}", f"{xn2 * w:.1f}", f"{yn2 * h:.1f}",
                        f"{xn1:.5f}", f"{yn1:.5f}", f"{xn2:.5f}", f"{yn2:.5f}", w, h,
                    ])
    return det_rows, score_rows


def run_model(name, args, device, image_paths):
    detector = load_detector(name, device, args.fp16)
    model = detector[1]
    keywords = keywords_for(name, args.trial)
    prompts = prompts_for(name, args.trial)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    det_rows, score_rows = [], []
    elapsed = 0.0
    for path in tqdm(image_paths, desc=name):
        img = Image.open(path).convert("RGB")
        sync(device)
        t0 = time.perf_counter()
        d, s = detect_image(name, img, path.name, keywords, prompts, detector, device,
                            args.box_threshold, args.text_threshold, args.fp16)
        det_rows += d
        score_rows += s
        sync(device)
        elapsed += time.perf_counter() - t0

    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    del model, detector
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return det_rows, score_rows, elapsed, peak_gb


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    import mlflow  # only needed here, so label_dataset.py (and Colab) can import this file without it
    from tracking import setup_mlflow

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["tiny", "base"], choices=list(MODEL_IDS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (smoke test)")
    ap.add_argument("--fp16", action="store_true", help="half precision (less GPU memory)")
    ap.add_argument("--box-threshold", type=float, default=BOX_THRESHOLD)
    ap.add_argument("--text-threshold", type=float, default=TEXT_THRESHOLD)
    ap.add_argument("--trial", type=int, default=2, choices=list(TRIALS),
                    help="1 = all keywords, 2 = pruned keywords (default)")
    ap.add_argument("--out", type=Path, default=None, help="default: results/<trial folder>")
    ap.add_argument("--experiment", default=None, help="default: the trial folder name")
    args = ap.parse_args()
    if args.out is None:
        args.out = HERE / "results" / TRIALS[args.trial]
    if args.experiment is None:
        args.experiment = TRIALS[args.trial]

    device = pick_device()
    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))[: args.limit]
    setup_mlflow(args.out, args.experiment)
    gpu = device_name(device)
    print(f"device={gpu}  images={len(image_paths)}  models={args.models}  fp16={args.fp16}")

    for name in args.models:
        det_rows, score_rows, elapsed, peak_gb = run_model(name, args, device, image_paths)
        model_dir = args.out / name
        model_dir.mkdir(exist_ok=True)
        det_csv, score_csv = model_dir / "detections.csv", model_dir / "keyword_scores.csv"
        write_csv(det_csv, DET_COLS, det_rows)
        write_csv(score_csv, ["image", "model", "category", "keyword", "score"], score_rows)

        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({
                "model": name,
                "model_id": MODEL_IDS[name],
                "box_threshold": args.box_threshold,
                "text_threshold": args.text_threshold,
                "n_images": len(image_paths),
                "trial": args.trial,
                "n_keywords": sum(len(k) for k in keywords_for(name, args.trial).values()),
                "prompt_categories": ",".join(prompts_for(name, args.trial)),
                "dtype": "fp16" if args.fp16 else "fp32",
                "device": gpu,
            })
            mlflow.log_metrics({
                "n_detections": len(det_rows),
                "detections_per_image": len(det_rows) / max(len(image_paths), 1),
                "seconds_per_image": elapsed / max(len(image_paths), 1),
                "peak_gpu_mem_gb": peak_gb,
            })
            mlflow.log_artifact(str(det_csv))
            mlflow.log_artifact(str(score_csv))
            (model_dir / "run_id.txt").write_text(run.info.run_id)
        print(f"{name}: {len(det_rows)} detections, {elapsed / max(len(image_paths), 1):.2f}s/image, "
              f"peak GPU {peak_gb:.2f} GB -> {model_dir}")


if __name__ == "__main__":
    main()
