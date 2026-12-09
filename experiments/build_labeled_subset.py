"""Pick a ~representative labeled subset of thumbnails using CLIP zero-shot scores.

Step 1 (score): runs CLIP over every thumbnail and caches per-image probabilities for
    has_face, facial expression, has_overlayed_text, has_background_text.
Step 2 (sample): stratifies over (face/expression, overlay text, background text) buckets so
    each combination is represented, with a cap per channel for baseline source variety.
    Copies the picks into the subset folder and writes labels.csv.

The CLIP labels are only a first pass - review labels.csv by hand before treating it as ground truth.

Usage:
    python experiments/build_labeled_subset.py "images/Thumbnail Images" [-n 100] [--seed 0]
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "images" / "labeled_subset"
CACHE = HERE / "clip_scores.csv"
MODEL = "openai/clip-vit-large-patch14"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# each question is a list of (label, prompt); softmax is taken within the question
QUESTIONS = {
    "face": [
        ("yes", "a youtube thumbnail with a close-up of a person's face"),
        ("yes", "a youtube thumbnail showing a person's face"),
        ("no", "a youtube thumbnail with no people in it"),
        ("no", "a youtube thumbnail of an object, a diagram, or a scene with no visible face"),
    ],
    "expression": [
        ("happy", "a photo of a person smiling or laughing"),
        ("surprised", "a photo of a person with a shocked, surprised face and open mouth"),
        ("angry", "a photo of a person with an angry or frustrated face"),
        ("sad", "a photo of a person with a sad or worried face"),
        ("neutral", "a photo of a person with a neutral, serious expression"),
    ],
    "overlay": [
        ("yes", "a youtube thumbnail with large bold text added on top of the image"),
        ("yes", "a youtube thumbnail with a caption or title written over the picture"),
        ("no", "a youtube thumbnail with no added text, just a photo"),
    ],
    "background": [
        ("yes", "a photo with signs, labels, posters, or printed writing visible in the scene"),
        ("yes", "a photo containing a screen, a document, or a product label with readable text"),
        ("no", "a photo of a scene with no writing or signs anywhere"),
    ],
}


def _feats(out):
    # transformers>=5 returns a ModelOutput whose pooler_output holds the projected embedding
    return out if torch.is_tensor(out) else out.pooler_output


def score(src, batch=64):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)

    with torch.no_grad():
        text_feats = {}
        for q, opts in QUESTIONS.items():
            t = proc(text=[p for _, p in opts], return_tensors="pt", padding=True).to(device)
            f = _feats(model.get_text_features(**t))
            text_feats[q] = f / f.norm(dim=-1, keepdim=True)

    files = sorted(f for f in src.rglob("*") if f.suffix.lower() in EXTS and DEST not in f.parents)
    print(f"scoring {len(files)} images on {device}")
    rows = []
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        imgs = [Image.open(f).convert("RGB") for f in chunk]
        with torch.no_grad():
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device, model.dtype)
            img = _feats(model.get_image_features(pixel_values=px))
            img = img / img.norm(dim=-1, keepdim=True)
            probs = {q: (100 * img @ t.T).softmax(-1).float().cpu() for q, t in text_feats.items()}
        for j, f in enumerate(chunk):
            row = {"path": f.relative_to(src).as_posix(), "channel": f.parent.name}
            for q, opts in QUESTIONS.items():
                agg = defaultdict(float)
                for (label, _), p in zip(opts, probs[q][j].tolist()):
                    agg[label] += p
                for label, p in agg.items():
                    row[f"{q}_{label}"] = round(p, 4)
            rows.append(row)
        if i // batch % 20 == 0:
            print(f"  {i + len(chunk)}/{len(files)}", flush=True)

    with open(CACHE, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def labels(r):
    has_face = float(r["face_yes"]) > 0.5
    expr = max(("happy", "surprised", "angry", "sad", "neutral"), key=lambda e: float(r[f"expression_{e}"])) if has_face else "none"
    return has_face, expr, float(r["overlay_yes"]) > 0.5, float(r["background_yes"]) > 0.5


def sample(src, rows, n, seed, per_channel):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for r in rows:
        _, expr, ov, bg = labels(r)
        buckets[(expr, ov, bg)].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    print("bucket sizes:")
    for k in sorted(buckets):
        print(f"  {k}: {len(buckets[k])}")

    # round-robin across buckets so rare combos (e.g. angry face + no text) still show up
    picked, per_ch = [], defaultdict(int)
    keys = sorted(buckets)
    while len(picked) < n and any(buckets.values()):
        for k in keys:
            while buckets[k]:
                r = buckets[k].pop()
                if per_ch[r["channel"]] < per_channel:
                    picked.append(r)
                    per_ch[r["channel"]] += 1
                    break
            if len(picked) >= n:
                break

    DEST.mkdir(parents=True, exist_ok=True)
    out = []
    for r in picked:
        name = f"{r['channel']}__{Path(r['path']).name}"
        shutil.copy2(src / r["path"], DEST / name)
        has_face, expr, ov, bg = labels(r)
        out.append({
            "filename": name,
            "source_path": f"images/Thumbnail Images/{r['path']}",
            "channel": r["channel"],
            "has_face": int(has_face),
            "facial_expression": expr,
            "has_overlayed_text": int(ov),
            "has_background_text": int(bg),
        })
    with open(DEST / "labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"copied {len(out)} images + labels.csv to {DEST}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-channel", type=int, default=4, help="max images from any one channel")
    ap.add_argument("--rescore", action="store_true", help="ignore cached CLIP scores")
    args = ap.parse_args()

    src = Path(args.source).expanduser().resolve()
    if CACHE.exists() and not args.rescore:
        with open(CACHE) as fh:
            rows = list(csv.DictReader(fh))
    else:
        rows = score(src)
    sample(src, rows, args.n, args.seed, args.per_channel)


if __name__ == "__main__":
    main()
