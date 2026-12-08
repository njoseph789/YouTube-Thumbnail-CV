"""Fine-tune Grounding DINO base on the pseudo-labelled train split (labeled_dataset/coco/train.json).

Transfer learning: by default the Swin image backbone and the BERT text encoder are frozen and everything else
(feature enhancer, decoder, box and label heads) is trained.

Prompts: Grounding DINO reads at most 256 text tokens, and all 100 label names are about 300 tokens, so they do not
fit in one prompt. Each training image therefore gets its own prompt: the labels present in that image plus randomly
chosen other labels (negatives) until the token budget is used. A box's class is the position of its label in that
prompt. At inference, split the 100 names over two prompts and merge the detections (see `label_chunks`).

Usage (Colab, see train_grounding_dino_colab.ipynb):
    python experiments/object_detection/train_grounding_dino.py --images /content/images --out /content/drive/MyDrive/...
Smoke test:
    python experiments/object_detection/train_grounding_dino.py --max-images 8 --holdout 2 --epochs 1 --out <dir>

`run(args)` returns the held-out loss, so a hyperparameter search (for example Optuna) can call it per trial.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

HERE = Path(__file__).resolve().parent
MODEL_ID = "IDEA-Research/grounding-dino-base"
TOKEN_BUDGET = 240  # the model reads 256 tokens including [CLS] and [SEP]; keep some margin


def load_coco(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {c["id"]: c["name"].lower() for c in d["categories"]}
    boxes = {}
    for a in d["annotations"]:
        boxes.setdefault(a["image_id"], []).append((names[a["category_id"]], a["bbox"]))
    images = [im for im in d["images"] if im["id"] in boxes]
    return images, boxes, sorted(set(names.values()))


def label_chunks(names, tokenizer, budget=TOKEN_BUDGET):
    """Split label names into prompts that each fit the token budget (for inference)."""
    chunks, cur, used = [], [], 0
    for n in names:
        t = len(tokenizer(n, add_special_tokens=False).input_ids) + 1
        if used + t > budget:
            chunks.append(cur)
            cur, used = [], 0
        cur.append(n)
        used += t
    if cur:
        chunks.append(cur)
    return chunks


class ThumbDataset(Dataset):
    def __init__(self, images, boxes, all_names, tok_len, image_dir, seed):
        self.images, self.boxes, self.all_names = images, boxes, all_names
        self.tok_len, self.image_dir, self.seed = tok_len, Path(image_dir), seed
        self.epoch = 0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        rng = random.Random(f"{self.seed}-{self.epoch}-{im['id']}")
        # positives first (a duplicate label counts once), then random negatives, within the token budget
        pos, used = [], 0
        for n in dict.fromkeys(n for n, _ in self.boxes[im["id"]]):
            if used + self.tok_len[n] > TOKEN_BUDGET:
                continue  # extremely crowded image: this label's boxes are left out of the targets
            pos.append(n)
            used += self.tok_len[n]
        negs = [n for n in self.all_names if n not in pos]
        rng.shuffle(negs)
        for n in negs:
            if used + self.tok_len[n] > TOKEN_BUDGET:
                continue
            pos.append(n)
            used += self.tok_len[n]
        rng.shuffle(pos)
        index = {n: k for k, n in enumerate(pos)}
        w, h = im["width"], im["height"]
        cls, bxs = [], []
        for n, (x, y, bw, bh) in self.boxes[im["id"]]:
            if n in index:
                cls.append(index[n])
                bxs.append([(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])  # normalised cx, cy, w, h
        text = " ".join(f"{n}." for n in pos)
        image = Image.open(image_path(self.image_dir, im)).convert("RGB")
        return image, text, {"class_labels": torch.tensor(cls, dtype=torch.long),
                             "boxes": torch.tensor(bxs, dtype=torch.float32).reshape(-1, 4)}


def image_path(image_dir, im):
    """<dir>/<creator>/<video_id>.jpg (what label_dataset.py download writes), else a flat <dir>/<video_id>.jpg."""
    nested = Path(image_dir) / im["creator"] / im["file_name"]
    return nested if nested.exists() else Path(image_dir) / im["file_name"]


def make_collate(processor):
    def collate(batch):
        images, texts, targets = zip(*batch)
        enc = processor(images=list(images), text=list(texts), padding="longest", return_tensors="pt")
        return enc, list(targets)
    return collate


def set_trainable(model, freeze):
    """freeze: 'backbone_text' (default), 'text' (backbone trains too) or 'none' (everything trains)."""
    frozen = []
    if freeze in ("backbone_text", "text"):
        frozen.append(model.model.text_backbone)
    if freeze == "backbone_text":
        frozen.append(model.model.backbone)
    for p in model.parameters():
        p.requires_grad = True
    for m in frozen:
        for p in m.parameters():
            p.requires_grad = False
    return frozen


def total_loss(out, config):
    """HF's weighted sum, minus `loss_ce_enc`.

    On real thumbnails the encoder-proposal classification loss is about 400,000 (the other terms are 0.01 to 0.3)
    and would swamp the gradients, so it is left out. Everything else (final and auxiliary decoder losses, and the
    encoder's box and GIoU losses) keeps HF's weights.
    """
    weights = {"loss_ce": 2.0, "loss_bbox": config.bbox_loss_coefficient, "loss_giou": config.giou_loss_coefficient}
    total = 0.0
    for k, v in out.loss_dict.items():
        if k == "loss_ce_enc":
            continue
        base = k.removesuffix("_enc") if k.endswith("_enc") else k.rsplit("_", 1)[0] if k.rsplit("_", 1)[-1].isdigit() else k
        if base in weights:
            total = total + v * weights[base]
    return total


def to_device(enc, targets, device):
    enc = {k: v.to(device) for k, v in enc.items()}
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    return enc, targets


@torch.no_grad()
def holdout_loss(model, loader, device, frozen):
    model.eval()
    total, n = 0.0, 0
    for enc, targets in loader:
        enc, targets = to_device(enc, targets, device)
        total += total_loss(model(**enc, labels=targets), model.config).item()
        n += 1
    model.train()
    for m in frozen:
        m.eval()
    return total / max(n, 1)


def run(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID, auxiliary_loss=True).to(device)
    tok = processor.tokenizer
    images, boxes, names = load_coco(args.coco)
    tok_len = {n: len(tok(n, add_special_tokens=False).input_ids) + 1 for n in names}

    present = [im for im in images if image_path(args.images, im).exists()]
    if len(present) < len(images):
        print(f"WARNING: {len(images) - len(present)} of {len(images)} images are missing in {args.images}; skipped")
    images = sorted(present, key=lambda im: im["id"])
    random.Random(args.seed).shuffle(images)
    if args.max_images:
        images = images[: args.max_images]
    held, train = images[: args.holdout], images[args.holdout:]
    print(f"{len(train)} train images, {len(held)} held-out images, {len(names)} labels, device {device}")

    ds = ThumbDataset(train, boxes, names, tok_len, args.images, args.seed)
    hold_ds = ThumbDataset(held, boxes, names, tok_len, args.images, args.seed)
    collate = make_collate(processor)
    hold_loader = DataLoader(hold_ds, batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers)

    frozen = set_trainable(model, args.freeze)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params) / 1e6:.1f}M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M (freeze={args.freeze})")
    backbone_ids = {id(p) for p in model.model.backbone.parameters()}
    groups = [{"params": [p for p in params if id(p) not in backbone_ids], "lr": args.lr},
              {"params": [p for p in params if id(p) in backbone_ids], "lr": args.lr * args.backbone_lr_mult}]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    total_steps = math.ceil(len(ds) / (args.batch_size * args.accum)) * args.epochs

    def lr_scale(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        return 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(total_steps - args.warmup, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")

    epoch, step = 0, 0  # step = optimizer steps done within the current epoch
    ckpt_path = out / "ckpt.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        epoch, step = ck["epoch"], ck["step"]
        print(f"resumed from {ckpt_path}: epoch {epoch}, step {step}")

    def save(epoch, step):
        trainable = {k: v for k, v in model.state_dict().items()
                     if k in {n for n, p in model.named_parameters() if p.requires_grad}}
        tmp = out / "ckpt.tmp"
        torch.save({"model": trainable, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "step": step}, tmp)
        tmp.replace(ckpt_path)

    model.train()
    for m in frozen:
        m.eval()
    log = out / "train_log.tsv"
    t0 = time.time()
    last_hold = None
    while epoch < args.epochs:
        ds.epoch = epoch
        order = random.Random(f"{args.seed}-order-{epoch}").sample(range(len(ds)), len(ds))
        skip = step * args.batch_size * args.accum  # samples already used this epoch when resuming mid-epoch
        order = order[skip:]
        loader = DataLoader(torch.utils.data.Subset(ds, order), batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=args.workers)
        run_loss, n_loss = 0.0, 0
        for i, (enc, targets) in enumerate(tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}")):
            enc, targets = to_device(enc, targets, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=args.fp16 and device.type == "cuda"):
                loss = total_loss(model(**enc, labels=targets), model.config)
            scaler.scale(loss / args.accum).backward()
            run_loss += loss.item()
            n_loss += 1
            if (i + 1) % args.accum == 0 or i + 1 == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, args.clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % args.log_every == 0:
                    line = f"{epoch}\t{step}\t{run_loss / n_loss:.4f}\t{time.time() - t0:.0f}s"
                    print(line)
                    with open(log, "a", encoding="utf-8") as f:
                        f.write(line + "\n")
                    run_loss, n_loss = 0.0, 0
                if step % args.save_every == 0:
                    save(epoch, step)
        epoch += 1
        step = 0
        last_hold = holdout_loss(model, hold_loader, device, frozen) if held else None
        print(f"epoch {epoch}: held-out loss {last_hold}")
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"epoch\t{epoch}\theld-out\t{last_hold}\n")
        save(epoch, 0)
    model.save_pretrained(out / "final")
    processor.save_pretrained(out / "final")
    print(f"saved the fine-tuned model to {out / 'final'}")
    return last_hold


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", default=str(HERE / "labeled_dataset" / "coco" / "train.json"))
    ap.add_argument("--images", default=str(HERE.parent.parent / "images" / "full_dataset"),
                    help="folder with the train thumbnails (<video_id>.jpg)")
    ap.add_argument("--out", required=True, help="checkpoints, log and the final model (use a Drive folder on Colab)")
    ap.add_argument("--freeze", default="backbone_text", choices=["backbone_text", "text", "none"])
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1, help="lr factor for the image backbone when it trains")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.1, help="gradient norm clip")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16, help="batches per optimizer step (effective batch = batch-size x accum)")
    ap.add_argument("--warmup", type=int, default=50, help="optimizer steps")
    ap.add_argument("--holdout", type=int, default=500, help="images kept out of training; only their loss is reported")
    ap.add_argument("--max-images", type=int, default=None, help="use only N images (smoke test)")
    ap.add_argument("--fp16", action="store_true", help="mixed precision (less memory, can be unstable)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=10, help="optimizer steps")
    ap.add_argument("--save-every", type=int, default=100, help="optimizer steps (Colab may disconnect)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
