"""Champion (SDXL) vs. challenger (cGAN) on held-out test videos, with the same conditions for both.

    python generation/evaluate.py select              # eval set: 2 test-split videos per creator
    python generation/evaluate.py gen-cgan            # seconds
    python generation/evaluate.py gen-sdxl            # ~25 s per image on an M5 Pro; resumable
    python generation/evaluate.py rerender            # redraw overlay text on the raw SDXL images
    python generation/evaluate.py metrics             # metrics.json, metrics.md, comparison.jpg

Everything goes to generation/outputs/eval/.

The condition for each held-out video comes from its real thumbnail and metadata (never seen in training):
title (prompt topic), creator (style references / embedding), real largest-face box (Nick), real colour
layout, the creator's typical text box from the train split (val/test have no text labels), perf = high.

Metrics (rows: real held-out thumbnails as a reference, SDXL, cGAN):
  KID / FID      realism vs. ~5,500 real val+test thumbnails, Inception-v3 pool features, at 128x72 for the
                 head-to-head (both models) and at full size for SDXL. Our own implementation, so values are
                 comparable between rows here but not with published numbers.
  CLIPScore      100 x cosine(CLIP image, title), ViT-B/32
  Face           YuNet (one of Nick's ensemble detectors): face found when the condition asks for one, and
                 IoU between the largest found face and the condition's box
  Palette dE     mean CIEDE2000 between the 2x4 colour grid of the output and of the real thumbnail
  Diversity      mean pairwise CLIP-image distance (1 - cosine) within the set
  Memorization   max CLIP-image cosine to the same creator's train thumbnails; share above 0.95
  Too plain      share below the creator's 10th percentile of grayscale entropy (Collin: the plainest tenth of
                 a channel's thumbnails gets ~12% fewer views), a proxy for predicted success
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_table  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "eval"
CACHE = HERE / "cache"
SMALL = (128, 72)


def dev():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


FILLER = {"the", "a", "an", "of", "to", "my", "your", "our", "his", "her", "their", "is", "are", "was", "be", "might",
          "just", "and", "or", "for", "in", "on", "at", "with", "this", "that", "it", "its", "i", "we", "you", "can",
          "will", "about", "from", "by", "as", "so", "but", "if", "how", "why", "what", "who", "when", "ft", "vs",
          "has", "have", "had", "do", "does", "did", "should", "could", "would", "all", "most", "-"}


def overlay_words(title: str, k: int = 5, max_chars: int = 28) -> str:
    """Overlay text for an eval video: up to k words / max_chars characters from the start of the title, with
    trailing filler words dropped ("The Lakers Might Actually..." -> "THE LAKERS")."""
    head = re.split(r"\s[|:\u2013\u2014-]\s|: |\(", str(title))[0]  # stop at "|", " - ", ":" or "("
    words = re.sub(r"[^\w\s'!?$%]", " ", head).split()
    out = []
    for w in words:
        if len(" ".join(out + [w])) > max_chars:
            break
        out.append(w)
        if len(out) == k:
            break
    while len(out) > 1 and out[-1].lower().strip("'") in FILLER:
        out.pop()
    return " ".join(out).upper()


# --- step 1: eval set -----------------------------------------------------------------------------
def select(args):
    t = load_table()
    te = t[(t.split == "test") & t.exists & t.title.notna()]
    rows = te.groupby("creator").sample(n=args.per_creator, random_state=0)  # every creator has >= 6 test videos
    OUT.mkdir(parents=True, exist_ok=True)
    rows = rows.reset_index(drop=True)
    rows["overlay"] = rows.title.map(overlay_words)
    rows.to_csv(OUT / "eval_set.csv", index=False)
    print(f"{len(rows)} eval videos from {rows.creator.nunique()} creators -> {OUT / 'eval_set.csv'}")


def eval_rows():
    return pd.read_csv(OUT / "eval_set.csv")


def profiles(rows, table):
    from champion import creator_profile
    cache = {}
    for c in rows.creator.unique():
        cache[c] = creator_profile(c, table=table)
    json.dump({c: p.summary() for c, p in cache.items()}, open(OUT / "profiles.json", "w"), indent=1, default=str)
    return cache


# --- step 2: generation ---------------------------------------------------------------------------
def gen_cgan(args):
    from cgan import Z_DIM, color_grid, layout_map, load_generator, load_small, perf_index
    rows, table = eval_rows(), load_table()
    prof = profiles(rows, table)
    G, creators = load_generator()
    d = next(G.parameters()).device
    out = OUT / "cgan"
    out.mkdir(parents=True, exist_ok=True)
    cidx = {c: i for i, c in enumerate(creators)}
    for i, r in enumerate(rows.itertuples()):
        tb = prof[r.creator].text_box
        row = r._replace(text_x=tb[0], text_y=tb[1], text_w=tb[2], text_h=tb[3])
        m = torch.from_numpy(layout_map(row, color_grid(load_small(r.path))))[None].to(d)
        g = torch.Generator().manual_seed(i)
        z = torch.randn(1, Z_DIM, generator=g).to(d)
        with torch.no_grad():
            x = G(z, torch.tensor([cidx[r.creator]], device=d), torch.tensor([perf_index("high")], device=d), m)
        im = ((x[0].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(im).save(out / f"{r.video_id}.png")
    print(f"saved {len(rows)} cGAN images to {out}")


def gen_sdxl(args):
    from champion import Champion
    from conditions import ThumbnailCondition, extract_palette
    rows, table = eval_rows(), load_table()
    prof = profiles(rows, table)
    out = OUT / "sdxl"
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows.itertuples() if not (out / f"{r.video_id}.jpg").exists()]
    print(f"{len(todo)} to generate", flush=True)
    if not todo:
        return
    champ = Champion()
    import time
    for k, r in enumerate(todo):
        t0 = time.time()
        real = Image.open(r.path).convert("RGB")
        p = prof[r.creator]
        cond = ThumbnailCondition(
            topic=f'youtube thumbnail for the video "{r.title}"', overlay_text=r.overlay,
            face_box=(r.face_x, r.face_y, r.face_w, r.face_h) if r.has_face else None,
            expression="excited", text_box=p.text_box, palette=extract_palette([real]))
        final, raw = champ.generate(cond, p.refs, seed=0, steps=args.steps)
        final.save(out / f"{r.video_id}.jpg", quality=92)
        raw.save(out / f"{r.video_id}.raw.jpg", quality=92)
        print(f"{k + 1}/{len(todo)} {r.creator}: {time.time() - t0:.0f}s", flush=True)


def rerender(args):
    """Redraw the overlay text on the saved raw SDXL images (after changing overlay_words), no regeneration."""
    from text_overlay import overlay_text
    rows = eval_rows()
    prof = json.load(open(OUT / "profiles.json"))
    rows["overlay"] = rows.title.map(overlay_words)
    rows.to_csv(OUT / "eval_set.csv", index=False)
    n = 0
    for r in rows.itertuples():
        raw = OUT / "sdxl" / f"{r.video_id}.raw.jpg"
        if raw.exists():
            overlay_text(Image.open(raw), r.overlay, prof[r.creator]["text_box"]).save(
                OUT / "sdxl" / f"{r.video_id}.jpg", quality=92)
            n += 1
    print(f"re-rendered {n} images")


# --- step 3: metrics ------------------------------------------------------------------------------
class Inception:
    def __init__(self):
        from torchvision.models import Inception_V3_Weights, inception_v3
        self.m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        self.m.fc = torch.nn.Identity()
        self.m = self.m.eval().to(dev())
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev()).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev()).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, imgs: list[Image.Image], bs=64) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), bs):
            x = torch.stack([torch.from_numpy(np.asarray(im.convert("RGB").resize((299, 299), Image.BICUBIC)))
                             for im in imgs[i:i + bs]]).permute(0, 3, 1, 2).float().to(dev()) / 255
            out.append(self.m((x - self.mean) / self.std).cpu().numpy())
        return np.concatenate(out).astype(np.float64)


def kid(a, b, n_sub=50, sub=None, seed=0):
    """Unbiased polynomial-kernel MMD^2 (Binkowski et al. 2018), mean and std over random subsets."""
    rng = np.random.default_rng(seed)
    sub = sub or min(len(a), len(b), 100)
    d = a.shape[1]
    vals = []
    for _ in range(n_sub):
        x, y = a[rng.choice(len(a), sub, replace=False)], b[rng.choice(len(b), sub, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        m = sub
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def fid(a, b):
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    covmean = covmean[0] if isinstance(covmean, tuple) else covmean  # older SciPy returns (sqrt, err)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean.real))


class Clip:
    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        name = "openai/clip-vit-base-patch32"
        self.m = CLIPModel.from_pretrained(name).eval().to(dev())
        self.p = CLIPProcessor.from_pretrained(name)

    @torch.no_grad()
    def images(self, imgs, bs=64):
        out = []
        for i in range(0, len(imgs), bs):
            x = self.p(images=[im.convert("RGB") for im in imgs[i:i + bs]], return_tensors="pt").to(dev())
            e = self.m.get_image_features(**x)
            e = e if torch.is_tensor(e) else e.pooler_output
            out.append(F.normalize(e, dim=-1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def texts(self, texts):
        x = self.p(text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77).to(dev())
        e = self.m.get_text_features(**x)
        e = e if torch.is_tensor(e) else e.pooler_output
        return F.normalize(e, dim=-1).cpu().numpy()


class YuNet:
    URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

    def __init__(self, thr=0.7):
        import cv2
        p = CACHE / "face_detection_yunet_2023mar.onnx"
        if not p.exists():
            urllib.request.urlretrieve(self.URL, p)
        self.cv2, self.det = cv2, cv2.FaceDetectorYN.create(str(p), "", (320, 320), thr)

    def largest(self, im: Image.Image):
        """Largest face (x, y, w, h) as fractions, or None. Small images are upscaled to 640 px wide."""
        im = im.convert("RGB")
        if im.width < 640:
            im = im.resize((640, round(640 * im.height / im.width)), Image.BICUBIC)
        bgr = self.cv2.cvtColor(np.asarray(im), self.cv2.COLOR_RGB2BGR)
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = self.det.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
        return x / im.width, y / im.height, w / im.width, h / im.height


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def grid_lab(im):
    from skimage.color import rgb2lab
    small = np.asarray(im.convert("RGB").resize((4, 2), Image.BOX), dtype=np.float64) / 255
    return rgb2lab(small)


def h_gray(im):
    """Collin's global grayscale entropy (extract_features.py): 320x180 Lanczos, 256-bin Shannon."""
    g = np.asarray(im.convert("RGB").resize((320, 180), Image.LANCZOS).convert("L"))
    p = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def metrics(args):
    from skimage.color import deltaE_ciede2000
    rows, table = eval_rows(), load_table()
    if args.cmd == "precompute":  # only build the reference caches (no generated images needed)
        sets = {}
    else:
        sets = {"real (held-out)": [Image.open(p).convert("RGB") for p in rows.path],
                "SDXL champion": [Image.open(OUT / "sdxl" / f"{v}.jpg").convert("RGB") for v in rows.video_id],
                "cGAN challenger": [Image.open(OUT / "cgan" / f"{v}.png").convert("RGB") for v in rows.video_id]}
    print("images loaded", flush=True)

    # reference distribution for realism: val+test real thumbnails not in the eval set
    ref = table[table.split.isin(["val", "test"]) & table.exists & ~table.video_id.isin(rows.video_id)]
    ref = ref.sample(min(len(ref), args.n_ref), random_state=0)
    inc = Inception()
    feats_cache = CACHE / f"ref_inception_{len(ref)}.npz"
    if feats_cache.exists():
        z = np.load(feats_cache)
        ref_small, ref_full = z["small"], z["full"]
    else:
        ref_small, ref_full = [], []
        for i in range(0, len(ref), 256):
            ims = [Image.open(p).convert("RGB") for p in ref.path.iloc[i:i + 256]]
            ref_small.append(inc([im.resize(SMALL, Image.BICUBIC) for im in ims]))
            ref_full.append(inc(ims))
        ref_small, ref_full = np.concatenate(ref_small), np.concatenate(ref_full)
        np.savez(feats_cache, small=ref_small, full=ref_full)
    print("reference features", ref_small.shape, flush=True)

    clip = Clip()
    title_emb = clip.texts(rows.title.astype(str))
    # memorization reference: CLIP embeddings of each eval creator's train thumbnails
    tr = table[(table.split == "train") & table.exists & table.creator.isin(rows.creator)]
    mem_cache = CACHE / f"train_clip_{len(tr)}.npz"
    if mem_cache.exists():
        z = np.load(mem_cache, allow_pickle=True)
        tr_emb, tr_creator = z["emb"], z["creator"]
    else:
        embs = []
        for i in range(0, len(tr), 256):
            embs.append(clip.images([Image.open(p) for p in tr.path.iloc[i:i + 256]]))
        tr_emb, tr_creator = np.concatenate(embs), tr.creator.to_numpy()
        np.savez(mem_cache, emb=tr_emb, creator=tr_creator)
    print("train CLIP embeddings", tr_emb.shape, flush=True)
    floor = table[table.split == "train"].groupby("creator").H_gray.quantile(0.10)
    if not sets:
        print("reference caches built")
        return

    yunet = YuNet()
    results, per_image = {}, []
    for name, ims in sets.items():
        r = {"n": len(ims)}
        f_small = inc([im.resize(SMALL, Image.BICUBIC) for im in ims])
        r["KID_128x72"], r["KID_128x72_std"] = kid(f_small, ref_small)
        r["FID_128x72"] = fid(f_small, ref_small)
        if name != "cGAN challenger":
            f_full = inc(ims)
            r["KID_full"], r["KID_full_std"] = kid(f_full, ref_full)
            r["FID_full"] = fid(f_full, ref_full)
        emb = clip.images(ims)
        cs = 100 * np.clip((emb * title_emb).sum(1), 0, None)
        r["CLIPScore"] = float(cs.mean())
        sim = emb @ emb.T
        r["diversity"] = float(1 - sim[np.triu_indices(len(ims), 1)].mean())
        maxsim = np.array([(tr_emb[tr_creator == c] @ e).max() for e, c in zip(emb, rows.creator)])
        r["memorization_max_cos"] = float(maxsim.mean())
        r["memorization_share_gt_0.95"] = float((maxsim > 0.95).mean())
        found, ious, de, plain = [], [], [], []
        for k, (im, row) in enumerate(zip(ims, rows.itertuples())):
            box = yunet.largest(im)
            if row.has_face:
                found.append(box is not None)
                if box is not None:
                    ious.append(iou(box, (row.face_x, row.face_y, row.face_w, row.face_h)))
            target = grid_lab(sets["real (held-out)"][k])
            de.append(float(deltaE_ciede2000(grid_lab(im), target).mean()))
            hg = h_gray(im)
            plain.append(hg < floor.get(row.creator, -1))
            per_image.append({"set": name, "video_id": row.video_id, "creator": row.creator, "clip": float(cs[k]),
                              "face_found": box is not None, "palette_dE": de[-1], "H_gray": hg,
                              "max_train_cos": float(maxsim[k])})
        r["face_found_rate"] = float(np.mean(found))
        r["face_IoU"] = float(np.mean(ious)) if ious else float("nan")
        r["palette_dE"] = float(np.mean(de))
        r["too_plain_share"] = float(np.mean(plain))
        results[name] = r
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)

    meta = {"n_eval": len(rows), "n_creators": int(rows.creator.nunique()), "n_reference": len(ref),
            "faces_requested": int(rows.has_face.sum())}
    json.dump({"meta": meta, "results": results}, open(OUT / "metrics.json", "w"), indent=1)
    pd.DataFrame(per_image).to_csv(OUT / "per_image.csv", index=False)
    write_table(results, meta)
    comparison_grid(rows, sets)


def write_table(results, meta):
    cols = [("KID_128x72", "KID x1000 @128x72 ↓", 1000), ("FID_128x72", "FID @128x72 ↓", 1),
            ("KID_full", "KID x1000 full ↓", 1000), ("CLIPScore", "CLIPScore ↑", 1),
            ("face_found_rate", "Face found ↑", 1), ("face_IoU", "Face IoU ↑", 1),
            ("palette_dE", "Palette ΔE ↓", 1), ("diversity", "Diversity", 1),
            ("memorization_share_gt_0.95", "Near-copies (>0.95)", 1), ("too_plain_share", "Too plain ↓", 1)]
    lines = ["| | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in results.items():
        vals = []
        for key, _, scale in cols:
            v = r.get(key)
            vals.append("—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * scale:.2f}")
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    txt = (f"Held-out evaluation: {meta['n_eval']} test-split videos from {meta['n_creators']} creators "
           f"({meta['faces_requested']} with a face in the condition); realism reference = {meta['n_reference']} "
           f"real val/test thumbnails.\n\n" + "\n".join(lines) + "\n")
    (OUT / "metrics.md").write_text(txt)
    print(txt)


def comparison_grid(rows, sets, n=6, w=426):
    h = round(w * 9 / 16)
    pick = rows.drop_duplicates("creator").sample(n, random_state=3).index
    names = list(sets)
    pad = 28
    sheet = Image.new("RGB", (len(names) * w, n * (h + pad) + pad), "white")
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except OSError:
        font = ImageFont.load_default()
    for j, name in enumerate(names):
        d.text((j * w + 8, 4), name, fill="black", font=font)
    for i, idx in enumerate(pick):
        y = pad + i * (h + pad)
        for j, name in enumerate(names):
            sheet.paste(sets[name][idx].resize((w, h), Image.BICUBIC), (j * w, y))
        d.text((8, y + h + 4), f"{rows.creator[idx]}: {str(rows.title[idx])[:70]}", fill="black", font=font)
    sheet.save(OUT / "comparison.jpg", quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "gen-cgan", "gen-sdxl", "rerender", "precompute", "metrics"])
    ap.add_argument("--per-creator", type=int, default=2)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--n-ref", type=int, default=5500)
    args = ap.parse_args()
    {"select": select, "gen-cgan": gen_cgan, "gen-sdxl": gen_sdxl, "rerender": rerender, "precompute": metrics, "metrics": metrics}[args.cmd](args)


if __name__ == "__main__":
    main()
