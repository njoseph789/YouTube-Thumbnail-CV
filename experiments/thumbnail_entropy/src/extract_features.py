"""Compute entropy / complexity features and small pixel arrays for every thumbnail.

Reads JPEGs straight out of the Google Drive zip (no extraction) or from a folder; see thumbsrc.py.
Outputs:
  data/features.csv       one row per thumbnail (channel, video_id, features)
  data/thumbs_64x36.npy   uint8 array (N, 36, 64, 3) in the same row order, for PCA

Usage: python3 -I src/extract_features.py <thumbnail zip or folder> <out_dir>
"""
import io
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import canny
from skimage.filters.rank import entropy as rank_entropy
from skimage.morphology import disk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for thumbsrc under python -I
from thumbsrc import ThumbSource

WORK_W, WORK_H = 320, 180   # every thumbnail is analysed at the same 16:9 size
PCA_W, PCA_H = 64, 36

_src = None


def _init(src_path):
    global _src
    _src = ThumbSource(src_path)


def shannon(counts):
    p = counts[counts > 0].astype(np.float64)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def to_16x9(im: Image.Image):
    """Crop 4:3 thumbnails (hqdefault/sddefault, letterboxed) to the central 16:9 band."""
    w, h = im.size
    target_h = round(w * 9 / 16)
    if h > target_h + 2:
        top = (h - target_h) // 2
        im = im.crop((0, top, w, top + target_h))
        return im, True
    return im, False


def features_for(key):
    channel, video_id = key
    im = _src.image(channel, video_id)
    orig_w, orig_h = im.size
    im, was_43 = to_16x9(im)

    work = im.resize((WORK_W, WORK_H), Image.LANCZOS)
    rgb = np.array(work)
    gray_img = work.convert("L")
    gray = np.array(gray_img)  # writable copy (skimage rank filters need it)

    # 1. Global grayscale Shannon entropy (bits, max 8)
    h_gray = shannon(np.bincount(gray.ravel(), minlength=256))

    # 2. Mean per-channel entropy (R, G, B)
    h_chan = np.mean([shannon(np.bincount(rgb[..., c].ravel(), minlength=256)) for c in range(3)])

    # 3. Joint colour entropy: RGB quantised to 8 levels each (512 bins, max 9 bits)
    q = (rgb >> 5).astype(np.int32)
    joint = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    h_color = shannon(np.bincount(joint.ravel(), minlength=512))

    # 4. Hue entropy over reasonably saturated / lit pixels (36 bins, max ~5.17 bits)
    hsv = np.asarray(work.convert("HSV")).astype(np.float32)
    hue, sat, val = hsv[..., 0], hsv[..., 1] / 255, hsv[..., 2] / 255
    mask = (sat > 0.2) & (val > 0.2)
    if mask.sum() > 50:
        h_hue = shannon(np.bincount((hue[mask] * 36 / 256).astype(int), minlength=36))
    else:
        h_hue = 0.0

    # 5. Local (spatial) entropy: mean entropy in 9px-diameter neighbourhoods
    loc = rank_entropy(gray, disk(4))
    h_local_mean = float(loc.mean())
    h_local_std = float(loc.std())

    # 6. Compression complexity: PNG bytes per pixel at the working size
    buf = io.BytesIO()
    work.save(buf, format="PNG", optimize=False, compress_level=9)
    png_bpp = len(buf.getvalue()) * 8 / (WORK_W * WORK_H)

    # 7. Edge density (Canny)
    edges = canny(gray.astype(np.float32) / 255, sigma=1.5)
    edge_density = float(edges.mean())

    # Controls: brightness, contrast, saturation, colourfulness (Hasler & Suesstrunk 2003)
    r, g, b = [rgb[..., c].astype(np.float32) for c in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    colorfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    small = np.asarray(im.resize((PCA_W, PCA_H), Image.LANCZOS), dtype=np.uint8)

    row = dict(
        channel=channel, video_id=video_id, orig_w=orig_w, orig_h=orig_h, was_4x3=was_43,
        H_gray=h_gray, H_channels=h_chan, H_color=h_color, H_hue=h_hue,
        H_local=h_local_mean, H_local_sd=h_local_std, png_bpp=png_bpp, edge_density=edge_density,
        brightness=float(gray.mean()), contrast=float(gray.std()),
        saturation=float(sat.mean()), colorfulness=colorfulness,
    )
    return row, small


def main():
    src_path, out_dir = sys.argv[1], sys.argv[2]
    names = ThumbSource(src_path).keys()
    print(f"{len(names)} thumbnails", flush=True)

    rows, smalls, failed = [], [], []
    with Pool(8, initializer=_init, initargs=(src_path,)) as pool:
        for i, res in enumerate(pool.imap(_safe, names, chunksize=32)):
            if isinstance(res, str):
                failed.append(res)
            else:
                rows.append(res[0])
                smalls.append(res[1])
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(names)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{out_dir}/features.csv", index=False)
    np.save(f"{out_dir}/thumbs_64x36.npy", np.stack(smalls))
    print(f"done: {len(df)} ok, {len(failed)} failed", flush=True)
    for f in failed[:20]:
        print("  failed:", f)


def _safe(key):
    try:
        return features_for(key)
    except Exception as e:  # corrupt / truncated jpeg
        return f"{key[0]}/{key[1]}: {e!r}"


if __name__ == "__main__":
    main()
