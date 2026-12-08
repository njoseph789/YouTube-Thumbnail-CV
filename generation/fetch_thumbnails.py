"""Download the thumbnails in the shared manifest from YouTube's public image server (no Drive login).

    python generation/fetch_thumbnails.py [--splits train val test] [--workers 16]

Reads experiments/object_detection/labeled_dataset/manifest.csv (all 18,768 videos with Nathan's
time-based split) and saves images/Thumbnail Images/<channel>/<video_id>.jpg, the same layout as the
Drive folder (git-ignored). <channel> is the Drive folder name (e.g. "AM HOOPS"), taken from the
manifest's `file` column. It tries maxresdefault (1280x720) first and falls back to hqdefault
(480x360, letterboxed 4:3), which is cropped to its 16:9 centre. Existing files are skipped, so it
can be stopped and rerun.
"""
from __future__ import annotations

import argparse
import io
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "experiments" / "object_detection" / "labeled_dataset" / "manifest.csv"
DEST = REPO / "images" / "Thumbnail Images"


def fetch(video_id: str, dest: Path) -> str:
    if dest.exists():
        return "skip"
    for size in ("maxresdefault", "hqdefault"):
        try:
            data = urllib.request.urlopen(f"https://i.ytimg.com/vi/{video_id}/{size}.jpg", timeout=20).read()
        except urllib.error.HTTPError:
            continue
        im = Image.open(io.BytesIO(data)).convert("RGB")
        if size == "hqdefault":  # 480x360 with black bars top and bottom: keep the 480x270 centre
            im = im.crop((0, 45, 480, 315))
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        im.save(tmp, "JPEG", quality=95)
        tmp.rename(dest)
        return size
    return "missing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    m = pd.read_csv(MANIFEST)
    m = m[m.split.isin(args.splits)]
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(fetch, r.video_id, DEST / r.file): r.video_id for r in m.itertuples()}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                status = fut.result()
            except Exception as e:  # network hiccup: report and move on, a rerun retries it
                status = f"error ({type(e).__name__})"
            counts[status] = counts.get(status, 0) + 1
            if i % 1000 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} {counts}", flush=True)


if __name__ == "__main__":
    main()
