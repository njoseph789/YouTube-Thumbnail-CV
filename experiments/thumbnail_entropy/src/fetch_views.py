"""Fetch view counts + upload order for every channel folder of thumbnails (zip or folder).

Uses yt-dlp's flat channel listing (one request per ~30 videos, no API key).
For each channel folder it tries the handle "@<FolderNameWithoutSpaces>", and if that
listing doesn't contain most of the folder's video IDs it resolves the real channel
from one of the folder's videos instead.

Output: data/views.csv
  channel, video_id, tab (videos/shorts/streams), rank (0 = newest in that tab),
  view_count, approx_timestamp, duration, title, in_folder (thumbnail present)

Usage: python3 -I src/fetch_views.py <thumbnail zip or folder> <out_dir>
"""
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import yt_dlp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for thumbsrc under python -I
from thumbsrc import ThumbSource

TABS = ["videos", "shorts", "streams"]


def flat(url):
    opts = dict(
        quiet=True, no_warnings=True, skip_download=True, extract_flat="in_playlist",
        extractor_args={"youtubetab": {"approximate_date": [""]}},
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def fetch_channel(base_url):
    rows = []
    for tab in TABS:
        try:
            info = flat(f"{base_url}/{tab}")
        except Exception:
            continue
        for rank, e in enumerate(info.get("entries") or []):
            if not e or not e.get("id"):
                continue
            rows.append(dict(
                tab=tab, rank=rank, video_id=e["id"], view_count=e.get("view_count"),
                approx_timestamp=e.get("timestamp"), duration=e.get("duration"),
                title=e.get("title"), live_status=e.get("live_status"),
            ))
    return rows


def resolve_channel_url(video_ids):
    opts = dict(quiet=True, no_warnings=True, skip_download=True)
    for vid in list(video_ids)[:5]:
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
            if info.get("channel_id"):
                return f"https://www.youtube.com/channel/{info['channel_id']}"
        except Exception:
            continue
    return None


def process(folder, ids):
    t0 = time.time()
    handle_url = "https://www.youtube.com/@" + folder.replace(" ", "")
    rows = fetch_channel(handle_url)
    got = {r["video_id"] for r in rows}
    match = len(ids & got) / len(ids)
    source = handle_url
    if match < 0.5:
        real = resolve_channel_url(ids)
        if real:
            rows2 = fetch_channel(real)
            match2 = len(ids & {r["video_id"] for r in rows2}) / len(ids)
            if match2 > match:
                rows, match, source = rows2, match2, real
    for r in rows:
        r["channel"] = folder
        r["in_folder"] = r["video_id"] in ids
    return folder, rows, match, source, time.time() - t0


def main():
    src_path, out_dir = sys.argv[1], sys.argv[2]
    folders = defaultdict(set)
    for ch, vid in ThumbSource(src_path).keys():
        folders[ch].add(vid)

    import csv
    all_rows, report = [], []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(process, f, ids) for f, ids in folders.items()]
        for fut in as_completed(futs):
            folder, rows, match, source, dt = fut.result()
            all_rows.extend(rows)
            report.append((folder, len(folders[folder]), match, source))
            print(f"{folder:30s} thumbs={len(folders[folder]):5d} listed={len(rows):5d} "
                  f"match={match:5.1%} {dt:5.0f}s  {source}", flush=True)

    cols = ["channel", "video_id", "tab", "rank", "view_count", "approx_timestamp",
            "duration", "title", "live_status", "in_folder"]
    with open(f"{out_dir}/views.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    with open(f"{out_dir}/views_match_report.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["channel", "n_thumbnails", "match_rate", "source_url"])
        w.writerows(sorted(report))
    print("done", len(all_rows), "rows", flush=True)


if __name__ == "__main__":
    main()
