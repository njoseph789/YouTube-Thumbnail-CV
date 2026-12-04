"""Build the pseudo-labelled COCO dataset: Drive thumbnails -> trial 7 Grounding DINO base labels.

Drive layout (shared drive "Computer Vision"): data/raw (the scraper's per-creator folders),
data/labelled training, data/val, data/test (flat folders of <video_id>.jpg).

Stages (each one is resumable; run them one at a time or together):

1. manifest  Read the BigQuery `videos` table and assign every video a split, per creator by
             `published_at`: the oldest 70% train, the next 15% val, the newest 15% test
             (docs/thumbnail_generation_research.md, milestone 1). -> <out>/manifest.csv
2. download  Download the raw thumbnails from Drive (by `drive_file_id`) into
             images/full_dataset/<creator>/<video_id>.jpg. Default: the train split only, which is
             all the label stage needs. Files already there are skipped.
3. label     Run Grounding DINO base, fp32, the same way as trial 2 (run_baseline.detect_image with the
             base keyword list), on the images of the splits in --splits (default: train only).
             Raw detections are appended to <out>/raw_base_detections.csv every few images and the
             finished images are listed in <out>/progress.tsv, so it can be stopped and resumed.
4. export    Apply the trial 7 rules (drop_inner_boxes.apply_trial: label drops, inner boxes, epic games
             logo / red arrow rules, relabelling) to the raw detections and write one COCO json per
             labelled split. file_name is <video_id>.jpg, relative to the Drive split folder.
             -> <out>/coco/<split>.json
5. publish   Copy the images inside Drive (server side, nothing is downloaded or uploaded) into
             data/labelled training (labelled train images only), data/val and data/test. Needs write
             access: the first run opens a browser login and saves token_upload.json.
6. bigquery Load the labels into a NEW BigQuery table, youtube_thumbnails.pseudo_labels: one row per
             labelled image with its boxes as a repeated record (images without boxes are kept). No
             existing table is touched; the stage refuses to run if the table exists unless --replace
             is given, which only ever drops and recreates this one table. --dry-run shows a row.

Google access is limited to what each stage needs (read-only for manifest and download). The tokens
(token_readonly.json, token_upload.json) are git-ignored like client_secret*.json.

Usage (compviz venv):
    python experiments/object_detection/label_dataset.py manifest
    python experiments/object_detection/label_dataset.py download
    python experiments/object_detection/label_dataset.py label            # train split, about 13 hours
    python experiments/object_detection/label_dataset.py export
    python experiments/object_detection/label_dataset.py publish
    python experiments/object_detection/label_dataset.py bigquery
    python experiments/object_detection/label_dataset.py all --limit 20   # small end-to-end test
"""
import argparse
import csv
import glob
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from drop_inner_boxes import RELABEL_TRIAL7, apply_trial, trial_rules  # noqa: E402
from prompts import keywords_for, prompts_for, BOX_THRESHOLD, TEXT_THRESHOLD  # noqa: E402
from run_baseline import DET_COLS, detect_image, device_name, load_detector, pick_device, sync  # noqa: E402

PROJECT = "youtube-scraper-512714"
TABLE = f"{PROJECT}.youtube_thumbnails.videos"
READ_SCOPES = ["https://www.googleapis.com/auth/drive.readonly",
               "https://www.googleapis.com/auth/bigquery.readonly"]
WRITE_SCOPES = ["https://www.googleapis.com/auth/drive",
                "https://www.googleapis.com/auth/bigquery"]
LABELS_TABLE = f"{PROJECT}.youtube_thumbnails.pseudo_labels"  # new table, only for this data
READ_TOKEN = ROOT / "token_readonly.json"
WRITE_TOKEN = ROOT / "token_upload.json"
DATA_FOLDER = "1O8yuFLFSJRd-TD_JtUM02dTOs93fd-f4"  # "data" in the Computer Vision shared drive
DRIVE_SPLIT_FOLDER = {"train": "labelled training", "val": "val", "test": "test"}  # names under data/
SPLIT_FRACTIONS = (0.70, 0.15)  # train, val; test is the rest
MODEL = "base"
FINAL_TRIAL = 7  # the trial whose post-processing is applied
TIMEOUT = 60
FLUSH_EVERY = 20  # images
MAX_CONSECUTIVE_ERRORS = 5  # the label stage stops (it does not skip on) after this many failures in a row
DRIVE = "https://www.googleapis.com/drive/v3/files"


# ----------------------------------------------------------------------------- Google access
def get_credentials(write=False):
    try:
        import google.colab  # noqa: F401  only importable on Colab, also in a "!python" subprocess
        on_colab = True
    except ImportError:
        on_colab = False
    if on_colab:  # the notebook ran auth.authenticate_user(), which saves default credentials
        import google.auth

        return google.auth.default()[0]
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    scopes, token = (WRITE_SCOPES, WRITE_TOKEN) if write else (READ_SCOPES, READ_TOKEN)
    creds = Credentials.from_authorized_user_file(str(token), scopes) if token.exists() else None
    if creds and not creds.valid:
        try:
            creds.refresh(Request())
        except Exception:  # expired or revoked: log in again
            creds = None
    if not creds:
        from google_auth_oauthlib.flow import InstalledAppFlow

        secrets = glob.glob(str(ROOT / "client_secret*.json"))
        if not secrets:
            sys.exit("No client_secret*.json in the repo folder. See Scraper_SETUP.md.")
        creds = InstalledAppFlow.from_client_secrets_file(secrets[0], scopes).run_local_server(port=0)
    token.write_text(creds.to_json())
    return creds


def safe_name(name):
    """Folder name for a creator: no characters Windows does not allow."""
    return re.sub(r'[<>:"/\\|?*]', "_", name).strip(" .") or "unknown"


# ----------------------------------------------------------------------------- 1. manifest
def assign_splits(df):
    """Per creator, by published_at (oldest first): 70% train, 15% val, the rest test."""
    df = df.sort_values(["channel_id", "published_at", "video_id"]).reset_index(drop=True)
    split = []
    for _, g in df.groupby("channel_id", sort=False):
        n = len(g)
        n_train = round(n * SPLIT_FRACTIONS[0])
        n_val = round(n * SPLIT_FRACTIONS[1])
        split += ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
    df["split"] = split
    return df


def stage_manifest(out):
    from google.cloud import bigquery

    bq = bigquery.Client(project=PROJECT, credentials=get_credentials())
    table = bq.get_table(TABLE)
    want = {"video_id", "channel_id", "channel_title", "published_at", "drive_file_id"}
    rows = bq.list_rows(table, selected_fields=[f for f in table.schema if f.name in want])
    df = pd.DataFrame([dict(r) for r in rows])
    df["published_at"] = pd.to_datetime(df.published_at, utc=True)
    df["creator"] = df.channel_title.map(safe_name)
    df = assign_splits(df)
    df["image"] = df.video_id + ".jpg"
    df["file"] = df.creator + "/" + df.video_id + ".jpg"  # relative to the images folder
    df.insert(0, "image_id", range(1, len(df) + 1))
    out.mkdir(parents=True, exist_ok=True)
    df[["image_id", "image", "video_id", "channel_id", "channel_title", "creator", "published_at",
        "drive_file_id", "split", "file"]].to_csv(out / "manifest.csv", index=False)
    print(f"manifest: {len(df)} videos, {df.channel_id.nunique()} creators -> {out / 'manifest.csv'}")
    print(df.split.value_counts().to_dict())
    return df


def read_manifest(out):
    path = out / "manifest.csv"
    if not path.exists():
        sys.exit(f"{path} not found: run the manifest stage first")
    return pd.read_csv(path, parse_dates=["published_at"])


def select(manifest, splits, limit):
    m = manifest[manifest.split.isin(splits)]
    return m.head(limit) if limit else m


# ----------------------------------------------------------------------------- 2. download
def stage_download(out, images_dir, splits, limit, workers):
    from google.auth.transport.requests import AuthorizedSession

    manifest = select(read_manifest(out), splits, limit)
    todo = [r for r in manifest.itertuples() if not (images_dir / r.file).exists()]
    print(f"download: {len(manifest)} images selected, {len(todo)} missing -> {images_dir}")
    if not todo:
        return
    session = AuthorizedSession(get_credentials())
    failed = []

    def fetch(r):
        dest = images_dir / r.file
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{DRIVE}/{r.drive_file_id}?alt=media&supportsAllDrives=true"
        for attempt in range(5):
            try:
                resp = session.get(url, timeout=TIMEOUT)
                if resp.status_code == 200:
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(resp.content)
                    tmp.replace(dest)
                    return
                if resp.status_code in (403, 429, 500, 502, 503):  # rate limit or transient
                    time.sleep(2 ** attempt)
                    continue
                break
            except Exception:
                time.sleep(2 ** attempt)
        failed.append(r.image)

    with ThreadPoolExecutor(workers) as pool:
        list(tqdm(pool.map(fetch, todo), total=len(todo), desc="download"))
    if failed:
        print(f"WARNING: {len(failed)} downloads failed (run the stage again to retry): {failed[:5]} ...")


# ----------------------------------------------------------------------------- 3. label
def stage_label(out, images_dir, splits, limit):
    import torch

    manifest = select(read_manifest(out), splits, limit)
    progress = out / "progress.tsv"
    raw_csv = out / "raw_base_detections.csv"
    done = set()
    if progress.exists():
        done = {line.split("\t")[0] for line in progress.read_text(encoding="utf-8").splitlines()}
    todo = [r for r in manifest.itertuples() if r.image not in done]
    print(f"label: {len(manifest)} images selected ({','.join(splits)}), {len(done & set(manifest.image))} "
          f"already done, {len(todo)} to do")
    if not todo:
        return

    device = pick_device()
    print(f"device={device_name(device)}  model={MODEL}  fp32  trial 2 keyword list")
    detector = load_detector(MODEL, device, fp16=False)
    keywords = keywords_for(MODEL, 2)
    prompts = prompts_for(MODEL, 2)

    new_file = not raw_csv.exists()
    f_raw = open(raw_csv, "a", newline="", encoding="utf-8")
    f_prog = open(progress, "a", encoding="utf-8")
    w = csv.writer(f_raw)
    if new_file:
        w.writerow(DET_COLS)
    errors = open(out / "errors.txt", "a", encoding="utf-8")
    t0, n_done, streak = time.perf_counter(), 0, 0
    try:
        for r in tqdm(todo, desc="label"):
            path = images_dir / r.file
            try:
                img = Image.open(path).convert("RGB")
                with torch.inference_mode():
                    det_rows, _ = detect_image(MODEL, img, r.image, keywords, prompts, detector, device,
                                               BOX_THRESHOLD, TEXT_THRESHOLD, fp16=False)
            except Exception as e:  # missing or broken image: note it and carry on
                errors.write(f"{r.image}\t{type(e).__name__}: {e}\n")
                streak += 1
                if streak >= MAX_CONSECUTIVE_ERRORS:  # e.g. GPU out of memory: do not burn through the dataset
                    errors.flush()
                    sys.exit(f"label: stopping after {streak} errors in a row (last: {type(e).__name__}: {e}). "
                             "Fix the cause and rerun; finished images are kept.")
                continue
            streak = 0
            w.writerows(det_rows)
            f_prog.write(f"{r.image}\t{img.width}\t{img.height}\n")
            n_done += 1
            if n_done % FLUSH_EVERY == 0:
                f_raw.flush(), f_prog.flush(), errors.flush()
    finally:
        sync(device)
        for f in (f_raw, f_prog, errors):
            f.close()
    dt = time.perf_counter() - t0
    print(f"label: {n_done} images in {dt / 60:.1f} min ({dt / max(n_done, 1):.2f} s/image)")


# ----------------------------------------------------------------------------- 4. export
def categories():
    """Final label set after trial 7: base trial 2 keywords minus dropped labels and relabelled sources."""
    drop = trial_rules(FINAL_TRIAL)[0]
    cats = {}
    for cat, kws in keywords_for(MODEL, 2).items():
        for kw in kws:
            if kw not in drop and kw not in RELABEL_TRIAL7:
                cats[kw] = cat
    for new in set(RELABEL_TRIAL7.values()):
        cats.setdefault(new, "overlays" if new == "overlayed text" else "people")
    return cats


def load_final(out):
    """(manifest rows of the labelled images, image sizes, trial 7 boxes) from progress.tsv and the raw detections."""
    manifest = read_manifest(out)
    progress = out / "progress.tsv"
    if not progress.exists():
        sys.exit("progress.tsv not found: run the label stage first")
    sizes = pd.read_csv(progress, sep="\t", header=None, names=["image", "width", "height"])
    sizes = sizes.drop_duplicates("image").set_index("image")
    raw = pd.read_csv(out / "raw_base_detections.csv")
    raw = raw[raw.image.isin(sizes.index)]
    final, _, _ = apply_trial(raw, FINAL_TRIAL, MODEL)
    final = final.reset_index(drop=True)
    if "original_label" not in final:
        final["original_label"] = final.label
    return manifest[manifest.image.isin(sizes.index)], sizes, final


def stage_export(out):
    m, sizes, final = load_final(out)
    cats = categories()
    cat_id = {name: i for i, name in enumerate(sorted(cats), start=1)}
    unknown = set(final.label) - set(cat_id)
    if unknown:
        sys.exit(f"labels not in the category list: {unknown}")
    category_list = [{"id": cat_id[n], "name": n, "supercategory": cats[n]} for n in sorted(cats)]

    coco_dir = out / "coco"
    coco_dir.mkdir(exist_ok=True)
    for split, g in m.groupby("split"):
        imgs, anns = [], []
        by_image = {k: v for k, v in final[final.image.isin(g.image)].groupby("image")}
        for r in g.itertuples():
            imgs.append({
                "id": int(r.image_id), "file_name": r.image, "creator": r.creator, "width": int(sizes.at[r.image, "width"]),
                "height": int(sizes.at[r.image, "height"]), "video_id": r.video_id,
                "channel_id": r.channel_id, "channel_title": r.channel_title,
                "published_at": r.published_at.isoformat(), "split": split,
            })
            for d in by_image.get(r.image, pd.DataFrame()).itertuples():
                w, h = d.x2 - d.x1, d.y2 - d.y1
                anns.append({
                    "id": len(anns) + 1, "image_id": int(r.image_id), "category_id": cat_id[d.label],
                    "bbox": [round(d.x1, 1), round(d.y1, 1), round(w, 1), round(h, 1)],
                    "area": round(w * h, 1), "iscrowd": 0, "score": round(float(d.score), 5),
                    "original_label": d.original_label, "prompt_category": d.prompt_category,
                })
        coco = {
            "info": {"description": "Pseudo-labels from Grounding DINO base (trial 7 pipeline); not hand checked",
                     "split": split},
            "images": imgs, "annotations": anns, "categories": category_list,
        }
        (coco_dir / f"{split}.json").write_text(json.dumps(coco), encoding="utf-8")
        print(f"export: {split}: {len(imgs)} images, {len(anns)} boxes -> {coco_dir / (split + '.json')}")


# ----------------------------------------------------------------------------- 5. publish (Drive)
def drive_children(session, folder_id, folders_only=False):
    """{name: id} of the children of a Drive folder."""
    q = f"'{folder_id}' in parents and trashed = false"
    if folders_only:
        q += " and mimeType = 'application/vnd.google-apps.folder'"
    out, token = {}, None
    while True:
        r = session.get(DRIVE, params={
            "q": q, "fields": "nextPageToken, files(id,name)", "pageSize": 1000,
            "supportsAllDrives": "true", "includeItemsFromAllDrives": "true",
            **({"pageToken": token} if token else {})}, timeout=TIMEOUT)
        r.raise_for_status()
        out.update({f["name"]: f["id"] for f in r.json()["files"]})
        token = r.json().get("nextPageToken")
        if not token:
            return out


def stage_publish(out, splits, limit, workers):
    from google.auth.transport.requests import AuthorizedSession

    manifest = select(read_manifest(out), splits, limit)
    labelled = set()
    progress = out / "progress.tsv"
    if progress.exists():
        labelled = {line.split("\t")[0] for line in progress.read_text(encoding="utf-8").splitlines()}
    session = AuthorizedSession(get_credentials(write=True))
    folders = drive_children(session, DATA_FOLDER, folders_only=True)
    for split in splits:
        name = DRIVE_SPLIT_FOLDER[split]
        if name not in folders:
            sys.exit(f"folder '{name}' not found under the Drive data folder; found: {sorted(folders)}")
        m = manifest[manifest.split == split]
        if split == "train":  # only labelled images go into "labelled training"
            n_all = len(m)
            m = m[m.image.isin(labelled)]
            if len(m) < n_all:
                print(f"publish: only {len(m)} of {n_all} train images are labelled so far")
        existing = drive_children(session, folders[name])
        todo = [r for r in m.itertuples() if r.image not in existing]
        print(f"publish: {split} -> '{name}': {len(m)} images, {len(m) - len(todo)} already there, "
              f"{len(todo)} to copy")
        failed = []

        def copy(r):
            for attempt in range(6):
                try:
                    resp = session.post(f"{DRIVE}/{r.drive_file_id}/copy", params={"supportsAllDrives": "true"},
                                        json={"name": r.image, "parents": [folders[name]]}, timeout=TIMEOUT)
                    if resp.status_code == 200:
                        return
                    if resp.status_code in (403, 429, 500, 502, 503):  # rate limit or transient
                        time.sleep(2 ** attempt)
                        continue
                    break
                except Exception:
                    time.sleep(2 ** attempt)
            failed.append(r.image)

        with ThreadPoolExecutor(workers) as pool:
            list(tqdm(pool.map(copy, todo), total=len(todo), desc=f"publish {split}"))
        if failed:
            print(f"WARNING: {len(failed)} copies failed (run the stage again to retry): {failed[:5]} ...")


# ----------------------------------------------------------------------------- 6. bigquery (labels table)
def label_rows(out):
    """One row per labelled image; the boxes are a repeated record."""
    m, sizes, final = load_final(out)
    cats = categories()
    cat_id = {name: i for i, name in enumerate(sorted(cats), start=1)}
    now = pd.Timestamp.now(tz="UTC").isoformat()
    by_image = {k: v for k, v in final.groupby("image")}
    rows = []
    for r in m.itertuples():
        boxes = []
        for d in by_image.get(r.image, pd.DataFrame()).itertuples():
            w, h = d.x2 - d.x1, d.y2 - d.y1
            boxes.append({
                "label": d.label, "category_id": cat_id[d.label], "original_label": d.original_label,
                "prompt_category": d.prompt_category, "score": round(float(d.score), 5),
                "x": round(float(d.x1), 1), "y": round(float(d.y1), 1),
                "width": round(float(w), 1), "height": round(float(h), 1), "area": round(float(w * h), 1),
            })
        rows.append({
            "video_id": r.video_id, "image_id": int(r.image_id), "file_name": r.image, "split": r.split,
            "channel_id": r.channel_id, "channel_title": r.channel_title,
            "published_at": r.published_at.isoformat(), "width": int(sizes.at[r.image, "width"]),
            "height": int(sizes.at[r.image, "height"]), "drive_folder": DRIVE_SPLIT_FOLDER[r.split],
            "model": "IDEA-Research/grounding-dino-base fp32", "pipeline": "trial 7", "labelled_at": now,
            "boxes": boxes,
        })
    return rows


def stage_bigquery(out, replace, dry_run):
    from google.cloud import bigquery

    rows = label_rows(out)
    n_boxes = sum(len(r["boxes"]) for r in rows)
    print(f"bigquery: {len(rows)} images, {n_boxes} boxes -> {LABELS_TABLE}")
    if dry_run:
        print(json.dumps(next((r for r in rows if r["boxes"]), rows[0]), indent=1)[:1500])
        return
    S = bigquery.SchemaField
    schema = [
        S("video_id", "STRING", "REQUIRED"), S("image_id", "INTEGER"), S("file_name", "STRING"),
        S("split", "STRING"), S("channel_id", "STRING"), S("channel_title", "STRING"),
        S("published_at", "TIMESTAMP"), S("width", "INTEGER"), S("height", "INTEGER"),
        S("drive_folder", "STRING"), S("model", "STRING"), S("pipeline", "STRING"),
        S("labelled_at", "TIMESTAMP"),
        S("boxes", "RECORD", "REPEATED", fields=[
            S("label", "STRING"), S("category_id", "INTEGER"), S("original_label", "STRING"),
            S("prompt_category", "STRING"), S("score", "FLOAT"), S("x", "FLOAT"), S("y", "FLOAT"),
            S("width", "FLOAT"), S("height", "FLOAT"), S("area", "FLOAT"),
        ]),
    ]
    bq = bigquery.Client(project=PROJECT, credentials=get_credentials(write=True))
    exists = True
    try:
        bq.get_table(LABELS_TABLE)
    except Exception:
        exists = False
    if exists and not replace:
        sys.exit(f"{LABELS_TABLE} already exists; nothing was written. Use --replace to drop and recreate "
                 "this table (no other table is touched).")
    if exists:
        bq.delete_table(LABELS_TABLE)
    bq.create_table(bigquery.Table(LABELS_TABLE, schema=schema))
    job = bq.load_table_from_json(rows, LABELS_TABLE, job_config=bigquery.LoadJobConfig(
        schema=schema, write_disposition="WRITE_EMPTY"))
    job.result()
    print(f"bigquery: loaded {job.output_rows} rows into {LABELS_TABLE}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["manifest", "download", "label", "export", "publish", "bigquery", "all"])
    ap.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val", "test"],
                    help="splits to label (default: train)")
    ap.add_argument("--download-splits", nargs="+", default=["train"],
                    choices=["train", "val", "test"], help="splits to download (default: train)")
    ap.add_argument("--publish-splits", nargs="+", default=["train", "val", "test"],
                    choices=["train", "val", "test"], help="splits to copy into the Drive folders (default: all)")
    ap.add_argument("--replace", action="store_true",
                    help="bigquery stage: drop and recreate the pseudo_labels table if it exists")
    ap.add_argument("--dry-run", action="store_true", help="bigquery stage: print a row, write nothing")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images of each stage (smoke test)")
    ap.add_argument("--workers", type=int, default=6, help="parallel downloads")
    ap.add_argument("--out", type=Path, default=HERE / "labeled_dataset", help="outputs (manifest, detections, coco)")
    ap.add_argument("--images", type=Path, default=ROOT / "images" / "full_dataset", help="downloaded images")
    args = ap.parse_args()

    if args.stage in ("manifest", "all") and (args.stage == "manifest" or not (args.out / "manifest.csv").exists()):
        stage_manifest(args.out)
    if args.stage in ("download", "all"):
        # a smoke test (--limit) only downloads the splits it will label
        dl = args.splits if (args.limit and args.stage == "all") else args.download_splits
        stage_download(args.out, args.images, dl, args.limit, args.workers)
    if args.stage in ("label", "all"):
        stage_label(args.out, args.images, args.splits, args.limit)
    if args.stage in ("export", "all"):
        stage_export(args.out)
    if args.stage == "publish":  # writes to Drive, so never part of "all"
        stage_publish(args.out, args.publish_splits, args.limit, args.workers)
    if args.stage == "bigquery":  # writes to BigQuery, so never part of "all"
        stage_bigquery(args.out, args.replace, args.dry_run)


if __name__ == "__main__":
    main()
