"""One table per video joining everything the team produced, keyed by video_id.

    from data import load_table
    t = load_table()   # cached in generation/cache/table.csv after the first call

Sources (all on main):
  experiments/object_detection/labeled_dataset/manifest.csv   split (time-based per creator), published_at, file (Nathan)
  experiments/object_detection/labeled_dataset/coco/train.json "overlayed text" boxes, train split only (Nathan)
  results/face_detection/full_run/faces_final.csv              face boxes, all 18,768 images (Nick)
  experiments/thumbnail_entropy/data/analysis_table.csv        lift = success metric, entropy features (Collin)
  experiments/thumbnail_entropy/data/views.csv                 titles (Collin)

Columns added here:
  creator      the manifest's folder name (YouTube channel title, e.g. "A.M. Hoops")
  genre        draft creator -> genre mapping below (team to confirm)
  path         local image path (images/Thumbnail Images/<creator>/<video_id>.jpg, from fetch_thumbnails.py)
  has_face, has_real_face, face_x/y/w/h   the largest face box (any face), fractions of width/height
  has_text, text_x/y/w/h                  union of the "overlayed text" boxes (train split only; NaN elsewhere)
  perf         "high" / "mid" / "low": lift tercile within the creator (NaN if Collin had no lift for it)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
IMAGES = REPO / "images" / "Thumbnail Images"
CACHE = Path(__file__).resolve().parent / "cache" / "table.csv"

# Draft genre per creator, judged from channel content and recent titles. Needed for cross-genre
# generation (Option 2 from the 10/29 meeting). The team should confirm before it goes in the report.
GENRES = {
    "maker": ["Make With Miles", "colinfurze", "Hacksmith Industries", "James Bruton", "Allen Pan",
              "Michael Reeves", "Stuff Made Here", "William Osman", "I did a thing", "Simone Giertz",
              "DIY Perks", "PeterSripol", "Tom Stanton", "TheBackyardScientist", "Engineezy", "ElectroBOOM"],
    "science_tech": ["Veritasium", "SmarterEveryDay", "Mark Rober", "Steve Mould", "The Action Lab", "NileRed",
                     "Applied Science", "AlphaPhoenix", "Practical Engineering", "Fireship", "Good Work"],
    "gaming": ["Nanogenix", "Ironcane", "WolfeyVGC", "Summoning Salt"],
    "sports": ["A.M. Hoops", "Thinking Basketball", "JxmyHighroller", "whatslaps"],
    "comedy_commentary": ["Casually Explained", "Domics", "Degenerocity", "Sidetalk", "Drew Gooden",
                          "Incognito Mode", "EmpLemon", "Scamboli Reviews", "Almost Friday TV", "Trash Taste"],
    "food_music": ["Matt Stonie", "Kyle Tsuchiya", "Greyson Nekrutman"],
}
GENRE_OF = {c: g for g, cs in GENRES.items() for c in cs}


def _faces() -> pd.DataFrame:
    f = pd.read_csv(REPO / "results/face_detection/full_run/faces_final.csv")
    f["area"] = f.w * f.h
    real = f[f.is_real == 1].groupby("video_id").size().rename("n_real")
    big = f.sort_values("area", ascending=False).drop_duplicates("video_id").set_index("video_id")
    out = big[["x", "y", "w", "h"]].add_prefix("face_")
    out["n_faces"] = f.groupby("video_id").size()
    out = out.join(real)
    out["has_face"] = 1
    out["has_real_face"] = (out.n_real.fillna(0) > 0).astype(int)
    return out.drop(columns="n_real")


def _text_boxes() -> pd.DataFrame:
    c = json.loads((REPO / "experiments/object_detection/labeled_dataset/coco/train.json").read_text())
    text_id = next(x["id"] for x in c["categories"] if x["name"] == "overlayed text")
    imgs = {i["id"]: i for i in c["images"]}
    rows = []
    for a in c["annotations"]:
        if a["category_id"] == text_id:
            im = imgs[a["image_id"]]
            x, y, w, h = a["bbox"]
            rows.append((im["file_name"].rsplit(".", 1)[0], x / im["width"], y / im["height"],
                         (x + w) / im["width"], (y + h) / im["height"]))
    t = pd.DataFrame(rows, columns=["video_id", "x1", "y1", "x2", "y2"]).groupby("video_id")
    out = pd.DataFrame({"text_x": t.x1.min(), "text_y": t.y1.min()})
    out["text_w"] = t.x2.max() - out.text_x
    out["text_h"] = t.y2.max() - out.text_y
    out["has_text"] = 1
    labelled = pd.Index([i["file_name"].rsplit(".", 1)[0] for i in c["images"]], name="video_id")
    return out.reindex(labelled).fillna({"has_text": 0})


def build_table() -> pd.DataFrame:
    m = pd.read_csv(REPO / "experiments/object_detection/labeled_dataset/manifest.csv")
    t = m[["video_id", "split", "published_at", "file"]].copy()
    t["creator"] = t.file.str.split("/").str[0]
    t["path"] = [str(IMAGES / f) for f in t.file]
    t["genre"] = t.creator.map(GENRE_OF)
    t = t.drop(columns="file").set_index("video_id")

    a = pd.read_csv(REPO / "experiments/thumbnail_entropy/data/analysis_table.csv")
    a = a[a.eligible.astype(bool)].drop_duplicates("video_id").set_index("video_id")
    t = t.join(a[["lift", "H_gray", "colorfulness", "saturation", "brightness"]])
    v = pd.read_csv(REPO / "experiments/thumbnail_entropy/data/views.csv").drop_duplicates("video_id")
    t = t.join(v.set_index("video_id")[["title"]])

    t = t.join(_faces())
    t[["has_face", "has_real_face", "n_faces"]] = t[["has_face", "has_real_face", "n_faces"]].fillna(0).astype(int)
    t = t.join(_text_boxes())

    def tercile(s):
        r = s.rank(pct=True)
        return pd.cut(r, [0, 1 / 3, 2 / 3, 1], labels=["low", "mid", "high"]).astype(object)
    t["perf"] = t.groupby("creator").lift.transform(tercile)
    return t.reset_index()


def load_table(rebuild: bool = False) -> pd.DataFrame:
    if rebuild or not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        build_table().to_csv(CACHE, index=False)
    t = pd.read_csv(CACHE)
    t["exists"] = [Path(p).exists() for p in t.path]
    return t


if __name__ == "__main__":
    t = load_table(rebuild=True)
    print(t.shape)
    print(t.groupby("split").agg(n=("video_id", "size"), lift=("lift", "count"), face=("has_face", "mean"),
                                 text=("has_text", "mean"), title=("title", "count"), images=("exists", "sum")))
    print("creators without a genre:", sorted(set(t.creator) - set(GENRE_OF)))
