"""One row per val/test thumbnail with an eligible lift: object, face, emotion and overlay-text features.

Inputs (all joined on video_id):
* fine-tuned Grounding DINO detections   experiments/object_detection/labeled_dataset/finetuned_detections.csv
* lift (D-104)                           experiments/thumbnail_entropy/data/analysis_table.csv (eligible rows only)
* faces (Nick)                           results/face_detection/full_run/faces_final.csv (is_real == 1)
* emotion per face (Nick)                results/emotion/expressiveness.csv
* OCR of the `overlayed text` boxes      experiments/object_regression/data/ocr/overlay_text_boxes.csv (optional)

Writes data/features_s<cutoff>.csv for each detector score cutoff (object and OCR features depend on it; face and
emotion features do not).

Usage:
    python experiments/object_regression/build_features.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DETECTIONS = REPO / "experiments" / "object_detection" / "labeled_dataset" / "finetuned_detections.csv"
MANIFEST = REPO / "experiments" / "object_detection" / "labeled_dataset" / "manifest.csv"
LIFT = REPO / "experiments" / "thumbnail_entropy" / "data" / "analysis_table.csv"
FACES = REPO / "results" / "face_detection" / "full_run" / "faces_final.csv"
EMOTION = REPO / "results" / "emotion" / "expressiveness.csv"
OCR = HERE / "data" / "ocr" / "overlay_text_boxes.csv"
OUT = HERE / "data"

CUTOFFS = [0.25, 0.35, 0.5]
MIN_IMAGES = 50  # a label gets its own presence feature only if it is in at least this many sample images
AREA_LABELS = ["person", "head", "overlayed text", "red arrow", "circle", "hand"]
OCR_MIN_CONF = 0.5  # as read_overlay_text.py's image summary
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def slug(label):
    return re.sub(r"\W+", "_", label.lower()).strip("_")


def union_area(boxes):
    """Share of the image covered by the union of normalized (x1, y1, x2, y2) boxes, on a 200 x 200 grid."""
    grid = np.zeros((200, 200), bool)
    for x1, y1, x2, y2 in boxes:
        grid[int(y1 * 200):int(np.ceil(y2 * 200)), int(x1 * 200):int(np.ceil(x2 * 200))] = True
    return grid.mean()


def third(v):
    return np.select([v < 1 / 3, v < 2 / 3], ["low", "mid"], "high")


def sample():
    m = pd.read_csv(MANIFEST)
    m = m[m.split.isin(["val", "test"])][["video_id", "split"]]
    lift = pd.read_csv(LIFT)
    lift = lift[lift.eligible == True][["channel", "video_id", "lift", "log_views"]]  # noqa: E712
    return m.merge(lift, on="video_id")


def object_features(det, ids):
    det = det[det.video_id.isin(ids)]
    feats = pd.DataFrame(index=pd.Index(ids, name="video_id"))
    feats["n_boxes"] = det.groupby("video_id").size()
    feats["n_labels"] = det.groupby("video_id").label.nunique()
    counts = det.groupby("label").video_id.nunique()
    for label in sorted(counts[counts >= MIN_IMAGES].index):
        feats[f"obj_{slug(label)}"] = det[det.label == label].groupby("video_id").size().gt(0)
        feats[f"n_{slug(label)}"] = det[det.label == label].groupby("video_id").size()
    for label in AREA_LABELS:
        g = det[det.label == label].groupby("video_id")
        feats[f"area_{slug(label)}"] = g.apply(lambda d: union_area(d[["x1_norm", "y1_norm", "x2_norm", "y2_norm"]].to_numpy()))
    return feats.fillna(0).astype(float)


def face_features(ids):
    f = pd.read_csv(FACES)
    f = f[(f.is_real == 1) & f.video_id.isin(ids)].assign(area=lambda d: d.w * d.h)
    feats = pd.DataFrame(index=pd.Index(ids, name="video_id"))
    feats["n_faces"] = f.groupby("video_id").size()
    feats = feats.fillna(0)
    feats["has_face"] = feats.n_faces.gt(0).astype(float)

    big = f.sort_values("area", ascending=False).drop_duplicates("video_id").set_index("video_id")
    feats["face_area"] = big.area  # NaN without a face: these run on face images only
    for axis, col in [("x", "cx"), ("y", "cy")]:
        t = pd.Series(third(big[col].to_numpy()), index=big.index)
        for k in ["low", "mid", "high"]:
            feats[f"face_{axis}_{k}"] = t.eq(k).astype(float)

    e = pd.read_csv(EMOTION)
    e["video_id"] = e.image.str.split("/").str[1].str.removesuffix(".jpg")  # its `channel` column is mis-parsed
    e = e.merge(big.reset_index()[["video_id", "face_idx"]], on=["video_id", "face_idx"]).set_index("video_id")
    feats["emo_arousal"] = e.arousal
    feats["emo_valence"] = e.valence
    feats["emo_not_neutral"] = e.not_neutral
    for k in EMOTIONS:
        feats[f"emo_is_{k}"] = e.pred.eq(k).astype(float).reindex(feats.index)
    return feats


def is_junk(text):
    """OCR hallucinations on rulers and scales: long runs of numbers ("1/2/3/.../130")."""
    return bool(re.fullmatch(r"[\d\s/.,:-]+", text)) and len(re.findall(r"\d+", text)) >= 5


def text_features(ids, cutoff):
    feats = pd.DataFrame(index=pd.Index(ids, name="video_id"))
    if not OCR.exists():
        return feats
    o = pd.read_csv(OCR, keep_default_na=False)
    o["video_id"] = o.image.str.split("/").str[-1].str.removesuffix(".jpg")
    o = o[o.video_id.isin(ids) & (o.det_score >= cutoff) & (o.ocr_conf >= OCR_MIN_CONF) & (o.n_chars > 0)]
    o = o[~o.text.map(is_junk)]
    o = o[~o.assign(t=o.text.str.lower()).duplicated(["video_id", "t"])]  # duplicate boxes read the same text twice
    g = o.groupby("video_id")
    text = g.text.agg(" ".join)
    letters = text.str.count(r"[A-Za-z]")
    feats["has_text"] = text.reindex(feats.index).notna().astype(float)
    feats["n_words"] = g.n_words.sum()
    feats["n_chars"] = g.n_chars.sum()
    feats["text_area"] = g.apply(lambda d: union_area(d[["x1_norm", "y1_norm", "x2_norm", "y2_norm"]].to_numpy()))
    feats[["n_words", "n_chars", "text_area"]] = feats[["n_words", "n_chars", "text_area"]].fillna(0)
    # defined only for images with read text
    feats["caps_share"] = (text.str.count(r"[A-Z]") / letters).where(letters > 0)
    feats["txt_digit"] = text.str.contains(r"\d").astype(float)
    feats["txt_question"] = text.str.contains(r"\?").astype(float)
    feats["txt_exclaim"] = text.str.contains("!").astype(float)
    feats["txt_all_caps"] = (feats.caps_share > 0.9).astype(float).where(feats.caps_share.notna())
    return feats


def main():
    s = sample()
    ids = list(s.video_id)
    det = pd.read_csv(DETECTIONS).assign(video_id=lambda d: d.image.str.removesuffix(".jpg"))
    faces = face_features(ids)
    print(f"{len(s)} images, {s.channel.nunique()} channels; OCR {'found' if OCR.exists() else 'missing, text skipped'}")
    for cut in CUTOFFS:
        obj = object_features(det[det.score >= cut], ids)
        txt = text_features(ids, cut)
        out = s.set_index("video_id").join([obj, faces, txt])
        path = OUT / f"features_s{int(cut * 100):02d}.csv"
        out.to_csv(path)
        n_obj = sum(c.startswith("obj_") for c in out)
        print(f"  score >= {cut}: {n_obj} labels with >= {MIN_IMAGES} images, {out.shape[1]} columns -> {path.name}")


if __name__ == "__main__":
    main()
