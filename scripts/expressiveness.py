"""
Facial expressiveness as deviation from neutral, instead of specific emotion classes.
Uses the hsemotion_va outputs already computed (no model rerun, no new labels).

Scores per face:
  not_neutral   1 - p_neutral
  va_dist       distance of (valence, arousal) from the neutral point (default: median VA of faces the model calls neutral)
  chan_dev      distance of the face's feature vector [7 probs, valence, arousal] from the channel's median face
                (removes "this person always looks intense"); needs >= --min-faces faces in the channel
  combo         mean of the rank-normalised scores above

Validation: Spearman of each score vs your hand-labeled intensity (low/medium/high) on the benchmark crops.
Larger is better; compare with arousal alone (about 0.36 before).

USAGE (Colab):
  !python expressiveness.py --preds /content/drive/MyDrive/emotion_pilot/emotions_hsemotion_va.csv /content/drive/MyDrive/emotion_holdout/emotions_hsemotion_va.csv --bench /content/drive/MyDrive/emotion_bench --faces /content/drive/MyDrive/face_run/faces_final.csv --out /content/drive/MyDrive/expressiveness.csv
The bench folder's own emotions_hsemotion_va.csv is used for the labeled crops if present.
Caveat: 47 labels; a rho difference under about 0.15 is not distinguishable.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EMOS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
PC = [f"p_{e}" for e in EMOS]


def rank01(x):
    return pd.Series(x).rank(pct=True).values


def score(d, min_faces):
    d = d.copy()
    d["not_neutral"] = 1 - d.p_neutral
    neu = d[d.pred == "neutral"] if (d.pred == "neutral").sum() >= 20 else d
    c = np.array([neu.valence.median(), neu.arousal.median()])
    d["va_dist"] = np.hypot(d.valence - c[0], d.arousal - c[1])
    X = d[PC + ["valence", "arousal"]].values.astype(float)
    # scale so probabilities and VA contribute comparably
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    dev = np.full(len(d), np.nan)
    for ch, ix in d.groupby("channel").indices.items():
        if len(ix) >= min_faces:
            med = np.median(X[ix], axis=0)
            dev[ix] = np.linalg.norm(X[ix] - med, axis=1)
    d["chan_dev"] = dev
    parts = [rank01(d[k].values) for k in ["not_neutral", "va_dist"]]
    cd = d.chan_dev.fillna(d.chan_dev.median()).values
    parts.append(rank01(cd))
    d["combo"] = np.mean(parts, axis=0)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--faces", required=True)
    ap.add_argument("--bench", default=None)
    ap.add_argument("--out", default="expressiveness.csv")
    ap.add_argument("--min-faces", type=int, default=15)
    a = ap.parse_args()

    P = pd.concat([pd.read_csv(p) for p in a.preds], ignore_index=True)
    if a.bench and (Path(a.bench) / "emotions_hsemotion_va.csv").exists():
        P = pd.concat([P, pd.read_csv(Path(a.bench) / "emotions_hsemotion_va.csv")], ignore_index=True)
    P = P.drop_duplicates(["image", "face_idx"])
    f = pd.read_csv(a.faces)
    if "channel" not in f:
        f["channel"] = f.image.map(lambda s: Path(s).parent.name)
    d = P.merge(f[["image", "face_idx", "channel"]], on=["image", "face_idx"])
    d = score(d, a.min_faces)
    d.to_csv(a.out, index=False)
    print(f"{len(d)} faces, {d.channel.nunique()} channels -> {a.out}")

    if not a.bench:
        return
    b = Path(a.bench)
    lab = pd.read_csv(b / "labels.csv")
    bf = pd.read_csv(b / "bench_faces.csv")[["crop_id", "image", "face_idx"]]
    lab = lab.merge(bf, on=["crop_id", "image"])
    lab = lab[lab.intensity.isin(["low", "medium", "high"])]
    lab["inten"] = lab.intensity.map({"low": 0, "medium": 1, "high": 2})
    m = lab.merge(d, on=["image", "face_idx"])
    print(f"\n{len(m)} hand-labeled crops with intensity; Spearman vs intensity (bootstrap 95% CI):")
    rng = np.random.RandomState(0)
    for k in ["arousal", "not_neutral", "va_dist", "chan_dev", "combo"]:
        mm = m.dropna(subset=[k])
        if len(mm) < 10:
            print(f"  {k:12s} too few rows ({len(mm)})")
            continue
        r = spearmanr(mm[k], mm.inten)[0]
        bs = [spearmanr(mm[k].values[i], mm.inten.values[i])[0]
              for i in (rng.randint(0, len(mm), len(mm)) for _ in range(500))]
        print(f"  {k:12s} rho {r:+.2f}  [{np.nanpercentile(bs, 2.5):+.2f}, {np.nanpercentile(bs, 97.5):+.2f}]  n={len(mm)}")


if __name__ == "__main__":
    main()
