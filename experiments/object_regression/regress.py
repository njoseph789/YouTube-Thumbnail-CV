"""Per-feature regressions of lift on the thumbnail features, one feature at a time (same setup as D-104).

For each feature: lift and the feature are demeaned within channel, OLS without a constant, standard errors
clustered by channel. Binary features keep their 0/1 scale, so the coefficient is the lift difference between
thumbnails with and without it (pct = 10**coef - 1, the difference in views). Continuous features are divided by
their within-channel SD, so the coefficient is per 1 SD. Features that are NaN for some images (emotion: no face;
caps share and punctuation: no read text) run on the images where they are defined. Benjamini-Hochberg FDR across
all features of one score cutoff.

Components (score >= 0.25 only): each component's features (objects, faces & expression, text, and all together) in
one within-channel model. Two checks that the component as a whole predicts lift:
* permutation: lift shuffled within channel 2,000 times; share of shuffled fits (R²) the real fit beats.
* prediction: 5-fold cross-validation over videos. The baseline guesses each held-out video's channel mean lift
  (from the training videos); the model adds the component's within-channel OLS prediction. Typical miss =
  10 ** mean |lift - prediction| (a factor on views), and the share of videos where the model gets the side of the
  channel baseline right (above or below).
NaN features (no face, no text) are set to 0 here, next to the has_face / has_text flags; the left-out baselines are
the middle face position on each axis and the neutral emotion.

Usage:
    python experiments/object_regression/regress.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "results"
NOT_FEATURES = {"video_id", "channel", "split", "lift", "log_views"}
MIN_POSITIVE = 30  # binary features need at least this many images with the feature
N_PERM, N_FOLDS, SEED = 2000, 5, 0
FACE_COLS = (["has_face", "n_faces", "face_area", "face_x_low", "face_x_high", "face_y_low", "face_y_high",
              "emo_arousal", "emo_valence", "emo_not_neutral"]
             + [f"emo_is_{e}" for e in ["angry", "disgust", "fear", "happy", "sad", "surprise"]])
TEXT_COLS = ["has_text", "n_words", "n_chars", "text_area", "caps_share", "txt_all_caps", "txt_digit",
             "txt_question", "txt_exclaim"]


def group(col):
    for prefix, name in [("obj_", "object"), ("area_", "object area"), ("face_", "face"), ("emo_", "emotion"),
                         ("txt_", "text"), ("caps_", "text")]:
        if col.startswith(prefix):
            return name
    return {"n_boxes": "object", "n_labels": "object", "n_faces": "face", "has_face": "face",
            "has_text": "text", "n_words": "text", "n_chars": "text", "text_area": "text"}.get(col, "other")


def fit(d, col):
    d = d[["channel", "lift", col]].dropna()
    binary = set(d[col].unique()) <= {0.0, 1.0}
    n_pos = int(d[col].sum()) if binary else None
    if d[col].nunique() < 2 or (binary and min(n_pos, len(d) - n_pos) < MIN_POSITIVE):
        return None
    demean = lambda s: s - s.groupby(d.channel).transform("mean")  # noqa: E731
    y, x = demean(d.lift), demean(d[col])
    if not binary:
        x = x / x.std()
    m = sm.OLS(y, x.to_frame()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.channel)[0]})
    b, se = m.params.iloc[0], m.bse.iloc[0]
    return {"feature": col, "group": group(col), "kind": "binary" if binary else "per SD",
            "n": len(d), "n_with": n_pos, "share_with": round(n_pos / len(d), 3) if binary else None,
            "coef": b, "se": se, "t": b / se, "p": m.pvalues.iloc[0],
            "pct_views": 10 ** b - 1, "pct_lo": 10 ** (b - 1.96 * se) - 1, "pct_hi": 10 ** (b + 1.96 * se) - 1}


def run(path):
    d = pd.read_csv(path)
    cols = [c for c in d if c not in NOT_FEATURES and not (c.startswith("n_") and c not in
            {"n_boxes", "n_labels", "n_faces", "n_words", "n_chars"})]  # per-label counts duplicate obj_*
    res = pd.DataFrame([r for c in cols if (r := fit(d, c))])
    res["q"] = multipletests(res.p, method="fdr_bh")[1]
    return res.sort_values("p").reset_index(drop=True)


def components(d, features):
    objects = [c for c in features if c.startswith(("obj_", "area_"))] + ["n_boxes", "n_labels"]
    return {"objects": objects, "faces": FACE_COLS, "text": TEXT_COLS, "all": objects + FACE_COLS + TEXT_COLS}


def demean_by(a, groups):
    return a - pd.DataFrame(a).groupby(groups).transform("mean").to_numpy()


def r2(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ b) ** 2).sum() / (y ** 2).sum()


def permutation(d, cols, perms, ch):
    X = demean_by(d[cols].fillna(0).to_numpy(float), ch)
    y = demean_by(d.lift.to_numpy()[:, None], ch)[:, 0]
    real = r2(X, y)
    null = np.array([r2(X, yy) for yy in perms])
    return {"r2": real, "perm_median": np.median(null), "perm_lo": np.quantile(null, 0.025),
            "perm_hi": np.quantile(null, 0.975), "perm_beaten": (null < real).mean()}


def cross_validate(d, cols, fold):
    """Out-of-fold predictions: channel mean lift from training videos, plus the within-channel OLS part."""
    y, ch = d.lift.to_numpy(), d.channel.to_numpy()
    base, pred = np.zeros(len(d)), np.zeros(len(d))
    X = d[cols].fillna(0).to_numpy(float) if cols else None
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        cm = pd.Series(y[tr]).groupby(ch[tr]).mean()
        base[te] = pd.Series(ch[te]).map(cm).fillna(0).to_numpy()
        pred[te] = base[te]
        if cols:
            xm = pd.DataFrame(X[tr]).groupby(ch[tr]).mean()
            b = np.linalg.lstsq(X[tr] - xm.reindex(ch[tr]).to_numpy(),
                                y[tr] - pd.Series(ch[tr]).map(cm).to_numpy(), rcond=None)[0]
            pred[te] += (X[te] - xm.reindex(ch[te]).fillna(0).to_numpy()) @ b
    return base, pred


def run_components(path, features):
    d = pd.read_csv(path)
    ch = pd.factorize(d.channel)[0]
    y = demean_by(d.lift.to_numpy()[:, None], ch)[:, 0]
    rng = np.random.default_rng(SEED)
    idx = [np.flatnonzero(ch == c) for c in range(ch.max() + 1)]
    perms = []
    for _ in range(N_PERM):
        yy = y.copy()
        for ix in idx:
            yy[ix] = y[rng.permutation(ix)]
        perms.append(yy)
    fold = np.random.default_rng(SEED).integers(0, N_FOLDS, len(d))
    base, _ = cross_validate(d, None, fold)
    miss_base = np.abs(d.lift - base).mean()
    rows = [{"component": "channel baseline", "k": 0, "cv_typical_miss": 10 ** miss_base}]
    for name, cols in components(d, features).items():
        _, pred = cross_validate(d, cols, fold)
        miss = np.abs(d.lift - pred).mean()
        rows.append({"component": name, "k": len(cols), **permutation(d, cols, perms, ch),
                     "cv_typical_miss": 10 ** miss, "cv_vs_baseline": miss / miss_base - 1,
                     "cv_right_side": np.mean(np.sign(pred - base) == np.sign(d.lift - base))})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    for path in sorted(DATA.glob("features_s*.csv")):
        res = run(path)
        res.to_csv(OUT / path.name.replace("features", "regression"), index=False, float_format="%.5g")
        sig = res[res.q < 0.05]
        print(f"\n{path.stem}: {len(res)} features, {len(sig)} with q < 0.05")
        show = res.head(15).assign(pct=lambda r: (100 * r.pct_views).round(1)).round({"p": 4, "q": 3, "t": 2})
        print(show[["feature", "kind", "n", "n_with", "pct", "t", "p", "q"]].to_string(index=False))

    comp = run_components(DATA / "features_s25.csv", run(DATA / "features_s25.csv").feature)
    comp.to_csv(OUT / "components_s25.csv", index=False, float_format="%.5g")
    print("\ncomponents (score >= 0.25): permutation and 5-fold prediction")
    print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
