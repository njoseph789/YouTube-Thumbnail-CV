"""Entropy vs. view lift, and pixel PCA, for YouTube thumbnails.

Inputs (data/):  features.csv, thumbs_64x36.npy, views.csv
Outputs:         data/analysis_table.csv, data/results.json, figures/*.png

Usage: python3 -I src/analyze.py <project_dir> <thumbnail zip or folder>
"""
import json
import os
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for thumbsrc under python -I
from thumbsrc import ThumbSource

PROJ, ZIP_PATH = sys.argv[1], sys.argv[2]
DATA, FIG = f"{PROJ}/data", f"{PROJ}/figures"
FETCH_DATE = datetime(2026, 12, 3, tzinfo=timezone.utc).timestamp()
WINDOW = 10            # neighbours on each side for the rolling baseline
MIN_NEIGHBOURS = 6
MIN_AGE_DAYS = 30      # videos younger than this are still accumulating views
N_PCS = 50
RNG = np.random.default_rng(0)

ENTROPY = {
    "H_gray": "Grayscale entropy",
    "H_channels": "Per-channel RGB entropy",
    "H_color": "Joint colour entropy",
    "H_hue": "Hue entropy",
    "H_local": "Local (spatial) entropy",
    "png_bpp": "Compression complexity (PNG bits/px)",
    "edge_density": "Edge density",
}
CONTROLS = {
    "brightness": "Brightness",
    "contrast": "Contrast (luma SD)",
    "saturation": "Saturation",
    "colorfulness": "Colourfulness",
}

# ---- chart style (reference palette, light mode) ----------------------------
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", red="#ec4647", violet="#6a4ce2",
         ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2", neutral="#9c9c9c")
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"], "font.size": 10,
    "axes.edgecolor": C["axis"], "axes.labelcolor": C["ink2"], "axes.titlecolor": C["ink"],
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": C["ink2"], "ytick.color": C["ink2"], "axes.grid": True,
    "grid.color": C["grid"], "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def pct(beta_log10):
    """log10 lift coefficient -> % change in views."""
    return (10 ** beta_log10 - 1) * 100


# ============================================================================
# 1. Build the outcome: log10 views relative to a rolling channel baseline
# ============================================================================
views = pd.read_csv(f"{DATA}/views.csv")
views = views[~views["live_status"].isin(["is_live", "is_upcoming"])]
tab_priority = {"videos": 0, "streams": 1, "shorts": 2}
views["tp"] = views["tab"].map(tab_priority)
views = views.sort_values("tp").drop_duplicates(["channel", "video_id"], keep="first")
views["age_days"] = (FETCH_DATE - views["approx_timestamp"]) / 86400

base_rows = []
for (ch, tab), g in views.groupby(["channel", "tab"]):
    g = g.sort_values("rank").reset_index(drop=True)
    v = g["view_count"].to_numpy(dtype=float)
    ok = (v > 0) & ~(g["age_days"] < MIN_AGE_DAYS).to_numpy()
    logv = np.where(v > 0, np.log10(np.maximum(v, 1)), np.nan)
    for i in range(len(g)):
        lo, hi = max(0, i - WINDOW), min(len(g), i + WINDOW + 1)
        idx = [j for j in range(lo, hi) if j != i and ok[j]]
        base = np.median(logv[idx]) if len(idx) >= MIN_NEIGHBOURS else np.nan
        base_rows.append((ch, g.at[i, "video_id"], tab, base, len(idx), ok[i]))
base = pd.DataFrame(base_rows, columns=["channel", "video_id", "tab", "log_baseline", "n_neigh", "eligible"])
views = views.merge(base, on=["channel", "video_id", "tab"])
views["log_views"] = np.log10(views["view_count"].where(views["view_count"] > 0))
views["lift"] = views["log_views"] - views["log_baseline"]

feat = pd.read_csv(f"{DATA}/features.csv")
thumbs = np.load(f"{DATA}/thumbs_64x36.npy")
feat["row"] = np.arange(len(feat))
df = feat.merge(views, on=["channel", "video_id"], how="left")

coverage = dict(
    thumbnails=int(len(feat)),
    matched_to_youtube=int(df["view_count"].notna().sum()),
    by_tab=df["tab"].value_counts().to_dict(),
)

# Main analysis set: long-form uploads (videos + streams tabs), settled, with a baseline
ana = df[(df["tab"].isin(["videos", "streams"])) & df["eligible"].fillna(False).astype(bool)
         & df["lift"].notna()].copy()
counts = ana["channel"].value_counts()
ana = ana[ana["channel"].isin(counts[counts >= 20].index)].reset_index(drop=True)
coverage["analysis_n"] = int(len(ana))
coverage["analysis_channels"] = int(ana["channel"].nunique())
coverage["shorts_matched"] = int((df["tab"] == "shorts").sum())
ana.to_csv(f"{DATA}/analysis_table.csv", index=False)

# within-channel standardisation: demean by channel, divide by pooled within-channel SD
def within_z(s, groups):
    d = s - s.groupby(groups).transform("mean")
    return d / d.std()

for col in list(ENTROPY) + list(CONTROLS):
    ana[f"z_{col}"] = within_z(ana[col], ana["channel"])
ana["lift_w"] = ana["lift"] - ana.groupby("channel")["lift"].transform("mean")
ana["was_4x3_w"] = ana["was_4x3"].astype(float) - ana.groupby("channel")["was_4x3"].transform("mean")


def ols_cluster(y, X, groups):
    X = sm.add_constant(X, has_constant="add")
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})


results = dict(coverage=coverage, settings=dict(window=WINDOW, min_neighbours=MIN_NEIGHBOURS,
               min_age_days=MIN_AGE_DAYS, n_pcs=N_PCS, fetch_date="2026-12-03"))
results["lift_summary"] = dict(
    sd=float(ana["lift"].std()), median=float(ana["lift"].median()),
    p10=float(ana["lift"].quantile(0.1)), p90=float(ana["lift"].quantile(0.9)),
    share_2x_over=float((ana["lift"] > np.log10(2)).mean()),
    share_half_under=float((ana["lift"] < np.log10(0.5)).mean()),
)

# ============================================================================
# 2. Entropy vs lift
# ============================================================================
uni = []
for col, label in ENTROPY.items():
    z = ana[f"z_{col}"]
    m1 = ols_cluster(ana["lift_w"], z.to_frame(), ana["channel"])
    m2 = ols_cluster(ana["lift_w"], pd.DataFrame({"z": z, "z2": z ** 2 - (z ** 2).mean()}), ana["channel"])
    ctrl = pd.concat([z.rename("z")] + [ana[f"z_{c}"] for c in CONTROLS] + [ana["was_4x3_w"]], axis=1)
    m3 = ols_cluster(ana["lift_w"], ctrl, ana["channel"])
    b, se = m1.params.iloc[1], m1.bse.iloc[1]
    uni.append(dict(
        feature=col, label=label, beta=b, se=se, p=m1.pvalues.iloc[1],
        pct=pct(b), pct_lo=pct(b - 1.96 * se), pct_hi=pct(b + 1.96 * se),
        quad=m2.params["z2"], quad_p=m2.pvalues["z2"],
        beta_ctrl=m3.params["z"], p_ctrl=m3.pvalues["z"], pct_ctrl=pct(m3.params["z"]),
        r_raw=float(np.corrcoef(ana[col], ana["lift"])[0, 1]),
    ))
uni = pd.DataFrame(uni)
results["entropy_univariate"] = uni.to_dict(orient="records")

# Controls on their own, for context
ctrl_rows = []
for col, label in CONTROLS.items():
    m = ols_cluster(ana["lift_w"], ana[f"z_{col}"].to_frame(), ana["channel"])
    ctrl_rows.append(dict(feature=col, label=label, beta=m.params.iloc[1], p=m.pvalues.iloc[1],
                          pct=pct(m.params.iloc[1])))
results["controls_univariate"] = ctrl_rows

# Correlations among entropy measures (within channel)
zcols = [f"z_{c}" for c in ENTROPY] + [f"z_{c}" for c in CONTROLS]
corr = ana[zcols].corr()
corr.index = corr.columns = list(ENTROPY) + list(CONTROLS)
results["feature_corr"] = corr.round(3).to_dict()

# PCA of the entropy measures themselves -> which measure dominates the shared "complexity" axis
ent_z = ana[[f"z_{c}" for c in ENTROPY]].to_numpy()
fpca = PCA().fit(ent_z)
fscores = fpca.transform(ent_z)
feat_pca = []
for k in range(len(ENTROPY)):
    m = ols_cluster(ana["lift_w"], pd.Series(fscores[:, k] / fscores[:, k].std(), name="pc").to_frame(), ana["channel"])
    feat_pca.append(dict(
        pc=k + 1, var_ratio=float(fpca.explained_variance_ratio_[k]),
        loadings={c: float(v) for c, v in zip(ENTROPY, fpca.components_[k])},
        beta=float(m.params.iloc[1]), p=float(m.pvalues.iloc[1]), pct=pct(m.params.iloc[1]),
    ))
# orient PC1 so that higher = more complex
if sum(feat_pca[0]["loadings"].values()) < 0:
    feat_pca[0]["loadings"] = {k: -v for k, v in feat_pca[0]["loadings"].items()}
    feat_pca[0]["beta"] *= -1
    feat_pca[0]["pct"] = pct(feat_pca[0]["beta"])
    fscores[:, 0] *= -1
results["entropy_feature_pca"] = feat_pca
ana["complexity_index"] = fscores[:, 0] / fscores[:, 0].std()

# Binned relationship (within-channel deciles) for each entropy measure
binned = {}
for col in list(ENTROPY) + ["complexity_index"]:
    key = col if col == "complexity_index" else f"z_{col}"
    dec = ana.groupby("channel")[key].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    g = ana.groupby(dec)["lift_w"]
    binned[col] = dict(mean=g.mean().tolist(), se=(g.std() / np.sqrt(g.count())).tolist(), n=g.count().tolist())
results["binned"] = binned

# Per-channel slopes for the complexity index
per_ch = []
for ch, g in ana.groupby("channel"):
    if len(g) < 40:
        continue
    x = (g["complexity_index"] - g["complexity_index"].mean()) / g["complexity_index"].std()
    m = sm.OLS(g["lift"], sm.add_constant(x)).fit(cov_type="HC1")
    per_ch.append(dict(channel=ch, n=len(g), beta=m.params.iloc[1], se=m.bse.iloc[1], p=m.pvalues.iloc[1],
                       pct=pct(m.params.iloc[1]), mean_H=float(g["H_local"].mean())))
per_ch = pd.DataFrame(per_ch).sort_values("beta")
results["per_channel"] = per_ch.to_dict(orient="records")

# ============================================================================
# 3. Pixel PCA ("eigen-thumbnails")
# ============================================================================
X = thumbs[ana["row"].to_numpy()].reshape(len(ana), -1).astype(np.float32) / 255.0
pca = PCA(n_components=N_PCS, svd_solver="randomized", random_state=0).fit(X)
S = pca.transform(X)
# orient each PC so that + means brighter on average (stable, interpretable signs)
for k in range(N_PCS):
    if pca.components_[k].sum() < 0:
        pca.components_[k] *= -1
        S[:, k] *= -1
pcs = pd.DataFrame(S, columns=[f"PC{k+1}" for k in range(N_PCS)], index=ana.index)
pcs_w = pcs - pcs.groupby(ana["channel"]).transform("mean")
pcs_w = pcs_w / pcs_w.std()

joint = ols_cluster(ana["lift_w"], pcs_w, ana["channel"])
full_r2 = joint.rsquared
pc_rows = []
for k in range(N_PCS):
    name = f"PC{k+1}"
    mu = ols_cluster(ana["lift_w"], pcs_w[[name]], ana["channel"])
    reduced = sm.OLS(ana["lift_w"], sm.add_constant(pcs_w.drop(columns=name))).fit()
    interp = {c: float(np.corrcoef(S[:, k], ana[c])[0, 1]) for c in list(ENTROPY) + list(CONTROLS)}
    interp["was_4x3"] = float(np.corrcoef(S[:, k], ana["was_4x3"].astype(float))[0, 1])
    pc_rows.append(dict(
        pc=name, k=k + 1, var_ratio=float(pca.explained_variance_ratio_[k]),
        beta_joint=float(joint.params[name]), t_joint=float(joint.tvalues[name]), p_joint=float(joint.pvalues[name]),
        beta_uni=float(mu.params[name]), p_uni=float(mu.pvalues[name]), pct_uni=pct(mu.params[name]),
        pct_joint=pct(joint.params[name]),
        partial_r2=float(full_r2 - reduced.rsquared), interp=interp,
    ))
pc_df = pd.DataFrame(pc_rows)
# Benjamini-Hochberg FDR on joint p-values
p = pc_df["p_joint"].to_numpy()
order = np.argsort(p)
q = np.empty_like(p)
q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
pc_df["q_joint"] = np.minimum(q, 1)
results["pixel_pca"] = dict(
    cum_var_10=float(pca.explained_variance_ratio_[:10].sum()),
    cum_var_50=float(pca.explained_variance_ratio_.sum()),
    joint_r2_within=float(full_r2),
    components=pc_df.to_dict(orient="records"),
)

# ============================================================================
# 4. Out-of-sample check: does any of this predict lift for unseen videos?
# ============================================================================
def cv_r2(Xm, y, groups, n_splits=5):
    preds = np.zeros_like(y)
    for tr, te in KFold(n_splits, shuffle=True, random_state=0).split(Xm):
        mdl = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xm[tr], y[tr])
        preds[te] = mdl.predict(Xm[te])
    return float(1 - ((y - preds) ** 2).sum() / ((y - y.mean()) ** 2).sum())

y = ana["lift_w"].to_numpy()
Xe = ana[[f"z_{c}" for c in ENTROPY]].to_numpy()
Xe2 = np.hstack([Xe, Xe ** 2])
Xc = ana[[f"z_{c}" for c in CONTROLS]].to_numpy()
results["cv_r2"] = dict(
    entropy_linear=cv_r2(Xe, y, ana["channel"]),
    entropy_quadratic=cv_r2(Xe2, y, ana["channel"]),
    entropy_plus_controls=cv_r2(np.hstack([Xe2, Xc]), y, ana["channel"]),
    pixel_pcs_50=cv_r2(pcs_w.to_numpy(), y, ana["channel"]),
    everything=cv_r2(np.hstack([Xe2, Xc, pcs_w.to_numpy()]), y, ana["channel"]),
)

# ============================================================================
# 5. Figures
# ============================================================================
def thumb(ch, vid, size=(192, 108)):
    im = SRC.image(ch, vid)
    w, h = im.size
    th = round(w * 9 / 16)
    if h > th + 2:
        top = (h - th) // 2
        im = im.crop((0, top, w, top + th))
    return np.asarray(im.resize(size, Image.LANCZOS))

SRC = ThumbSource(ZIP_PATH)

# 5a. Distribution of lift
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(ana["lift"].clip(-2, 2), bins=80, color=C["blue"], edgecolor="white", linewidth=0.4)
ax.axvline(0, color=C["ink"], lw=1)
ax.set_xticks([-2, -1, -np.log10(2), 0, np.log10(2), 1, 2])
ax.set_xticklabels(["÷100", "÷10", "÷2", "baseline", "×2", "×10", "×100"])
ax.set_ylabel("Videos")
ax.set_title("Views relative to channel's rolling baseline")
fig.savefig(f"{FIG}/lift_distribution.png"); plt.close(fig)

# 5b. Entropy effects forest plot
u = uni.iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 3.6))
yy = np.arange(len(u))
ax.errorbar(u["pct"], yy, xerr=[u["pct"] - u["pct_lo"], u["pct_hi"] - u["pct"]], fmt="o",
            color=C["blue"], ecolor=C["blue"], elinewidth=2, capsize=0, markersize=7)
ax.axvline(0, color=C["ink2"], lw=1)
ax.set_yticks(yy); ax.set_yticklabels(u["label"]); ax.grid(axis="y", visible=False)
ax.set_xlabel("% change in views per +1 SD (within channel), 95% CI")
ax.set_title("Thumbnail entropy measures vs. views over baseline")
fig.savefig(f"{FIG}/entropy_forest.png"); plt.close(fig)

# 5c. Binned curves for the complexity index and two headline measures
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
for ax, col, title in zip(axes, ["complexity_index", "H_local", "H_color"],
                          ["Complexity index (entropy PC1)", "Local (spatial) entropy", "Joint colour entropy"]):
    b = binned[col]
    xs = np.arange(1, 11)
    m = np.array([pct(v) for v in b["mean"]])
    lo = np.array([pct(v - 1.96 * s) for v, s in zip(b["mean"], b["se"])])
    hi = np.array([pct(v + 1.96 * s) for v, s in zip(b["mean"], b["se"])])
    ax.fill_between(xs, lo, hi, color=C["blue"], alpha=0.15, linewidth=0)
    ax.plot(xs, m, color=C["blue"], lw=2, marker="o", markersize=5)
    ax.axhline(0, color=C["ink2"], lw=1)
    ax.set_xticks([1, 5, 10]); ax.set_xticklabels(["lowest\n10%", "5", "highest\n10%"])
    ax.set_title(title, fontsize=10)
axes[0].set_ylabel("Views vs. channel's own avg (%)")
fig.suptitle("Within-channel entropy decile vs. view lift", x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout()
fig.savefig(f"{FIG}/entropy_deciles.png"); plt.close(fig)

# 5d. Per-channel slopes
pc_ = per_ch
fig, ax = plt.subplots(figsize=(7, max(4, 0.22 * len(pc_))))
yy = np.arange(len(pc_))
sig = pc_["p"] < 0.05
cols = np.where(sig, np.where(pc_["beta"] > 0, C["aqua"], C["red"]), C["neutral"])
ax.errorbar(pc_["pct"], yy, xerr=[pc_["pct"] - pct(pc_["beta"] - 1.96 * pc_["se"]),
            pct(pc_["beta"] + 1.96 * pc_["se"]) - pc_["pct"]], fmt="none", ecolor=C["grid"], elinewidth=2)
ax.scatter(pc_["pct"], yy, c=cols, s=28, zorder=3)
ax.axvline(0, color=C["ink2"], lw=1)
ax.set_yticks(yy); ax.set_yticklabels([f"{c} (n={n})" for c, n in zip(pc_["channel"], pc_["n"])], fontsize=8)
ax.grid(axis="y", visible=False)
ax.set_xlabel("% change in views per +1 SD complexity index, 95% CI")
ax.set_title("Does a busier thumbnail help? It depends on the channel")
fig.savefig(f"{FIG}/per_channel_slopes.png"); plt.close(fig)

# 5e. Entropy-feature PCA loadings
fig, ax = plt.subplots(figsize=(7, 3.2))
L = pd.DataFrame([r["loadings"] for r in feat_pca[:3]], index=["PC1", "PC2", "PC3"]).T
L.index = [ENTROPY[i] for i in L.index]
xx = np.arange(len(L))
for j, (pcn, colr) in enumerate(zip(L.columns, [C["blue"], C["orange"], C["aqua"]])):
    ax.bar(xx + (j - 1) * 0.27, L[pcn], width=0.25, color=colr,
           label=f"{pcn} ({feat_pca[j]['var_ratio']:.0%} of variance)")
ax.axhline(0, color=C["ink2"], lw=1)
ax.set_xticks(xx); ax.set_xticklabels(L.index, rotation=25, ha="right", fontsize=8)
ax.set_ylabel("Loading"); ax.legend(frameon=False, fontsize=8)
ax.set_title("PCA of the entropy measures: what each component is made of")
fig.savefig(f"{FIG}/entropy_feature_pca.png"); plt.close(fig)

# 5f. Pixel PCA scree
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(np.arange(1, N_PCS + 1), pca.explained_variance_ratio_ * 100, color=C["blue"], width=0.8)
ax2_c = np.cumsum(pca.explained_variance_ratio_) * 100
ax.set_xlabel("Principal component"); ax.set_ylabel("% of pixel variance")
ax.set_title(f"Eigen-thumbnail variance (top 10 = {ax2_c[9]:.0f}%, top 50 = {ax2_c[-1]:.0f}%)")
ax.grid(axis="x", visible=False)
fig.savefig(f"{FIG}/pixel_pca_scree.png"); plt.close(fig)

# 5g. Influence of each pixel PC on lift
fig, ax = plt.subplots(figsize=(10, 3.2))
colors = [C["aqua"] if (q_ < 0.05 and b > 0) else C["red"] if (q_ < 0.05 and b < 0) else C["neutral"]
          for q_, b in zip(pc_df["q_joint"], pc_df["beta_joint"])]
ax.bar(pc_df["k"], pc_df["t_joint"], color=colors, width=0.75)
ax.axhline(0, color=C["ink2"], lw=1)
for t in (-1.96, 1.96):
    ax.axhline(t, color=C["axis"], lw=0.8, ls="--")
ax.set_xlabel("Pixel principal component (1 = most variance)")
ax.set_ylabel("t-statistic (joint model)")
ax.set_title("Which eigen-thumbnails predict views over baseline? (colour = FDR q < 0.05)")
ax.grid(axis="x", visible=False)
fig.savefig(f"{FIG}/pixel_pca_influence.png"); plt.close(fig)

# 5h. Visualise PCs: mean -/+ 3 SD along component, plus real extreme examples
mean_img = pca.mean_.reshape(36, 64, 3)
def pc_image(k, s):
    img = mean_img + s * np.sqrt(pca.explained_variance_[k]) * pca.components_[k].reshape(36, 64, 3)
    return np.clip(img, 0, 1)

def draw_pc_panel(ks, fname, title):
    n_ex = 4
    lo0, sp2, hi0 = 4, 4 + n_ex, 5 + n_ex   # column layout: 3 PC images | gap | lowest | gap | highest
    fig, axes = plt.subplots(len(ks), 5 + 2 * n_ex, figsize=(18, 1.25 * len(ks) + 0.6),
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 0.12] + [1] * n_ex + [0.12] + [1] * n_ex))
    axes = np.atleast_2d(axes)
    for r, k in enumerate(ks):
        row = axes[r]
        for c, (s, lab) in enumerate([(-3, "−3 SD"), (0, "mean"), (3, "+3 SD")]):
            row[c].imshow(pc_image(k, s), interpolation="bicubic")
            if r == 0:
                row[c].set_title(lab, fontsize=9, color=C["ink2"], loc="center", fontweight="normal")
        lowest = ana.iloc[np.argsort(S[:, k])[:n_ex]]
        highest = ana.iloc[np.argsort(S[:, k])[::-1][:n_ex]]
        for c, (_, rr) in enumerate(lowest.iterrows()):
            row[lo0 + c].imshow(thumb(rr["channel"], rr["video_id"]))
        for c, (_, rr) in enumerate(highest.iterrows()):
            row[hi0 + c].imshow(thumb(rr["channel"], rr["video_id"]))
        if r == 0:
            row[lo0].set_title("lowest-scoring", fontsize=9, color=C["ink2"], loc="left", fontweight="normal")
            row[hi0].set_title("highest-scoring", fontsize=9, color=C["ink2"], loc="left", fontweight="normal")
        info = pc_df.iloc[k]
        row[0].set_ylabel(f"PC{k+1}\n{info['var_ratio']:.1%} var\n{info['pct_joint']:+.1f}%/SD",
                          rotation=0, ha="right", va="center", fontsize=9, color=C["ink"])
        for a in row:
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for s_ in a.spines.values():
                s_.set_visible(False)
        row[3].axis("off"); row[sp2].axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.savefig(f"{FIG}/{fname}"); plt.close(fig)

draw_pc_panel(list(range(6)), "pixel_pcs_top_variance.png", "The six biggest eigen-thumbnails (directions of most pixel variation)")
top_inf = pc_df.reindex(pc_df["t_joint"].abs().sort_values(ascending=False).index)["k"].head(5).to_numpy() - 1
draw_pc_panel(list(top_inf), "pixel_pcs_most_influential.png", "The five eigen-thumbnails most associated with views over baseline")
results["pixel_pca"]["most_influential"] = [int(k + 1) for k in top_inf]

# 5i. Lowest vs highest entropy examples (complexity index)
fig, axes = plt.subplots(2, 6, figsize=(14, 3.4))
lo_idx = ana["complexity_index"].nsmallest(6).index
hi_idx = ana["complexity_index"].nlargest(6).index
for r, (idxs, lab) in enumerate([(lo_idx, "Lowest complexity"), (hi_idx, "Highest complexity")]):
    for c, i in enumerate(idxs):
        rr = ana.loc[i]
        axes[r, c].imshow(thumb(rr["channel"], rr["video_id"]))
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([]); axes[r, c].grid(False)
        for s_ in axes[r, c].spines.values():
            s_.set_visible(False)
    axes[r, 0].set_ylabel(lab, fontsize=9, color=C["ink"])
fig.suptitle("What the complexity index measures", x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.savefig(f"{FIG}/complexity_examples.png"); plt.close(fig)

with open(f"{DATA}/results.json", "w") as fh:
    json.dump(results, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: results[k] for k in ["coverage", "lift_summary", "cv_r2"]}, indent=1, default=str))
print(uni[["label", "pct", "pct_lo", "pct_hi", "p", "quad", "quad_p", "pct_ctrl", "p_ctrl"]].round(4).to_string())
print(pd.DataFrame(feat_pca)[["pc", "var_ratio", "pct", "p"]].round(4).to_string())
print(pc_df.sort_values("p_joint")[["pc", "var_ratio", "pct_joint", "t_joint", "p_joint", "q_joint", "partial_r2"]].head(10).round(4).to_string())
print("per-channel:", (per_ch["p"] < 0.05).groupby(np.sign(per_ch["beta"])).sum().to_dict(), "of", len(per_ch))
