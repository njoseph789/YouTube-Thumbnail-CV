"""Markdown edition of the report: markdown/thumbnail_entropy_report.md + markdown/figures/*.png

Every chart from the web report is redrawn as a static PNG; every number is read from
data/results.json and data/extras.json (run analyze.py, robustness.py and extras.py first).

Usage: python3 -I src/build_markdown.py <project_dir>
"""
import json
import os
import re
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

PROJ = sys.argv[1]
R = json.load(open(f"{PROJ}/data/results.json"))
X = json.load(open(f"{PROJ}/data/extras.json"))
OUT, IMG = f"{PROJ}/markdown", f"{PROJ}/report/img"
FIG = f"{OUT}/figures"
os.makedirs(FIG, exist_ok=True)

C = dict(slate="#2e6f8e", red="#e3120b", neutral="#a3acb2", ink="#121212", ink2="#56616a",
         rule="#d6dce0", grid="#e7e7e7", panel="#e3ecf0")
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"], "font.size": 10,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": C["ink2"], "axes.titlecolor": C["ink"],
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": C["ink2"], "ytick.color": C["ink2"], "axes.grid": True, "grid.color": C["grid"],
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
})

LABELS = {"H_gray": "Grayscale entropy", "H_channels": "Per-channel RGB entropy", "H_color": "Joint colour entropy",
          "H_hue": "Hue entropy", "H_local": "Local (spatial) entropy", "png_bpp": "Compression complexity",
          "edge_density": "Edge density"}
UNIT = {"cx_abs": lambda v: f"{'+' if v > 0 else '−'}{abs(v):.1f} SD", "cx_w": lambda v: f"{'+' if v > 0 else '−'}{abs(v):.1f} SD",
        "H_gray": lambda v: f"{v:.2f} bits", "H_channels": lambda v: f"{v:.2f} bits", "H_color": lambda v: f"{v:.2f} bits",
        "H_hue": lambda v: f"{v:.2f} bits", "H_local": lambda v: f"{v:.2f} bits",
        "edge_density": lambda v: f"{v * 100:.1f}% edges", "png_bpp": lambda v: f"{v:.1f} bits/px"}
DESC = {"cx_abs": "All seven measures combined, on the whole-dataset scale.",
        "H_gray": "How spread out the tones are, from 0 to 8 bits. Low: a few flat shades.",
        "H_color": "How many distinct colours appear, from 0 to 9 bits.",
        "H_local": "How busy small patches are: texture, detail and text.",
        "edge_density": "Share of pixels that sit on an outline.",
        "H_hue": "Variety of hues among coloured pixels. Low: one dominant hue or nearly grayscale.",
        "png_bpp": "How hard the image is to compress losslessly."}

pct = lambda l: (10 ** l - 1) * 100
f1 = lambda v: ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.1f}%"
fp = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"


def fx10(l):
    x = 10 ** l
    return f"×{x:.1f}" if 1 <= x < 10 else f"×{x:.0f}" if x >= 10 else (f"÷{1 / x:.1f}" if 1 / x < 10 else f"÷{1 / x:.0f}")


def save(fig, name):
    extra = dict(pil_kwargs={"quality": 86, "optimize": True, "progressive": True}) if name.endswith(".jpg") else {}
    fig.savefig(f"{FIG}/{name}", dpi=150, bbox_inches="tight", facecolor="white", **extra)
    plt.close(fig)
    return f"figures/{name}"


def strip_tiles(rel):
    a = np.asarray(Image.open(f"{PROJ}/report/{rel}").convert("RGB"))
    return [a[:, 256 * i:256 * (i + 1)] for i in range(a.shape[1] // 256)]


def tile(ax, img, it, fmt):
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_edgecolor(C["rule"])
    ax.text(0, -0.05, fmt(it["v"]), transform=ax.transAxes, va="top", fontsize=8.5, color=C["ink"])
    ax.text(1, -0.05, fx10(it["lift"]), transform=ax.transAxes, va="top", ha="right", fontsize=8.5,
            color=C["slate"] if it["lift"] >= 0 else C["red"], fontweight="bold")
    ax.text(0, -0.23, it["ch"][:28], transform=ax.transAxes, va="top", fontsize=7.5, color=C["ink2"])


F = {}  # figure paths

# ---- 1. complexity bands (headline) -------------------------------------------------
bands = R["complexity_bands"]
names = ["Plainest 2%", "2–5%", "5–10%", "10–50%", "50–90%", "Busiest 10%"]
fig, ax = plt.subplots(figsize=(8, 4))
for i, b in enumerate(bands):
    c = C["red"] if b["hi"] < 0 else C["slate"] if b["lo"] > 0 else C["neutral"]
    ax.bar(i, b["pct"], width=0.6, color=c, zorder=2)
    ax.plot([i, i], [b["lo"], b["hi"]], color=C["ink"], lw=1.4, zorder=3)
    ax.text(i, b["lo"] - 1.2 if b["pct"] < 0 else b["hi"] + 0.8, f1(b["pct"]), ha="center",
            va="top" if b["pct"] < 0 else "bottom", fontsize=10, fontweight="bold", color=C["ink"])
ax.axhline(0, color=C["ink2"], lw=1)
ax.set_xticks(range(6)); ax.set_xticklabels(names); ax.grid(axis="x", visible=False)
ax.set_ylim(-34, 9); ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
ax.set_ylabel("Views vs. channel baseline")
ax.set_title("Views vs. channel baseline, by how plain the thumbnail is within its channel")
ax.text(0, -0.16, "← plainer", transform=ax.transAxes, color=C["ink2"], fontsize=9)
ax.text(1, -0.16, "busier →", transform=ax.transAxes, color=C["ink2"], fontsize=9, ha="right")
F["bands"] = save(fig, "fig01_complexity_bands.png")

# ---- 2. lift distribution -------------------------------------------------------------
h = X["lift_hist"]
n = len(h["counts"]); edges = np.linspace(h["lo"], h["hi"], n + 1)
fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(edges[:-1], h["counts"], width=np.diff(edges) * 0.92, align="edge", color=C["slate"], zorder=2)
ax.axvline(0, color=C["ink"], lw=1)
ax.set_xticks([-1, -np.log10(3), 0, np.log10(3), 1]); ax.set_xticklabels(["÷10", "÷3", "baseline", "×3", "×10"])
ax.set_yticks([]); ax.grid(False); ax.spines["left"].set_visible(False)
ax.set_title("Distribution of views vs. channel baseline (log scale)")
F["lift"] = save(fig, "fig02_lift_distribution.png")

# ---- 3. galleries ---------------------------------------------------------------------
F["gallery"] = {}
for g in X["gallery"]:
    fmt = UNIT[g["key"]]
    rows = [("Lowest 1%", "least entropy", g["low"]), ("Middle", "around median", g["mid"]), ("Highest 1%", "most entropy", g["high"])]
    fig, axes = plt.subplots(3, 8, figsize=(17, 6.4))
    for r, (lab, sub, grp) in enumerate(rows):
        tiles = strip_tiles(grp["strip"])
        for c in range(8):
            tile(axes[r, c], tiles[c], grp["items"][c], fmt)
        axes[r, 0].text(-0.1, 0.5, f"{lab}\n{sub}", transform=axes[r, 0].transAxes, ha="right", va="center",
                        fontsize=10, color=C["ink"], linespacing=1.5)
    fig.suptitle(f"{g['label']}: random thumbnails from the bottom 1%, middle and top 1%", x=0.08, ha="left",
                 fontweight="bold", fontsize=12)
    fig.subplots_adjust(hspace=0.55, wspace=0.06)
    F["gallery"][g["key"]] = save(fig, f"fig03_gallery_{g['key']}.jpg")

# ---- 4. explainer, mean thumbnails ------------------------------------------------------
shutil.copy(f"{IMG}/how_entropy.png", f"{FIG}/fig04_how_entropy.png")
F["how"] = "figures/fig04_how_entropy.png"
fig, axes = plt.subplots(1, 10, figsize=(16, 1.9))
for k, ax in enumerate(axes):
    ax.imshow(Image.open(f"{IMG}/mean_d{k}.png"))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("D1 plainest" if k == 0 else "D10 busiest" if k == 9 else f"D{k + 1}", fontsize=9)
fig.suptitle("The average thumbnail in each within-channel complexity decile", x=0.12, ha="left", fontweight="bold", fontsize=11)
F["means"] = save(fig, "fig05_mean_thumbnail_by_decile.png")

# ---- 5. loadings, distributions, correlations, effects ---------------------------------
fp1 = R["entropy_feature_pca"][0]
ld = sorted(fp1["loadings"].items(), key=lambda kv: kv[1])
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh([LABELS[k] for k, _ in ld], [v for _, v in ld], color=C["slate"], height=0.6, zorder=2)
for i, (_, v) in enumerate(ld):
    ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=9, color=C["ink"])
ax.set_xlim(0, 0.5); ax.grid(axis="y", visible=False); ax.set_xlabel("Loading")
ax.set_title(f"Loadings on the complexity index (entropy PC1, {fp1['var_ratio']:.0%} of variance)")
F["load"] = save(fig, "fig06_complexity_index_loadings.png")

fig, axes = plt.subplots(2, 4, figsize=(15, 5.4))
for ax, d in zip(axes.flat, X["dists"]):
    nb = len(d["counts"]); e = np.linspace(d["lo"], d["hi"], nb + 1)
    ax.bar(e[:-1], d["counts"], width=np.diff(e) * 0.9, align="edge", color=C["slate"], zorder=2)
    ax.axvline(d["median"], color=C["ink"], ls="--", lw=1)
    ax.set_title(LABELS[d["key"]], fontsize=10); ax.set_yticks([]); ax.grid(False); ax.spines["left"].set_visible(False)
    f = UNIT[d["key"]]
    ax.set_xticks([d["lo"], d["hi"]]); ax.set_xticklabels([f(d["lo"]), f(d["hi"])], fontsize=8.5)
    ax.text(d["median"], ax.get_ylim()[1], f" median {f(d['median'])}", fontsize=8, color=C["ink2"], va="top")
axes.flat[-1].axis("off")
fig.suptitle("How each entropy measure is distributed (all 15,729 thumbnails)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
F["dists"] = save(fig, "fig07_measure_distributions.png")

CK = list(LABELS) + ["brightness", "contrast", "saturation", "colorfulness"]
CS = ["Grayscale H", "RGB H", "Colour H", "Hue H", "Local H", "Compression", "Edges", "Brightness", "Contrast", "Saturation", "Colourfulness"]
M = np.array([[R["feature_corr"][c][r] for c in CK] for r in CK])
cmap = LinearSegmentedColormap.from_list("div", [C["red"], "#ffffff", C["slate"]])
fig, ax = plt.subplots(figsize=(8.6, 7.4))
ax.imshow(np.where(np.eye(len(CK)) == 1, np.nan, M), cmap=cmap, vmin=-1, vmax=1)
for i in range(len(CK)):
    for j in range(len(CK)):
        if i != j:
            ax.text(j, i, f"{M[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=8,
                    color="white" if abs(M[i, j]) > 0.55 else C["ink"])
ax.set_xticks(range(len(CK))); ax.set_xticklabels(CS, rotation=45, ha="right")
ax.set_yticks(range(len(CK))); ax.set_yticklabels(CS); ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("How the measures correlate within channel (Pearson r)")
F["corr"] = save(fig, "fig08_correlation_heatmap.png")

U = R["entropy_univariate"]
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, u in enumerate(U[::-1]):
    c = C["slate"] if u["pct_lo"] > 0 else C["neutral"]
    ax.plot([u["pct_lo"], u["pct_hi"]], [i, i], color=c, lw=3, solid_capstyle="round", zorder=2)
    ax.scatter(u["pct"], i, s=60, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(7.6, i, f"{f1(u['pct'])}   (adj. {f1(u['pct_ctrl'])})", va="center", fontsize=9, color=C["ink"])
ax.axvline(0, color=C["ink2"], lw=1)
ax.set_yticks(range(len(U))); ax.set_yticklabels([LABELS[u["feature"]] for u in U[::-1]]); ax.grid(axis="y", visible=False)
ax.set_xlim(-5, 7); ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
ax.set_xlabel("% change in views per +1 SD within channel, 95% CI")
ax.set_title("Effect of each measure on views")
F["forest"] = save(fig, "fig09_measure_effects.png")

# ---- 6. deciles, all measures ---------------------------------------------------------
dec_keys = ["complexity_index"] + list(LABELS)
fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharey=True)
for ax, k in zip(axes.flat, dec_keys):
    b = R["binned"][k]
    m = np.array([pct(v) for v in b["mean"]])
    lo = np.array([pct(v - 1.96 * s) for v, s in zip(b["mean"], b["se"])])
    hi = np.array([pct(v + 1.96 * s) for v, s in zip(b["mean"], b["se"])])
    c = C["neutral"] if k == "H_hue" else C["slate"]
    xs = np.arange(1, 11)
    ax.fill_between(xs, lo, hi, color=c, alpha=0.16, lw=0)
    ax.plot(xs, m, color=c, lw=2, marker="o", ms=4)
    if hi[0] < 0:
        ax.scatter([1], [m[0]], color=C["red"], s=40, zorder=4)
    ax.axhline(0, color=C["ink2"], lw=1)
    ax.set_title("Complexity index" if k == "complexity_index" else LABELS[k], fontsize=10)
    ax.set_xticks([1, 10]); ax.set_xticklabels(["D1\nplainest", "D10\nbusiest"], fontsize=8.5)
    ax.set_ylim(-17, 13)
for ax in axes[:, 0]:
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
fig.suptitle("Views vs. baseline in each within-channel decile of each measure (95% CI)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
F["deciles"] = save(fig, "fig10_deciles_all_measures.png")

# ---- 7. channel examples and profiles --------------------------------------------------
CE = X["channels_ex"]
fig, axes = plt.subplots(len(CE), 9, figsize=(17, 1.95 * len(CE)), gridspec_kw=dict(width_ratios=[1] * 4 + [0.15] + [1] * 4))
for r, ce in enumerate(CE):
    lt, ht = strip_tiles(ce["low"]["strip"]), strip_tiles(ce["high"]["strip"])
    for c in range(4):
        tile(axes[r, c], lt[c], ce["low"]["items"][c], UNIT["cx_w"])
        tile(axes[r, 5 + c], ht[c], ce["high"]["items"][c], UNIT["cx_w"])
    axes[r, 4].axis("off")
    axes[r, 0].text(-0.1, 0.5, f"{ce['ch']}\n{ce['n']:,} videos\nplainest tenth {f1(ce['gap'])}", transform=axes[r, 0].transAxes,
                    ha="right", va="center", fontsize=9.5, color=C["ink"], linespacing=1.5)
axes[0, 0].set_title("Plainest 4 (within channel)", fontsize=10, color=C["ink2"], fontweight="normal")
axes[0, 5].set_title("Busiest 4 (within channel)", fontsize=10, color=C["ink2"], fontweight="normal")
fig.subplots_adjust(hspace=0.6, wspace=0.06)
F["chex"] = save(fig, "fig11_channel_examples.jpg")

P = X["profiles"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.28 * len(P) + 1.2), sharey=True, gridspec_kw=dict(wspace=0.08))
ys = np.arange(len(P))[::-1]
for y, p in zip(ys, P):
    a1.plot([p["q25"], p["q75"]], [y, y], color=C["neutral"], lw=6, solid_capstyle="round")
    a1.scatter(p["med"], y, color=C["ink"], s=22, zorder=3)
    if p["pct"] is not None:
        c = C["slate"] if p["lo"] > 0 else C["red"] if p["hi"] < 0 else C["neutral"]
        a2.plot([p["lo"], p["hi"]], [y, y], color=c, lw=2.5, solid_capstyle="round")
        a2.scatter(p["pct"], y, color=c, s=26, zorder=3, edgecolor="white", linewidth=1)
a1.set_yticks(ys); a1.set_yticklabels([f"{p['ch']} ({p['n']:,})" for p in P], fontsize=8.5)
a1.axvline(0, color=C["ink2"], lw=0.8, alpha=0.5); a2.axvline(0, color=C["ink2"], lw=1)
a1.set_title("Typical complexity (median, middle half)", fontsize=10); a1.set_xlabel("← plainer    complexity index (SD)    busier →")
a2.set_title("Effect of +1 SD complexity on views", fontsize=10); a2.set_xlabel("% change in views, 95% CI")
a2.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
for a in (a1, a2):
    a.grid(axis="y", visible=False); a.set_ylim(-0.8, len(P) - 0.2)
F["prof"] = save(fig, "fig12_channel_profiles.png")

# ---- 8. trend --------------------------------------------------------------------------
t = X["trend"]
yr = np.array([d["year"] for d in t]); raw = np.array([d["raw"] for d in t]); se = np.array([d["raw_se"] for d in t])
rel = np.array([d["rel"] for d in t])
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.fill_between(yr, raw - 1.96 * se, raw + 1.96 * se, color=C["slate"], alpha=0.15, lw=0)
ax.plot(yr, raw, color=C["slate"], lw=2, marker="o", ms=4, label="All thumbnails that year")
ax.plot(yr, rel, color=C["ink2"], lw=2, ls="--", label="Relative to the channel's own average")
ax.axhline(0, color=C["ink2"], lw=1)
ax.set_ylim(-0.5, 0.5); ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.1f} SD" if v else "0")
ax.set_xticks(yr[::2]); ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Mean thumbnail complexity by (approximate) upload year")
F["trend"] = save(fig, "fig13_complexity_by_year.png")

# ---- 9. pixel PCA ----------------------------------------------------------------------
pcs = R["pixel_pca"]["components"]
k = np.array([c["k"] for c in pcs]); var = np.array([c["var_ratio"] for c in pcs]) * 100
tt = np.array([c["t_joint"] for c in pcs]); pp = np.array([c["p_joint"] for c in pcs])
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.4], hspace=0.35))
a1.bar(k, var, color=C["slate"], width=0.75, zorder=2); a1.set_ylabel("% of pixel variance")
a1.set_title("Share of pixel variance by component"); a1.grid(axis="x", visible=False)
a1.text(1, var[0] + 0.5, "PC1", ha="center", fontsize=9, fontweight="bold")
a2.bar(k, tt, color=[C["ink2"] if p < 0.05 else C["neutral"] for p in pp], width=0.75, zorder=2)
for v in (-1.96, 1.96):
    a2.axhline(v, color=C["ink2"], ls="--", lw=0.8)
a2.axhline(0, color=C["ink2"], lw=1)
for kk in (24, 25, 45):
    a2.text(kk, tt[kk - 1] + (0.15 if tt[kk - 1] > 0 else -0.15), f"PC{kk}", ha="center",
            va="bottom" if tt[kk - 1] > 0 else "top", fontsize=9, fontweight="bold")
a2.set_ylabel("t-statistic"); a2.set_xlabel("Pixel principal component (1 = most variance)")
a2.set_title("Association with views over baseline (joint model; none significant after FDR correction)")
a2.set_ylim(-3.4, 3.6); a2.grid(axis="x", visible=False)
F["pca"] = save(fig, "fig14_pixel_pca.png")
shutil.copy(f"{IMG}/pixel_pcs_top_variance.jpg", f"{FIG}/fig15_eigenthumbnails_top_variance.jpg")
shutil.copy(f"{IMG}/pixel_pcs_most_influential.jpg", f"{FIG}/fig16_eigenthumbnails_most_influential.jpg")

# =========================================================================================
# Markdown text
# =========================================================================================
cov, ls_, rob, cv = R["coverage"], R["lift_summary"], R["robustness"], R["cv_r2"]
gap = rob["only top 9 deciles vs. bottom decile gap"]
neg_ch, n_ch = R["bottom_decile_channels_negative"]
pc_ = R["per_channel"]
n_pos = sum(p["beta"] > 0 for p in pc_); n_sig_pos = sum(p["p"] < 0.05 and p["beta"] > 0 for p in pc_)
n_sig_neg = sum(p["p"] < 0.05 and p["beta"] < 0 for p in pc_)
pix = R["pixel_pca"]; pcd = {c["k"]: c for c in pix["components"]}
best_q = min(c["q_joint"] for c in pix["components"])
fp2 = R["entropy_feature_pca"][1]

# guard the prose against the data
assert cov["analysis_n"] == 15729 and cov["analysis_channels"] == 47
assert round(bands[0]["pct"]) == -21 and round(gap["pct"]) == -12
assert (neg_ch, n_ch) == (33, 47) and (n_pos, n_sig_pos, n_sig_neg) == (34, 10, 1)
assert round(fp1["var_ratio"], 2) == 0.70 and best_q > 0.05
assert all(abs(d["rel"]) < 0.2 for d in X["trend"])


def slug(s):
    return re.sub(r"[^\w\- ]", "", s.lower()).strip().replace(" ", "-")


SECTIONS = ["1. Outcome: views over baseline", "2. What low and high entropy look like", "3. The seven entropy measures",
            "4. Measure by measure, decile by decile", "5. Robustness", "6. Channel by channel", "7. Over time",
            "8. Pixel PCA (eigen-thumbnails)", "9. Predictive power", "10. Caveats and next steps",
            "11. Methods and files", "Appendix: every channel"]
md = []
w = md.append

w("# Plain thumbnails cost views. Busier ones don’t earn more.\n")
w(f"*A computer-vision study of thumbnail entropy and YouTube views: {cov['analysis_n']:,} videos from {cov['analysis_channels']} channels.*\n")
w(f"Across {cov['analysis_n']:,} videos, thumbnails in the plainest tenth of their own channel drew about "
  f"{abs(gap['pct']):.0f}% fewer views than that channel’s norm. Above that floor, extra entropy made no measurable "
  "difference, and PCA of the pixels found no layout pattern that reliably predicts performance.\n")
w("**Outcome measure:** views relative to the median of the 10 uploads before and the 10 after on the same channel. "
  "View counts were read from YouTube’s public channel listings on 3 December 2026.\n")
w("## Key figures\n")
w("| | |\n|---|---|")
w(f"| **{f1(bands[0]['pct'])}** | views for each channel’s plainest 2% of thumbnails (95% CI {f1(bands[0]['lo'])} to {f1(bands[0]['hi'])}) |")
w(f"| **{f1(gap['pct'])}** | plainest 10% vs. the rest of the channel (95% CI {f1(gap['lo'])} to {f1(gap['hi'])}) |")
w(f"| **{neg_ch} of {n_ch}** | channels where the plainest tenth underperforms |")
w(f"| **{cv['entropy_quadratic'] * 100:.1f}%** | of video-to-video variation predicted by entropy (out-of-sample R²) |\n")
w(f"![Views vs. channel baseline by complexity band]({F['bands']})\n")
w("*Bars: mean views relative to baseline; whiskers: 95% CI. Bands are percentiles of a complexity index (the first "
  "principal component of seven entropy measures), ranked within each channel. Red: CI entirely below zero; blue: entirely above.*\n")
w("## Contents\n")
w("\n".join(f"- [{s}](#{slug(s)})" for s in SECTIONS) + "\n")

# 1
w(f"## {SECTIONS[0]}\n")
w("Each video is compared with its neighbours in upload order on the same channel (median of the 10 uploads before "
  "and the 10 after), on a log scale. This handles channel size, growth over time and video age together: a video "
  "uploaded three years ago is judged against other videos uploaded around then.\n")
w(f"The median video sits right at its baseline. The middle 80% runs from **{fx10(ls_['p10'])}** to **{fx10(ls_['p90'])}**; "
  f"{ls_['share_2x_over']:.0%} of videos doubled their baseline and {ls_['share_half_under']:.0%} fell below half of it. "
  "Any thumbnail effect has to show up against that much noise.\n")
w(f"![Distribution of views vs. baseline]({F['lift']})\n")
w("*Values beyond ×32 or ÷32 are piled into the end bars.*\n")
w("| What went in | Count |\n|---|---:|")
w(f"| Thumbnails in the Drive zip | {cov['thumbnails']:,} |")
w(f"| Matched to a public YouTube video | {cov['matched_to_youtube']:,} |")
w(f"| With a usable baseline (analysis set) | {cov['analysis_n']:,} |")
w(f"| Channels | {cov['analysis_channels']} |")
w(f"| Shorts among them | {cov['shorts_matched']} |\n")
w(f"The {cov['thumbnails'] - cov['matched_to_youtube']} unmatched videos are private, deleted, or show no public count. "
  f"{cov['matched_to_youtube'] - cov['analysis_n']} more lacked enough eligible neighbours for a baseline.\n")

# 2
w(f"## {SECTIONS[1]}\n")
w("For each measure below: eight randomly drawn thumbnails from its lowest 1%, from around its median, and from its "
  "highest 1% across the whole dataset. Under each thumbnail: the measure’s value, how the video did against its "
  "channel’s baseline (**×** above, **÷** below; blue = above, red = below), and the channel.\n")
for g in X["gallery"]:
    f = UNIT[g["key"]]
    w(f"### {g['label']}\n")
    w(f"{DESC[g['key']]} 1st percentile {f(g['p1'])}, median {f(g['p50'])}, 99th percentile {f(g['p99'])}.\n")
    w(f"![{g['label']}: lowest, middle and highest examples]({F['gallery'][g['key']]})\n")
w("Across the whole dataset, the busiest thumbnails come mostly from gaming channels (card-game and anime collages) and "
  "the plainest from a few minimalist channels. Comparing across channels would mostly compare channels, which is why "
  "every model here ranks thumbnails **within** their own channel.\n")
w("### How each measure sees an image\n")
w(f"![A plain and a busy thumbnail with tone histogram, local entropy map and edge map]({F['how']})\n")
w("*Left to right: the thumbnail; its tone histogram (grayscale entropy is high when tones spread across the whole "
  "range); local entropy, where darker blue marks busier 9-pixel neighbourhoods; and the Canny edge map behind edge density.*\n")
w("### The average thumbnail, plainest to busiest\n")
w(f"![Average thumbnail per complexity decile]({F['means']})\n")
w("*Pixel-wise average of every thumbnail in each within-channel complexity decile (about 1,570 each). The plainest "
  "decile averages darker and keeps more large-scale structure, because big flat blocks survive averaging; busier "
  "deciles blur to an even mid-tone.*\n")

# 3
w(f"## {SECTIONS[2]}\n")
w("Each thumbnail was cropped to 16:9, resized to 320×180, and scored seven ways (definitions in "
  f"[Methods](#{slug(SECTIONS[10])})). Within a channel these measures rise and fall together: a PCA of the seven gives "
  f"a first component that explains **{fp1['var_ratio']:.0%}** of their variance, loading almost equally on every measure "
  "except hue. That first component is the **complexity index** used throughout.\n")
w("So “which entropy?” barely matters. Local (spatial) entropy and PNG compression complexity load highest and give the "
  "sharpest estimates, but they are near-interchangeable with grayscale and colour entropy. Hue entropy, which counts "
  "how many distinct hues appear, is the odd one out and has no link to views.\n")
w(f"![Loadings on the complexity index]({F['load']})\n")
w(f"*PC2 ({fp2['var_ratio']:.0%} of variance) contrasts hue variety and edges against tonal range; it is not related to views (p = {fp2['p']:.2f}).*\n")
w("### How each measure is distributed\n")
w(f"![Distributions of the entropy measures]({F['dists']})\n")
w("*0.5th to 99.5th percentile; dashed line: median. Grayscale entropy piles up near its 8-bit maximum: most thumbnails use nearly every tone.*\n")
w("### How the measures correlate\n")
w(f"![Correlation heatmap]({F['corr']})\n")
w("*Pearson r after removing each channel’s average. Grayscale, RGB, colour and local entropy and compression correlate "
  "at r = 0.67–0.98; edge density at 0.45–0.79; hue entropy at only 0.33–0.52. Entropy is nearly independent of "
  "brightness and contrast (|r| ≤ 0.16).*\n")
w("### Effect of each measure on views\n")
w(f"![Effect of each measure on views]({F['forest']})\n")
w("| Measure | Effect per +1 SD | 95% CI | p | Adjusted* | Adjusted p |\n|---|---:|---:|---:|---:|---:|")
for u in U:
    w(f"| {LABELS[u['feature']]} | {f1(u['pct'])} | {f1(u['pct_lo'])} to {f1(u['pct_hi'])} | {fp(u['p'])} | {f1(u['pct_ctrl'])} | {fp(u['p_ctrl'])} |")
w("\n*\\*Adjusted: brightness, contrast, saturation and colourfulness held fixed. Standard errors clustered by channel. "
  "Every measure except hue keeps its effect after adjustment. All seven have a negative squared term: the curve "
  "flattens, then dips for the busiest thumbnails.*\n")

# 4
w(f"## {SECTIONS[3]}\n")
w("The straight-line slopes above hide the shape. Split each channel’s thumbnails into tenths on a measure, and for "
  "every measure except hue the bottom tenth is the low point, 8–11% below the channel’s norm. The middle is flat to "
  "slightly positive and the top tenth slips back.\n")
w(f"![Decile curves for every measure]({F['deciles']})\n")
w("| Measure | " + " | ".join(f"D{i}" for i in range(1, 11)) + " |\n|---|" + "---:|" * 10)
for kk in dec_keys:
    b = R["binned"][kk]
    w(f"| {'Complexity index' if kk == 'complexity_index' else LABELS[kk]} | " + " | ".join(f1(pct(v)) for v in b["mean"]) + " |")
w("\n*Mean views vs. baseline in each within-channel decile (D1 = plainest).*\n")

# 5
w(f"## {SECTIONS[4]}\n")
w(f"The overall slope (+{rob['main (±10 videos)']['pct']:.0f}% views per SD of complexity) holds whether the baseline uses "
  "5, 10 or 20 neighbouring uploads. But it is not a steady climb. Drop each channel’s plainest 10% and the slope is "
  f"zero ({f1(rob['drop bottom decile entirely']['pct'])}, p = {rob['drop bottom decile entirely']['p']:.2f}). "
  "Drop only the plainest 2% and it halves and loses significance.\n")
w("**The practical reading is a floor, not a dial.** Avoid thumbnails that are much sparser than your channel usually "
  "makes. Past that floor, making a thumbnail busier does not buy views; the busiest tenth comes out slightly below average.\n")
RL = {"main (±10 videos)": "Main model (baseline ±10 uploads)", "window ±5": "Baseline ±5 uploads", "window ±20": "Baseline ±20 uploads",
      "drop lift outliers (|lift| > 1, i.e. beyond ×10/÷10)": "Drop videos beyond ×10 or ÷10",
      "drop each channel's 2% plainest thumbnails": "Drop each channel’s plainest 2%",
      "drop bottom decile entirely": "Drop each channel’s plainest 10%",
      "channels with ≥ median #videos": "Larger channels only", "channels with < median #videos": "Smaller channels only"}
w("| Specification | Videos | Effect per SD of complexity | 95% CI | p |\n|---|---:|---:|---:|---:|")
for key, lab in RL.items():
    r = rob[key]
    w(f"| {lab} | {r['n']:,} | {f1(r['pct'])} | {f1(r['lo'])} to {f1(r['hi'])} | {fp(r['p'])} |")
w("")

# 6
w(f"## {SECTIONS[5]}\n")
w("The ten largest channels, each with its four plainest and four busiest thumbnails (ranked within that channel) and "
  "how each video did. The penalty is steep on some channels and reversed on others: the pooled result is an average "
  "over real differences in style and audience.\n")
w(f"![Plainest and busiest thumbnails for the ten largest channels]({F['chex']})\n")
w("| Channel | Videos | Plainest tenth vs. rest of channel |\n|---|---:|---:|")
for ce in CE:
    w(f"| {ce['ch']} | {ce['n']:,} | {f1(ce['gap'])} |")
w("")
w("### Every channel: how busy its thumbnails are, and whether busier helped\n")
w(f"![Channel profiles]({F['prof']})\n")
w(f"*Left: median and middle half of the complexity index (whole-dataset scale); channels sorted busiest first. Right: "
  f"% change in views per +1 SD of within-channel complexity, 95% CI; blue/red where the interval excludes zero. "
  f"{n_pos} of {len(pc_)} estimates are positive, {n_sig_pos} significantly so and {n_sig_neg} significantly negative. "
  f"Full numbers in the [appendix](#{slug(SECTIONS[11])}).*\n")

# 7
w(f"## {SECTIONS[6]}\n")
w("Thumbnail complexity by upload year moves around but has no clear trend from 2011 to 2026. Year-to-year swings in "
  "the raw average mostly reflect which channels were uploading most that year. Measured against each channel’s own "
  "average (dashed), complexity stays within about ±0.2 SD every year.\n")
w(f"![Complexity by upload year]({F['trend']})\n")
w("*Upload years are approximate: YouTube’s listing gives dates as “3 years ago”, so a video can land a year off. Years "
  "with fewer than 100 videos are left out.*\n")

# 8
w(f"## {SECTIONS[7]}\n")
w(f"Every thumbnail was shrunk to 64×36 pixels (6,912 colour values) and run through PCA to get “eigen-thumbnails”. "
  f"The top 10 components capture {pix['cum_var_10']:.0%} of pixel variance and the top 50 capture {pix['cum_var_50']:.0%}.\n")
w(f"**Most influential by variance:** PC1, {pcd[1]['var_ratio']:.0%} of all pixel variance on its own. It is overall "
  f"brightness (r = {pcd[1]['interp']['brightness']:.2f} with mean luminance): dark backgrounds at one end, white ones at the other.\n")
w(f"**Most influential for views:** nothing survives correction for testing 50 components (best FDR q = {best_q:.2f}). "
  f"The nominal leader, PC45 ({f1(pcd[45]['pct_joint'])} per SD, p = {pcd[45]['p_joint']:.3f}), carries "
  f"{pcd[45]['var_ratio']:.1%} of pixel variance and looks like fine texture noise. PC1 brightness comes closest among the "
  f"large components: brighter thumbnails do about {pcd[1]['pct_joint']:.0f}% better per SD (p = {pcd[1]['p_joint']:.2f}).\n")
PCDESC = {1: "Overall brightness: dark vs. light background", 2: "Top vs. bottom weight (e.g. screenshots with a dark lower band)",
          3: "Subject on the left vs. right", 4: "Warm orange vs. cool blue cast", 5: "Cool blue vs. warm orange cast (second colour axis)",
          6: "Centre vs. corners", 24: "Fine-grained pattern", 25: "Fine-grained pattern", 45: "Fine-grained texture", 46: "Fine-grained texture"}
w("| Component | % of pixel variance | What it looks like | Views per +1 SD | p | FDR q |\n|---|---:|---|---:|---:|---:|")
for kk in (1, 2, 3, 4, 5, 6, 24, 25, 45, 46):
    c = pcd[kk]
    w(f"| PC{kk} | {c['var_ratio'] * 100:.1f}% | {PCDESC[kk]} | {f1(c['pct_joint'])} | {fp(c['p_joint'])} | {c['q_joint']:.2f} |")
w("")
w(f"![Pixel PCA variance and association with views]({F['pca']})\n")
w("![The six largest eigen-thumbnails](figures/fig15_eigenthumbnails_top_variance.jpg)\n")
w("*The six largest eigen-thumbnails. Left: the average thumbnail pushed 3 SD each way along the component. Right: real "
  "thumbnails with the lowest and highest scores. The faint wordmark in some panels is one channel’s recurring logo.*\n")
w("![The five components most associated with views](figures/fig16_eigenthumbnails_most_influential.jpg)\n")
w("*The five components most associated with views; none is significant after correction.*\n")

# 9
w(f"## {SECTIONS[8]}\n")
w("Statistically, the plain-thumbnail penalty is solid. As a predictor it is weak. Using ridge regression with 5-fold "
  "cross-validation to forecast an unseen video’s lift from its thumbnail, no feature set gets past half a percent of "
  "the variance, and the 50 pixel components predict nothing. Topic, title, timing and the algorithm’s first test "
  "audience drive most of a video’s spread; a thumbnail’s overall entropy is a crude summary of what it shows.\n")
CVL = {"entropy_linear": "7 entropy measures", "entropy_quadratic": "Entropy + squared terms",
       "entropy_plus_controls": "Entropy + brightness, contrast, colour", "pixel_pcs_50": "50 pixel PCs", "everything": "All of the above"}
w("| Features | Out-of-sample R² |\n|---|---:|")
for kk, lab in CVL.items():
    w(f"| {lab} | {max(0, cv[kk]) * 100:.2f}% |")
w("")

# 10
w(f"## {SECTIONS[9]}\n")
w("- **Correlation, not causation.** Plain thumbnails cluster in particular kinds of upload: announcements, podcasts, "
  "text-only jokes, older videos. Those may underperform for reasons that have nothing to do with the image.")
w("- **Rounded view counts.** YouTube’s listing shows “1.2M”-style figures (2–3 significant digits). That adds roughly "
  "±5% noise to each count but no bias.")
w("- **Thumbnail timing.** The images were scraped on 29 October 2026; creators often swap thumbnails after launch, so "
  "some images are not what viewers first saw.")
w("- **Possibly incomplete download.** The Drive zip is 2.0 GB, which is exactly where Google Drive splits a folder "
  "download into several files. If a second part exists, the channels in it are missing here.")
w("- **Channel mix.** Mostly science, engineering and maker channels, plus some comedy, sports and gaming. Results may "
  "not carry over to other genres.\n")
w("**Worth trying next:** face and text detection (count, size, emotion); CLIP or CNN embeddings in place of raw-pixel "
  "PCA, since what likely matters is semantic rather than linear in pixels; adding title features; and a test on videos "
  "whose thumbnail changed after launch.\n")

# 11
w(f"## {SECTIONS[10]}\n")
w("| Measure | What it captures |\n|---|---|")
w("| Grayscale entropy | Shannon entropy of the 256-bin luminance histogram (bits, max 8): how spread out the tones are. |")
w("| Per-channel RGB entropy | The same, averaged over the R, G and B channels. |")
w("| Joint colour entropy | Entropy of colours quantised to 8×8×8 levels (max 9 bits): how many distinct colours appear. |")
w("| Hue entropy | Entropy over 36 hue bins, counting only saturated, lit pixels: variety of hues. |")
w("| Local (spatial) entropy | Mean entropy in 9-pixel neighbourhoods: how busy small regions are. Unlike histogram entropy, it is sensitive to arrangement. |")
w("| Compression complexity | PNG-compressed bits per pixel: an algorithmic-complexity proxy. |")
w("| Edge density | Share of pixels on a Canny edge (σ = 1.5). |\n")
w("- **Images:** 4:3 thumbnails (about 7%, letterboxed) were cropped to their central 16:9 band; everything was resized to 320×180 before scoring.")
w("- **Outcome:** log₁₀(views) minus log₁₀ of the median views of the 10 uploads before and after on the same channel. "
  "Videos under 30 days old were left out of both the outcome and the baselines.")
w("- **Models:** features standardised within channel, so every effect compares a thumbnail with its own channel’s "
  "typical thumbnail. OLS on channel-demeaned lift, standard errors clustered by channel (47 clusters). Effects "
  "converted from log₁₀ units to % change in views.")
w("- **Pixel PCA:** thumbnails at 64×36 RGB, centred, top 50 components (randomised SVD). Component scores demeaned "
  "within channel before regression; Benjamini–Hochberg FDR across the 50.")
w("- **Prediction:** ridge regression (alpha chosen by internal CV) scored with 5-fold cross-validation.\n")
w("**Files** (in `experiments/thumbnail_entropy/`; [README](../README.md) has the commands to rerun everything):\n")
w("| File | What it does |\n|---|---|")
w("| `src/extract_features.py` | Entropy features and 64×36 pixel arrays, read from the Drive zip or an unzipped folder |")
w("| `src/thumbsrc.py` | Reads thumbnails from a zip or a folder of `<channel>/<video_id>.jpg` |")
w("| `src/fetch_views.py` | View counts and upload order from YouTube channel listings (yt-dlp) |")
w("| `src/analyze.py` | Baselines, regressions, entropy PCA, pixel PCA, base figures |")
w("| `src/robustness.py` | Robustness checks |")
w("| `src/extras.py` | Example galleries, distributions, channel profiles, year trend |")
w("| `src/build_report.py`, `src/report_template.html` | Interactive HTML version (`report/index.html`) |")
w("| `src/build_markdown.py` | This document and its figures |")
w("| `data/analysis_table.csv` | One row per video: features, views, baseline, lift |")
w("| `data/results.json`, `data/extras.json` | Every number in this report |\n")

# appendix
w(f"## {SECTIONS[11]}\n")
w("| Channel | Videos | Median complexity (SD) | Effect of +1 SD complexity | 95% CI | p |\n|---|---:|---:|---:|---:|---:|")
for p in sorted(P, key=lambda p: p["ch"].lower()):
    if p["pct"] is None:
        w(f"| {p['ch']} | {p['n']:,} | {format(p['med'], '+.2f').replace('-', '−')} | – | – | – |")
    else:
        w(f"| {p['ch']} | {p['n']:,} | {format(p['med'], '+.2f').replace('-', '−')} | {f1(p['pct'])} | {f1(p['lo'])} to {f1(p['hi'])} | {fp(p['p'])} |")
w("")

path = f"{OUT}/thumbnail_entropy_report.md"
open(path, "w").write("\n".join(md))
print("wrote", path, len("\n".join(md)), "chars;", len(os.listdir(FIG)), "figures")
