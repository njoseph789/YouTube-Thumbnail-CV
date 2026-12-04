"""Example galleries, explainer figure and extra chart data for the report.

Outputs:
  data/extras.json            gallery picks, distributions, channel profiles, year trend
  report/img/t/<id>.jpg       256x144 thumbnails used by the galleries
  report/img/how_entropy.png  how each entropy measure "sees" a plain vs. a busy thumbnail
  report/img/mean_d<k>.png    average thumbnail of each within-channel complexity decile

Usage: python3 -I src/extras.py <project_dir> <thumbnail zip or folder>
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import canny
from skimage.filters.rank import entropy as rank_entropy
from skimage.morphology import disk
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for thumbsrc under python -I
from thumbsrc import ThumbSource

PROJ, ZIP_PATH = sys.argv[1], sys.argv[2]
DATA, IMG = f"{PROJ}/data", f"{PROJ}/report/img"
os.makedirs(IMG, exist_ok=True)
ENT = ["H_gray", "H_channels", "H_color", "H_hue", "H_local", "png_bpp", "edge_density"]
rng = np.random.default_rng(7)

ana = pd.read_csv(f"{DATA}/analysis_table.csv")
thumbs = np.load(f"{DATA}/thumbs_64x36.npy")
SRC = ThumbSource(ZIP_PATH)

# --- complexity indices --------------------------------------------------------
# absolute (compares thumbnails across the whole dataset) -> used for the gallery
Zg = (ana[ENT] - ana[ENT].mean()) / ana[ENT].std()
pg = PCA(1).fit(Zg)
ana["cx_abs"] = pg.transform(Zg)[:, 0] * (1 if pg.components_[0].sum() > 0 else -1)
ana["cx_abs"] /= ana["cx_abs"].std()
# within channel (as in the analysis) -> used for channel examples and deciles
Zw = ana[ENT] - ana.groupby("channel")[ENT].transform("mean")
Zw = Zw / Zw.std()
pw = PCA(1).fit(Zw)
ana["cx_w"] = pw.transform(Zw)[:, 0] * (1 if pw.components_[0].sum() > 0 else -1)
ana["cx_w"] /= ana["cx_w"].std()


def load(ch, vid):
    im = SRC.image(ch, vid)
    w, h = im.size
    th = round(w * 9 / 16)
    if h > th + 2:
        top = (h - th) // 2
        im = im.crop((0, top, w, top + th))
    return im


def strip(df, name):
    """Save the rows' thumbnails side by side as one JPEG (one request instead of eight)."""
    canvas = Image.new("RGB", (256 * len(df), 144))
    for i, (_, r) in enumerate(df.iterrows()):
        canvas.paste(load(r["channel"], r["video_id"]).resize((256, 144), Image.LANCZOS), (256 * i, 0))
    canvas.save(f"{IMG}/{name}.jpg", quality=80, optimize=True, progressive=True)
    return f"img/{name}.jpg"


def items(df, col, name):
    return dict(strip=strip(df, name), items=[
        dict(ch=r["channel"], v=float(r[col]), lift=float(r["lift"]), title=str(r["title"])[:90])
        for _, r in df.iterrows()])


# --- 1. gallery: bottom 1%, middle, top 1% for each measure ----------------------
GAL = [("cx_abs", "Complexity index"), ("H_gray", "Grayscale entropy"), ("H_color", "Joint colour entropy"),
       ("H_local", "Local (spatial) entropy"), ("edge_density", "Edge density"), ("H_hue", "Hue entropy"),
       ("png_bpp", "Compression complexity")]
gallery = []
for col, label in GAL:
    r = ana[col].rank(pct=True)
    pick = lambda mask: ana[mask].sample(8, random_state=int(rng.integers(1e6))).sort_values(col)
    gallery.append(dict(
        key=col, label=label,
        p1=float(ana[col].quantile(0.01)), p50=float(ana[col].median()), p99=float(ana[col].quantile(0.99)),
        low=items(pick(r <= 0.01), col, f"g_{col}_low"),
        mid=items(pick((r > 0.47) & (r < 0.53)), col, f"g_{col}_mid"),
        high=items(pick(r >= 0.99), col, f"g_{col}_high"),
    ))

# --- 2. channel examples: 10 largest channels, 4 plainest + 4 busiest within channel
big = ana["channel"].value_counts().head(10).index
chan_ex = []
for ci, ch in enumerate(big):
    g = ana[ana["channel"] == ch].sort_values("cx_w")
    dec = pd.qcut(g["cx_w"].rank(method="first"), 10, labels=False)
    gap = g["lift"][dec == 0].mean() - g["lift"][dec > 0].mean()
    chan_ex.append(dict(
        ch=ch, n=int(len(g)), gap=float((10 ** gap - 1) * 100),
        low=items(g.head(4), "cx_w", f"c{ci}_low"),
        high=items(g.tail(4).iloc[::-1], "cx_w", f"c{ci}_high"),
    ))

# --- 3. distributions of each measure -----------------------------------------
dists = []
for col in ENT:
    lo, hi = ana[col].quantile([0.005, 0.995])
    counts, edges = np.histogram(ana[col].clip(lo, hi), bins=36, range=(lo, hi))
    dists.append(dict(key=col, lo=float(lo), hi=float(hi), counts=counts.tolist(), median=float(ana[col].median())))
lift_counts, lift_edges = np.histogram(ana["lift"].clip(-1.5, 1.5), bins=60, range=(-1.5, 1.5))

# --- 4. channel profiles --------------------------------------------------------
res = json.load(open(f"{DATA}/results.json"))
slopes = {r["channel"]: r for r in res["per_channel"]}
prof = []
for ch, g in ana.groupby("channel"):
    s = slopes.get(ch)
    prof.append(dict(
        ch=ch, n=int(len(g)), med=float(g["cx_abs"].median()),
        q25=float(g["cx_abs"].quantile(0.25)), q75=float(g["cx_abs"].quantile(0.75)),
        pct=float(s["pct"]) if s else None,
        lo=float((10 ** (s["beta"] - 1.96 * s["se"]) - 1) * 100) if s else None,
        hi=float((10 ** (s["beta"] + 1.96 * s["se"]) - 1) * 100) if s else None,
        p=float(s["p"]) if s else None,
    ))
prof.sort(key=lambda r: -r["med"])

# --- 5. trend by (approximate) upload year --------------------------------------
ana["year"] = pd.to_datetime(ana["approx_timestamp"], unit="s").dt.year
ana["cx_rel"] = ana["cx_abs"] - ana.groupby("channel")["cx_abs"].transform("mean")
trend = []
for y, g in ana.groupby("year"):
    if len(g) < 100:
        continue
    trend.append(dict(year=int(y), n=int(len(g)),
                      raw=float(g["cx_abs"].mean()), raw_se=float(g["cx_abs"].std() / np.sqrt(len(g))),
                      rel=float(g["cx_rel"].mean()), rel_se=float(g["cx_rel"].std() / np.sqrt(len(g))),
                      lift=float(g["lift"].mean())))

# --- 6. average thumbnail per within-channel complexity decile -------------------
dec_all = ana.groupby("channel")["cx_w"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
for k in range(10):
    m = thumbs[ana.loc[dec_all == k, "row"].to_numpy()].astype(np.float32).mean(0)
    Image.fromarray(m.clip(0, 255).astype(np.uint8)).resize((192, 108), Image.BICUBIC).save(f"{IMG}/mean_d{k}.png")

# --- 7. explainer figure: what each measure sees ---------------------------------
def pick_near(q):
    target = ana["cx_abs"].quantile(q)
    cand = ana.iloc[(ana["cx_abs"] - target).abs().argsort()[:40]]
    cand = cand[(cand["brightness"].between(40, 215))]          # avoid near-black / near-white cards
    return cand.iloc[0]

ex = [("Plain thumbnail", pick_near(0.04)), ("Busy thumbnail", pick_near(0.96))]
INK, INK2, SLATE = "#121212", "#56616a", "#2e6f8e"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "font.size": 10,
                     "axes.edgecolor": "#c2c2c2", "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), gridspec_kw=dict(width_ratios=[1.25, 1, 1.25, 1.25], hspace=0.55))
for r, (lab, row) in enumerate(ex):
    im = load(row["channel"], row["video_id"]).resize((320, 180), Image.LANCZOS)
    gray = np.array(im.convert("L"))
    loc = rank_entropy(gray, disk(4))
    edges = canny(gray.astype(np.float32) / 255, sigma=1.5)
    a = axes[r]
    a[0].imshow(im); a[0].set_title(f"{lab}\n{row['channel']}", loc="left", fontsize=10, color=INK)
    a[1].bar(np.arange(256), np.bincount(gray.ravel(), minlength=256), width=1.0, color=SLATE)
    a[1].set_title(f"Tone histogram\ngrayscale entropy {row['H_gray']:.2f} bits", loc="left", fontsize=10, color=INK)
    a[1].set_yticks([]); a[1].set_xticks([0, 128, 255]); a[1].set_xlim(0, 255)
    h = a[2].imshow(loc, cmap="Blues", vmin=0, vmax=6.5)
    a[2].set_title(f"Local entropy map\nmean {row['H_local']:.2f} bits", loc="left", fontsize=10, color=INK)
    a[3].imshow(~edges, cmap="gray")
    a[3].set_title(f"Canny edges\n{row['edge_density']*100:.1f}% of pixels", loc="left", fontsize=10, color=INK)
    for ax in (a[0], a[2], a[3]):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
cb = fig.colorbar(h, ax=axes[:, 2], fraction=0.035, pad=0.02)
cb.set_label("bits in 9-px neighbourhood", color=INK2, fontsize=9); cb.outline.set_visible(False)
fig.savefig(f"{IMG}/how_entropy.png", dpi=110, bbox_inches="tight", facecolor="white")
plt.close(fig)

json.dump(dict(
    gallery=gallery, channels_ex=chan_ex, dists=dists,
    lift_hist=dict(counts=lift_counts.tolist(), lo=-1.5, hi=1.5),
    profiles=prof, trend=trend,
    how=[dict(label=l, ch=r["channel"], H_gray=float(r["H_gray"]), H_local=float(r["H_local"]),
              edge=float(r["edge_density"]), lift=float(r["lift"])) for l, r in ex],
), open(f"{DATA}/extras.json", "w"))
print("images:", sorted(os.listdir(IMG)))
print("trend:", [(t["year"], round(t["raw"], 2), round(t["rel"], 2)) for t in trend])
print("channel gaps:", [(c["ch"], round(c["gap"], 1)) for c in chan_ex])
print("how examples:", [(l, r["channel"], r["video_id"]) for l, r in ex])
