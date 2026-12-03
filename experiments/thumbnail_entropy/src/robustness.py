"""Robustness checks for the entropy result: baseline window, outliers, placeholder thumbnails,
and a split by channel size. Appends to data/results.json under "robustness".
Usage: python3 -I src/robustness.py <project_dir>"""
import json, sys
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.decomposition import PCA
PROJ = sys.argv[1]; DATA = f"{PROJ}/data"
ENT = ["H_gray", "H_channels", "H_color", "H_hue", "H_local", "png_bpp", "edge_density"]
FETCH = pd.Timestamp("2026-12-03", tz="UTC").timestamp()

views = pd.read_csv(f"{DATA}/views.csv")
views = views[views.tab == "videos"].drop_duplicates(["channel", "video_id"])
feat = pd.read_csv(f"{DATA}/features.csv")

def build(window, min_age=30):
    rows = []
    for ch, g in views.groupby("channel"):
        g = g.sort_values("rank").reset_index(drop=True)
        v = g.view_count.to_numpy(float); age = (FETCH - g.approx_timestamp.to_numpy(float)) / 86400
        ok = (v > 0) & ~(age < min_age); lv = np.log10(np.maximum(v, 1))
        for i in range(len(g)):
            idx = [j for j in range(max(0, i-window), min(len(g), i+window+1)) if j != i and ok[j]]
            if ok[i] and len(idx) >= max(4, int(0.6*window)):
                rows.append((ch, g.video_id[i], lv[i] - np.median(lv[idx])))
    d = pd.DataFrame(rows, columns=["channel", "video_id", "lift"]).merge(feat, on=["channel", "video_id"])
    for c in ENT:
        x = d[c] - d.groupby("channel")[c].transform("mean"); d[f"z_{c}"] = x / x.std()
    sc = PCA(1).fit(d[[f"z_{c}" for c in ENT]]).transform(d[[f"z_{c}" for c in ENT]])[:, 0]
    if np.corrcoef(sc, d["z_png_bpp"])[0, 1] < 0: sc = -sc
    d["cx"] = sc / sc.std()
    d["lift_w"] = d.lift - d.groupby("channel").lift.transform("mean")
    return d

def fit(d, col="cx"):
    m = sm.OLS(d.lift_w, sm.add_constant(d[[col]])).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.channel)[0]})
    b, se = m.params[col], m.bse[col]
    return dict(n=int(len(d)), pct=(10**b-1)*100, lo=(10**(b-1.96*se)-1)*100, hi=(10**(b+1.96*se)-1)*100, p=float(m.pvalues[col]))

def bottom_decile_gap(d):
    dec = d.groupby("channel").cx.transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    lo = d.lift_w[dec == 0]; rest = d.lift_w[dec > 0]
    diff = lo.mean() - rest.mean(); se = np.sqrt(lo.var()/len(lo) + rest.var()/len(rest))
    return dict(pct=(10**diff-1)*100, lo=(10**(diff-1.96*se)-1)*100, hi=(10**(diff+1.96*se)-1)*100)

out = {}
base = build(10)
out["main (±10 videos)"] = fit(base)
out["window ±5"] = fit(build(5))
out["window ±20"] = fit(build(20))
out["drop lift outliers (|lift| > 1, i.e. beyond ×10/÷10)"] = fit(base[base.lift.abs() <= 1])
q02 = base.groupby("channel").cx.transform(lambda s: s.quantile(0.02))
out["drop each channel's 2% plainest thumbnails"] = fit(base[base.cx > q02])
dec = base.groupby("channel").cx.transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
out["drop bottom decile entirely"] = fit(base[dec > 0])
out["only top 9 deciles vs. bottom decile gap"] = bottom_decile_gap(base)
sizes = base.groupby("channel").size()
big = sizes[sizes >= sizes.median()].index
out["channels with ≥ median #videos"] = fit(base[base.channel.isin(big)])
out["channels with < median #videos"] = fit(base[~base.channel.isin(big)])
for k, v in out.items():
    print(f"{k:55s} " + "  ".join(f"{kk}={vv:.3f}" if isinstance(vv, float) else f"{kk}={vv}" for kk, vv in v.items()))

# Complexity bands (the report's headline chart) and the number of channels where the plainest
# tenth does worse than the rest. Uses analyze.py's analysis sample (data/analysis_table.csv).
a = pd.read_csv(f"{DATA}/analysis_table.csv")
Z = pd.DataFrame({c: a[c] - a.groupby("channel")[c].transform("mean") for c in ENT}); Z = Z / Z.std()
cx = PCA(1).fit_transform(Z)[:, 0]
if np.corrcoef(cx, Z.png_bpp)[0, 1] < 0: cx = -cx
a["cx"] = cx; a["lift_w"] = a.lift - a.groupby("channel").lift.transform("mean")
pr = a.groupby("channel").cx.rank(pct=True)
bands = pd.cut(pr, [0, 0.02, 0.05, 0.10, 0.5, 0.9, 1.0], labels=["0-2%", "2-5%", "5-10%", "10-50%", "50-90%", "90-100%"])
g = a.groupby(bands, observed=True).lift_w.agg(["mean", "count", "sem"])
g["pct"] = (10**g["mean"]-1)*100; g["lo"] = (10**(g["mean"]-1.96*g["sem"])-1)*100; g["hi"] = (10**(g["mean"]+1.96*g["sem"])-1)*100
per = a.assign(b=pr <= 0.10).groupby(["channel", "b"]).lift_w.mean().unstack()
print(g[["count", "pct", "lo", "hi"]].round(1))
print("channels where the plainest tenth does worse:", int((per[True] < per[False]).sum()), "of", len(per))

res = json.load(open(f"{DATA}/results.json")); res["robustness"] = out
res["complexity_bands"] = [dict(band=str(i), n=int(r["count"]), pct=float(r["pct"]), lo=float(r["lo"]), hi=float(r["hi"]))
                           for i, r in g.iterrows()]
res["bottom_decile_channels_negative"] = [int((per[True] < per[False]).sum()), int(len(per))]
json.dump(res, open(f"{DATA}/results.json", "w"), indent=1)
