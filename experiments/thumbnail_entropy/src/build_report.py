"""Assemble report/index.html from src/report_template.html + data/results.json.
Usage: python3 -I src/build_report.py <project_dir>"""
import json
import os
import sys

from PIL import Image

PROJ = sys.argv[1]
R = json.load(open(f"{PROJ}/data/results.json"))
OUT = f"{PROJ}/report"
os.makedirs(f"{OUT}/img", exist_ok=True)

LABELS = {
    "H_gray": "Grayscale entropy", "H_channels": "Per-channel RGB entropy", "H_color": "Joint colour entropy",
    "H_hue": "Hue entropy", "H_local": "Local (spatial) entropy", "png_bpp": "Compression complexity",
    "edge_density": "Edge density",
}
ROBUST_LABELS = {
    "main (±10 videos)": "Main model (baseline ±10 uploads)",
    "window ±5": "Baseline ±5 uploads",
    "window ±20": "Baseline ±20 uploads",
    "drop lift outliers (|lift| > 1, i.e. beyond ×10/÷10)": "Drop videos beyond ×10 or ÷10",
    "drop each channel's 2% plainest thumbnails": "Drop each channel’s plainest 2%",
    "drop bottom decile entirely": "Drop each channel’s plainest 10%",
    "channels with ≥ median #videos": "Larger channels only",
    "channels with < median #videos": "Smaller channels only",
}
CV_LABELS = {
    "entropy_linear": "7 entropy measures", "entropy_quadratic": "Entropy + squared terms",
    "entropy_plus_controls": "Entropy + brightness, contrast, colour", "pixel_pcs_50": "50 pixel PCs",
    "everything": "All of the above",
}

data = dict(
    lift=R["lift_summary"],
    bands=[dict(n=b["n"], pct=b["pct"], lo=b["lo"], hi=b["hi"]) for b in R["complexity_bands"]],
    loadings=sorted([dict(label=LABELS[k], v=v) for k, v in R["entropy_feature_pca"][0]["loadings"].items()],
                    key=lambda r: -r["v"]),
    forest=[dict(label=LABELS[u["feature"]], pct=u["pct"], pct_lo=u["pct_lo"], pct_hi=u["pct_hi"], p=u["p"],
                 pct_ctrl=u["pct_ctrl"]) for u in R["entropy_univariate"]],
    robust=[dict(label=ROBUST_LABELS[k], **v) for k, v in R["robustness"].items() if k in ROBUST_LABELS],
    cv=[dict(label=CV_LABELS[k], v=v) for k, v in R["cv_r2"].items()],
    pcs=[dict(k=c["k"], var=c["var_ratio"], pct=c["pct_joint"], t=c["t_joint"], p=c["p_joint"], q=c["q_joint"])
         for c in R["pixel_pca"]["components"]],
)

# ---- extras: galleries, distributions, channel profiles, trend, deciles, correlations ----
X = json.load(open(f"{PROJ}/data/extras.json"))
to_pct = lambda l: (10 ** l - 1) * 100
data.update(
    gallery=X["gallery"], chanex=X["channels_ex"], lift_hist=X["lift_hist"],
    profiles=X["profiles"], trend=X["trend"],
    dists=[dict(d, label=LABELS[d["key"]]) for d in X["dists"]],
    deciles=[dict(key=k, label="Complexity index" if k == "complexity_index" else LABELS[k],
                  pct=[to_pct(m) for m in b["mean"]],
                  lo=[to_pct(m - 1.96 * s) for m, s in zip(b["mean"], b["se"])],
                  hi=[to_pct(m + 1.96 * s) for m, s in zip(b["mean"], b["se"])])
             for k, b in [("complexity_index", R["binned"]["complexity_index"])] + [(k, R["binned"][k]) for k in LABELS]],
)
CORR_KEYS = list(LABELS) + ["brightness", "contrast", "saturation", "colorfulness"]
CORR_SHORT = ["Grayscale H", "RGB H", "Colour H", "Hue H", "Local H", "Compression", "Edges",
              "Brightness", "Contrast", "Saturation", "Colourfulness"]
fc = R["feature_corr"]
data["corr"] = dict(labels=CORR_SHORT, m=[[fc[c][r] for c in CORR_KEYS] for r in CORR_KEYS])

# checks for claims the new sections make in prose
for d in data["deciles"]:
    if d["key"] != "H_hue":
        assert min(range(10), key=lambda k: d["pct"][k]) == 0, d["key"]
        assert -12 < d["pct"][0] < -8, (d["key"], d["pct"][0])
ent = list(LABELS)
assert all(abs(fc[a][b]) <= 0.16 for a in ent for b in ("brightness", "contrast")), "entropy vs brightness/contrast"
assert all(abs(t["rel"]) < 0.2 for t in X["trend"])
assert sum(p["pct"] is not None and p["pct"] > 0 for p in X["profiles"]) == 34

# Sanity checks: the prose hard-codes these, so fail loudly if the data disagree.
assert R["coverage"]["analysis_n"] == 15729 and R["coverage"]["analysis_channels"] == 47
assert round(R["complexity_bands"][0]["pct"]) == -21
assert R["bottom_decile_channels_negative"] == [33, 47]
assert round(R["entropy_feature_pca"][0]["var_ratio"], 2) == 0.70
assert sum(c["q_joint"] < 0.05 for c in R["pixel_pca"]["components"]) == 0

for name, width in [("pixel_pcs_top_variance", 2000), ("pixel_pcs_most_influential", 2000)]:
    im = Image.open(f"{PROJ}/figures/{name}.png").convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(f"{OUT}/img/{name}.jpg", quality=84, optimize=True, progressive=True)

html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_template.html")).read()
html = html.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
open(f"{OUT}/index.html", "w").write(html)
print("wrote", f"{OUT}/index.html", os.path.getsize(f"{OUT}/index.html"), "bytes")
for f in sorted(os.listdir(f"{OUT}/img")):
    print(" ", f, os.path.getsize(f"{OUT}/img/{f}") // 1024, "KB")
