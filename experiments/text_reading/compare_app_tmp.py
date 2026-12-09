"""TEMPORARY review app: each thumbnail next to the overlay text read from it.

Left: the thumbnail with its `overlayed text` boxes drawn (green = ocr_conf >= the min-conf slider, red =
below, numbered by box_id). Right: every box's crop with its text, lines and ocr_conf.

Reads the outputs of read_overlay_text.py; needs only streamlit, pandas and Pillow (no torch).

Run from the repo root:
    streamlit run experiments/text_reading/compare_app_tmp.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GREEN, RED = (0, 200, 80), (230, 40, 40)

st.set_page_config(page_title="Overlay text review", layout="wide")


@st.cache_data
def load(results_dir):
    boxes = pd.read_csv(Path(results_dir) / "overlay_text_boxes.csv", keep_default_na=False)
    boxes["ocr_conf"] = pd.to_numeric(boxes.ocr_conf)
    return boxes


def crop_of(r, image_dir, results_dir, pad):
    """Saved crop if there is one, else cut it from the thumbnail with the same padding rule."""
    f = getattr(r, "crop_file", "")
    if f and (Path(results_dir) / f).exists():
        return Image.open(Path(results_dir) / f)
    img = Image.open(Path(image_dir) / r.image).convert("RGB")
    p = pad * min(r.x2 - r.x1, r.y2 - r.y1)
    return img.crop((max(0, r.x1 - p), max(0, r.y1 - p), min(img.width, r.x2 + p), min(img.height, r.y2 + p)))


def draw_boxes(path, rows, min_conf):
    img = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(img)
    w = max(2, img.width // 300)
    try:
        font = ImageFont.truetype("arial.ttf", max(14, img.width // 40))
    except OSError:
        font = ImageFont.load_default()
    for r in rows.itertuples():
        color = GREEN if r.ocr_conf >= min_conf and r.text else RED
        d.rectangle((r.x1, r.y1, r.x2, r.y2), outline=color, width=w)
        d.text((r.x1 + w, r.y1 + w), str(r.box_id), fill=color, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return img


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    results_dir = st.text_input("Results folder", str(HERE / "results"))
    image_dir = st.text_input("Images folder", str(REPO / "images" / "labeled_subset"))
    pad = st.number_input("Crop padding (if no saved crops)", 0.0, 1.0, 0.1, 0.05)
    min_conf = st.slider("min ocr_conf (green / red)", 0.0, 1.0, 0.5, 0.05)
    show = st.radio("Show thumbnails with", ["all boxes", "a box below min_conf", "every box at or above min_conf"])
    sort = st.selectbox("Sort by", ["image name", "lowest ocr_conf first", "highest ocr_conf first"])
    query = st.text_input("Text or image contains")
    per_page = st.select_slider("Thumbnails per page", [5, 10, 20, 50], 10)

if not (Path(results_dir) / "overlay_text_boxes.csv").exists():
    st.error(f"No overlay_text_boxes.csv in {results_dir}. Run read_overlay_text.py first.")
    st.stop()
boxes = load(results_dir)

# ----------------------------------------------------------------------------- filter
ok = (boxes.ocr_conf >= min_conf) & (boxes.text != "")
per_image = boxes.assign(ok=ok).groupby("image").agg(min_conf=("ocr_conf", "min"), all_ok=("ok", "all"))
if show == "a box below min_conf":
    per_image = per_image[~per_image.all_ok]
elif show == "every box at or above min_conf":
    per_image = per_image[per_image.all_ok]
if query:
    q = query.lower()
    hit = boxes[boxes.text.str.lower().str.contains(q, regex=False) | boxes.image.str.lower().str.contains(q, regex=False)]
    per_image = per_image[per_image.index.isin(hit.image)]
if sort == "lowest ocr_conf first":
    per_image = per_image.sort_values("min_conf")
elif sort == "highest ocr_conf first":
    per_image = per_image.sort_values("min_conf", ascending=False)
images = list(per_image.index)

# ----------------------------------------------------------------------------- header
st.title("Overlay text review")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Boxes", len(boxes))
c2.metric(f"Boxes read (>= {min_conf:.2f})", int(ok.sum()))
c3.metric("Thumbnails with boxes", boxes.image.nunique())
c4.metric("Thumbnails shown", len(images))
if not images:
    st.info("No thumbnails match the filters.")
    st.stop()

n_pages = (len(images) - 1) // per_page + 1
page = st.number_input(f"Page (of {n_pages})", 1, n_pages, 1) if n_pages > 1 else 1

# ----------------------------------------------------------------------------- thumbnails
for image in images[(page - 1) * per_page: page * per_page]:
    rows = boxes[boxes.image == image].sort_values("box_id")
    st.divider()
    st.subheader(image)
    left, right = st.columns([3, 2])
    with left:
        path = Path(image_dir) / image
        if path.exists():
            st.image(draw_boxes(path, rows, min_conf))
        else:
            st.warning(f"Image not found: {path}")
    with right:
        for r in rows.itertuples():
            color = "green" if r.ocr_conf >= min_conf and r.text else "red"
            st.markdown(f"**Box {r.box_id}** · ocr_conf :{color}[{r.ocr_conf:.2f}] · det_score {float(r.det_score):.2f}"
                        f" · was `{r.original_label}`")
            try:
                st.image(crop_of(r, image_dir, results_dir, pad))
            except FileNotFoundError:
                st.caption("crop unavailable")
            st.code(r.text if r.text else "(no text read)", language=None)
            if r.n_lines > 1:
                st.caption("Lines: " + r.lines)
