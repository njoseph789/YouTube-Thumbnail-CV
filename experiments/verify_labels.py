"""Streamlit app for manually verifying the labeled subset (images/face_labels.csv).

One image at a time: toggle any wrong labels, then hit "Confirm & next". Every change is written to the
CSV immediately, and a `verified` column tracks which rows you've checked, so you can stop and resume.
has_real_face implies has_face.

Usage:
    streamlit run experiments/verify_labels.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "images" / "face_labels.csv"
LABELS = ["has_face", "has_real_face", "has_overlayed_text"]

st.set_page_config(page_title="Verify thumbnail labels", layout="wide")


def load():
    df = pd.read_csv(CSV)
    if "verified" not in df:
        df["verified"] = 0
    return df


def save(df):
    df["has_face"] = df["has_face"] | df["has_real_face"]
    df.to_csv(CSV, index=False)


if "df" not in st.session_state:
    st.session_state.df = load()
    st.session_state.i = 0
df = st.session_state.df
n = len(df)


def go(i):
    st.session_state.i = max(0, min(n - 1, i))


def next_unverified():
    rest = [j for j in list(range(st.session_state.i + 1, n)) + list(range(st.session_state.i)) if not df.at[j, "verified"]]
    go(rest[0] if rest else st.session_state.i)


def set_label(i, lab):
    val = int(st.session_state[f"{lab}_{i}"])
    df.at[i, lab] = val
    # keep has_real_face => has_face consistent, including the other toggle's state
    if lab == "has_real_face" and val:
        df.at[i, "has_face"] = 1
        st.session_state[f"has_face_{i}"] = True
    if lab == "has_face" and not val:
        df.at[i, "has_real_face"] = 0
        st.session_state[f"has_real_face_{i}"] = False
    save(df)


def confirm():
    df.at[st.session_state.i, "verified"] = 1
    save(df)
    next_unverified()


# sidebar: progress + navigation
done = int(df["verified"].sum())
st.sidebar.progress(done / n, text=f"{done}/{n} verified")
st.sidebar.number_input("Jump to #", 0, n - 1, key="jump", on_change=lambda: go(st.session_state.jump))
st.sidebar.button("Next unverified", on_click=next_unverified, width="stretch")
st.sidebar.divider()
st.sidebar.caption("Label counts")
st.sidebar.dataframe(df[LABELS].sum().rename("count"), width="stretch")

i = st.session_state.i
row = df.loc[i]
img_col, ctl_col = st.columns([3, 1])

with img_col:
    st.image(str(ROOT / row["source_path"]), width="stretch")
    st.caption(f"#{i} · {row['source_path']}")

with ctl_col:
    st.subheader(f"#{i} {'✅ verified' if row['verified'] else '⬜ unverified'}")
    for lab in LABELS:
        # key includes the row index so widgets reset when moving to another image
        st.session_state.setdefault(f"{lab}_{i}", bool(row[lab]))
        st.toggle(lab, key=f"{lab}_{i}", on_change=set_label, args=(i, lab))
    st.button("Confirm & next ➜", type="primary", on_click=confirm, width="stretch")
    prev, nxt = st.columns(2)
    prev.button("◀ Prev", on_click=go, args=(i - 1,), width="stretch")
    nxt.button("Next ▶", on_click=go, args=(i + 1,), width="stretch")
