"""Generate thumbnails with the champion pipeline (SDXL + ControlNet + IP-Adapter + text).

Option 1, a creator's style (the layout and references come from what works for that creator):
    python generation/generate.py creator --creator colinfurze \
        --topic "a man building a jet-powered go kart in a workshop" --text "IT ACTUALLY FLIES" -n 2

Option 2, cross-genre: keep a source thumbnail's layout, take the look of another genre's top thumbnails:
    python generation/generate.py restyle --source "images/Thumbnail Images/A.M. Hoops/<id>.jpg" \
        --genre gaming --prompt "basketball player dunking"

Creators and genres are listed by `python generation/generate.py list`. Outputs go to
generation/outputs/<timestamp>/ with a condition.json recording everything that was used.
Needs the thumbnails locally (python generation/fetch_thumbnails.py).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from conditions import draw_layout, render_pose_map
from data import GENRES, load_table

OUT_ROOT = Path(__file__).resolve().parent / "outputs"


def contact_sheet(images, cols=2, width=640):
    h = round(width * images[0].height / images[0].width)
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width, rows * h), "white")
    for i, im in enumerate(images):
        sheet.paste(im.resize((width, h)), ((i % cols) * width, (i // cols) * h))
    return sheet


def genre_refs(genre: str, table, n_creators: int = 3):
    """Top-lift thumbnail of each of the genre's largest creators (train split)."""
    from champion import creator_profile
    creators = (table[(table.genre == genre) & (table.split == "train")].creator.value_counts()
                .head(n_creators).index)
    refs, ids = [], []
    for c in creators:
        p = creator_profile(c, n_refs=1, table=table)
        refs += p.refs
        ids += p.ref_ids
    return refs, ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("creator")
    c.add_argument("--creator", required=True)
    c.add_argument("--topic", required=True)
    c.add_argument("--text", default="", help="overlay text, ideally 3-5 words")
    c.add_argument("--expression", default="surprised")
    c.add_argument("--face", choices=["auto", "yes", "no"], default="auto",
                   help="auto = show a face if most of the creator's top thumbnails have one")
    r = sub.add_parser("restyle")
    r.add_argument("--source", required=True, help="thumbnail whose layout to keep")
    r.add_argument("--genre", required=True, choices=list(GENRES))
    r.add_argument("--prompt", required=True)
    for p in (c, r):
        p.add_argument("-n", type=int, default=2)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--steps", type=int, default=25)
    sub.add_parser("list")
    args = ap.parse_args()

    table = load_table()
    if args.cmd == "list":
        for g, cs in GENRES.items():
            print(f"{g}: {', '.join(cs)}")
        return

    from champion import Champion, creator_profile
    out = OUT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    t0 = time.time()
    champ = Champion()
    print(f"loaded pipeline in {time.time() - t0:.0f}s")

    finals = []
    if args.cmd == "creator":
        prof = creator_profile(args.creator, table=table)
        face = None if args.face == "auto" else args.face == "yes"
        cond = prof.condition(args.topic, args.text, args.expression, face=face)
        meta = {"profile": prof.summary(), "condition": cond.__dict__, "args": vars(args)}
        render_pose_map(cond.face_box, (1344, 768)).save(out / "pose_map.png")
        for i in range(args.n):
            final, raw = champ.generate(cond, prof.refs, seed=args.seed + i, steps=args.steps)
            final.save(out / f"thumb_{i}.jpg", quality=92)
            raw.save(out / f"raw_{i}.png")
            draw_layout(raw, cond).save(out / f"layout_{i}.png")
            finals.append(final)
        refs = prof.refs[:2]
    else:
        refs, ids = genre_refs(args.genre, table)
        source = Image.open(args.source).convert("RGB")
        meta = {"source": args.source, "genre": args.genre, "ref_ids": ids, "args": vars(args)}
        for i in range(args.n):
            img, edges = champ.restyle(source, refs, args.prompt, seed=args.seed + i, steps=args.steps)
            img.save(out / f"restyle_{i}.jpg", quality=92)
            finals.append(img)
        edges.save(out / "edges.png")
        refs = [source.resize((1280, 720))] + refs[:1]
    (out / "condition.json").write_text(json.dumps(meta, indent=2, default=str))
    contact_sheet(refs + finals).save(out / "sheet.jpg", quality=90)
    print("saved to", out)


if __name__ == "__main__":
    main()
