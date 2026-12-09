"""
Facial emotion benchmark for thumbnail faces: compare HSEmotion, DeepFace and zero-shot CLIP
on face crops from faces_final.csv (is_real == 1), then run the chosen model on all faces.
Also outputs continuous valence/arousal (hsemotion_va) and checks them against hand-labeled
intensity / strain columns in labels.csv.

COLAB SETUP:
    !pip -q install hsemotion deepface tf-keras transformers torch pillow opencv-python-headless pandas tqdm
    (DeepFace/TensorFlow is the fussiest install; use --models hsemotion hsemotion_va clip if it fails.)

USAGE
    # 1) Pick ~60 real-face crops spread across channels + a numbered label sheet + blank labels.csv
    python emotion_bench.py crops --images <thumb folder> --faces face_results/faces_final.csv --out emotion_bench --n 60

    # 2) Hand-label emotion_bench/labels.csv: 'label' (see EMOS below, or 'unclear'). Optional extra columns
    #    'intensity' (low/medium/high) and 'strain' (0/1) are scored against model arousal.
    #    Label BEFORE looking at predictions.

    # 3) Run the models on those crops, then score against your labels
    python emotion_bench.py predict --images <thumb folder> --faces emotion_bench/bench_faces.csv --out emotion_bench
    python emotion_bench.py score --out emotion_bench

    # 4) Run the winning model on every real face (resumable)
    python emotion_bench.py predict --images <thumb folder> --faces face_results/faces_final.csv --out emotion_all --models hsemotion_va --resume --real-only

Outputs per model: emotions_<model>.csv with columns image, face_idx, p_angry..p_surprise, pred, conf, valence, arousal
(valence/arousal are filled only by hsemotion_va). All models are mapped to the same 7 classes: EMOS.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

EMOS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NORM = {"anger": "angry", "happiness": "happy", "sadness": "sad", "angry": "angry", "disgust": "disgust",
        "fear": "fear", "happy": "happy", "neutral": "neutral", "sad": "sad", "surprise": "surprise",
        "contempt": None}  # contempt has no counterpart in DeepFace/FER2013; dropped and renormalized


def crop_face(img, r, pad=0.25):
    H, W = img.shape[:2]
    x1, y1 = max(0, int((r.x - pad * r.w) * W)), max(0, int((r.y - pad * r.h) * H))
    x2, y2 = min(W, int((r.x + r.w * (1 + pad)) * W)), min(H, int((r.y + r.h * (1 + pad)) * H))
    return img[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]


# ---------------------------------------------------------------- models: crop(BGR) -> probs over EMOS
class HSEmotion:
    def __init__(self, name="enet_b0_8_best_vgaf"):
        import torch
        from hsemotion.facial_emotions import HSEmotionRecognizer
        # PyTorch >= 2.6 defaults torch.load to weights_only=True, which rejects HSEmotion's pickled timm models.
        # Allow full unpickling only while loading these weights (downloaded from the hsemotion GitHub repo).
        _orig_load = torch.load
        torch.load = lambda *a, **k: _orig_load(*a, **{**k, "weights_only": False})
        try:
            self.fer = HSEmotionRecognizer(model_name=name, device="cuda" if torch.cuda.is_available() else "cpu")
        finally:
            torch.load = _orig_load
        # The saved models were pickled with an older timm. Newer timm's forward() reads attributes that the old
        # pickles lack (e.g. conv_s2d / bn_s2d on DepthwiseSeparableConv); None restores the old behavior.
        for m in getattr(self.fer, "model", torch.nn.Module()).modules():
            if type(m).__name__ == "DepthwiseSeparableConv":
                for attr in ("conv_s2d", "bn_s2d"):
                    if not hasattr(m, attr):
                        setattr(m, attr, None)
        self.names = [NORM.get(self.fer.idx_to_class[i].lower()) for i in range(len(self.fer.idx_to_class))]

    def __call__(self, bgr):
        _, scores = self.fer.predict_emotions(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), logits=False)
        p = {n: float(s) for n, s in zip(self.names, scores) if n}
        v = np.array([p.get(e, 0.0) for e in EMOS])
        return v / v.sum()


class HSEmotionVA(HSEmotion):
    """HSEmotion multi-task model: also outputs continuous valence (negative..positive) and arousal (calm..intense)."""

    def __init__(self, name="enet_b0_8_va_mtl"):
        super().__init__(name)
        self.last_va = (float("nan"), float("nan"))

    def __call__(self, bgr):
        _, scores = self.fer.predict_emotions(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), logits=False)
        scores = np.asarray(scores, dtype=float).ravel()
        self.last_va = (float(scores[-2]), float(scores[-1]))  # valence, arousal are the last two outputs
        p = {n: float(s) for n, s in zip(self.names, scores[:-2]) if n}
        v = np.array([p.get(e, 0.0) for e in EMOS])
        return v / v.sum()


class DeepFaceEmo:
    def __init__(self):
        from deepface import DeepFace
        self.df = DeepFace

    def __call__(self, bgr):
        r = self.df.analyze(bgr, actions=["emotion"], detector_backend="skip", enforce_detection=False, silent=True)
        r = r[0] if isinstance(r, list) else r
        v = np.array([r["emotion"].get(e, 0.0) for e in EMOS], dtype=float)
        return v / v.sum()


class ClipEmo:  # zero-shot; the only option that may cope with cartoon/stylized faces
    ADJ = ["angry", "disgusted", "scared", "happy", "neutral and calm", "sad", "surprised"]

    def __init__(self, name="openai/clip-vit-base-patch32"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.m = CLIPModel.from_pretrained(name).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        self.text = [f"a photo of a person's face looking {a}" for a in self.ADJ]

    def __call__(self, bgr):
        from PIL import Image
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        with self.torch.no_grad():
            inp = self.proc(text=self.text, images=im, return_tensors="pt", padding=True).to(self.dev)
            return self.m(**inp).logits_per_image.softmax(dim=1)[0].cpu().numpy()


class Dummy:  # for testing the pipeline only
    def __call__(self, bgr):
        v = np.random.rand(len(EMOS))
        return v / v.sum()


class DummyVA(Dummy):  # for testing the valence/arousal plumbing only
    last_va = (0.0, 0.0)

    def __call__(self, bgr):
        self.last_va = (float(np.random.randn()), float(np.random.rand()))
        return super().__call__(bgr)


MODELS = {"hsemotion": HSEmotion, "hsemotion_va": HSEmotionVA, "deepface": DeepFaceEmo, "clip": ClipEmo,
          "dummy": Dummy, "dummy_va": DummyVA}


# ---------------------------------------------------------------- commands
def spread_rows(df, n, seed=3):
    rng = np.random.RandomState(seed)
    groups = {c: list(rng.permutation(g.index)) for c, g in df.groupby("channel")}
    picked = []
    while len(picked) < n and groups:
        for c in list(groups):
            if groups[c]:
                picked.append(groups[c].pop())
            else:
                del groups[c]
            if len(picked) == n:
                break
    return df.loc[sorted(picked)]


def cmd_crops(a):
    out, root = Path(a.out), Path(a.images)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(a.faces)
    f = f[(f.is_real == 1) & (f.h >= a.min_h)].reset_index(drop=True)
    if "channel" not in f:
        f["channel"] = f.image.map(lambda s: Path(s).parent.name or Path(s).stem.split("__")[0])
    sel = spread_rows(f, a.n).reset_index(drop=True)
    sel["crop_id"] = range(len(sel))
    tiles = []
    for r in sel.itertuples():
        crop = crop_face(cv2.imread(str(root / r.image)), r)
        cv2.imwrite(str(out / "crops" / f"{r.crop_id:03d}.jpg"), crop)
        t = cv2.resize(crop, (240, 240))
        cv2.putText(t, f"#{r.crop_id}", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        tiles.append(t)
    for s in range(0, len(tiles), 24):
        chunk = tiles[s:s + 24]
        while len(chunk) % 6:
            chunk.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"label_sheet_{s // 24 + 1:02d}.jpg"),
                    np.vstack([np.hstack(chunk[i:i + 6]) for i in range(0, len(chunk), 6)]))
    sel.to_csv(out / "bench_faces.csv", index=False)
    pd.DataFrame({"crop_id": sel.crop_id, "image": sel.image, "label": "", "intensity": "", "strain": ""}
                 ).to_csv(out / "labels.csv", index=False)
    print(f"{len(sel)} crops -> {out}/label_sheet_*.jpg, labels.csv (fill 'label': {', '.join(EMOS)}, unclear; "
          f"optional 'intensity' low/medium/high and 'strain' 0/1), bench_faces.csv")


def cmd_predict(a):
    out, root = Path(a.out), Path(a.images)
    out.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(a.faces)
    if "is_real" in f and a.real_only:
        f = f[f.is_real == 1]
    if a.limit:
        f = f.head(a.limit)
    cols = ["image", "face_idx"] + [f"p_{e}" for e in EMOS] + ["pred", "conf", "valence", "arousal"]
    for name in a.models:
        try:
            model = MODELS[name]()
        except Exception as e:
            print(f"[skip] {name}: {type(e).__name__}: {e}")
            continue
        path = out / f"emotions_{name}.csv"
        rows, done = [], set()
        if a.resume and path.exists():
            old = pd.read_csv(path)
            rows = old.to_dict("records")
            done = set(zip(old.image, old.face_idx))
            print(f"{name}: resuming, {len(done)} faces done")
        cache, n_new = {}, 0
        for r in tqdm([r for r in f.itertuples() if (r.image, r.face_idx) not in done], desc=name):
            if r.image not in cache:
                cache = {r.image: cv2.imread(str(root / r.image))}
            try:
                p = model(crop_face(cache[r.image], r))
            except Exception as e:
                print(f"  {name} failed on {r.image}#{r.face_idx}: {e}")
                continue
            va = getattr(model, "last_va", (float("nan"), float("nan")))
            rows.append(dict(image=r.image, face_idx=r.face_idx, **{f"p_{e}": float(v) for e, v in zip(EMOS, p)},
                             pred=EMOS[int(np.argmax(p))], conf=float(np.max(p)), valence=va[0], arousal=va[1]))
            n_new += 1
            if a.checkpoint and n_new % a.checkpoint == 0:
                pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
        pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
        print(f"{name}: {len(rows)} faces -> {path}")


def cmd_score(a):
    out = Path(a.out)
    bench = pd.read_csv(out / "bench_faces.csv")
    lab_all = pd.read_csv(out / "labels.csv")
    lab = lab_all[lab_all.label.notna() & (lab_all.label != "unclear")]
    lab = lab.merge(bench[["crop_id", "image", "face_idx"]], on=["crop_id", "image"])
    print(f"{len(lab)} labeled crops\nlabel counts: {lab.label.value_counts().to_dict()}")
    print(f"majority-class baseline accuracy: {lab.label.value_counts(normalize=True).max():.3f}\n")
    rows = []
    for p in sorted(out.glob("emotions_*.csv")):
        name = p.stem[len("emotions_"):]
        d = lab.merge(pd.read_csv(p)[["image", "face_idx", "pred", "conf"]], on=["image", "face_idx"])
        acc = (d.label == d.pred).mean()
        f1s = []
        for e in EMOS:
            tp = ((d.label == e) & (d.pred == e)).sum()
            fp = ((d.label != e) & (d.pred == e)).sum()
            fn = ((d.label == e) & (d.pred != e)).sum()
            if (d.label == e).sum():  # macro over classes present in the labels
                f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
        rows.append(dict(model=name, n=len(d), accuracy=round(acc, 3), macro_f1=round(float(np.mean(f1s)), 3)))
        print(f"--- {name}: confusion (rows = your label, cols = prediction)")
        print(pd.crosstab(d.label, d.pred).to_string(), "\n")
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(out / "emotion_scores.csv", index=False)

    # Does model arousal/valence track your hand-labeled intensity / strain?
    full = lab_all.merge(bench[["crop_id", "image", "face_idx"]], on=["crop_id", "image"])
    num = {"low": 1, "medium": 2, "med": 2, "high": 3}
    if "intensity" in full:
        full["intensity_n"] = full.intensity.map(lambda v: num.get(str(v).strip().lower(), np.nan))
        full.loc[full.intensity_n.isna(), "intensity_n"] = pd.to_numeric(full.intensity, errors="coerce")
    if "strain" in full:
        full["strain_n"] = pd.to_numeric(full.strain, errors="coerce")
    for p in sorted(out.glob("emotions_*.csv")):
        e = pd.read_csv(p)
        if "arousal" not in e or e.arousal.isna().all():
            continue
        d = full.merge(e[["image", "face_idx", "valence", "arousal"]], on=["image", "face_idx"])
        print(f"\n--- {p.stem[len('emotions_'):]}: model arousal / valence vs your intensity and strain labels")
        if "intensity_n" in d and d.intensity_n.notna().sum() > 3:
            print(d.groupby("intensity_n")[["arousal", "valence"]].agg(["count", "mean"]).round(3).to_string())
            ok = d.dropna(subset=["arousal", "intensity_n"])  # Spearman = Pearson on ranks (no scipy needed)
            print("Spearman(arousal, intensity) =", round(ok.arousal.rank().corr(ok.intensity_n.rank()), 3))
        if "strain_n" in d and d.strain_n.notna().sum() > 3:
            print(d.groupby("strain_n")[["arousal", "valence"]].agg(["count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("crops")
    c.add_argument("--images", required=True)
    c.add_argument("--faces", required=True)
    c.add_argument("--out", default="emotion_bench")
    c.add_argument("--n", type=int, default=60)
    c.add_argument("--min-h", type=float, default=0.08, help="skip tiny faces (box height as fraction of image)")
    c.set_defaults(fn=cmd_crops)
    p = sp.add_parser("predict")
    p.add_argument("--images", required=True)
    p.add_argument("--faces", required=True)
    p.add_argument("--out", default="emotion_bench")
    p.add_argument("--models", nargs="+", default=["hsemotion", "hsemotion_va", "deepface", "clip"],
                   choices=list(MODELS))
    p.add_argument("--real-only", action="store_true", help="only is_real==1 faces (bench_faces.csv already is)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint", type=int, default=200)
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_predict)
    s = sp.add_parser("score")
    s.add_argument("--out", default="emotion_bench")
    s.set_defaults(fn=cmd_score)
    a = ap.parse_args()
    a.fn(a)
