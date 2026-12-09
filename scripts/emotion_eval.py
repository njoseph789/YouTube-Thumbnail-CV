"""
Extra scoring for the emotion benchmark (works on the files emotion_bench.py already wrote).

  1) Similarity-aware scoring: a wrong guess costs less when the emotions are close on the valence/arousal
     plane (happy<->surprise is cheap, happy<->angry is expensive). Reports mean cost, expected cost using the
     predicted probabilities, and a skill score vs the best constant guess.
  2) Consolidated categories: map the 7-class argmax into coarser groups and score those
     (summing probabilities within a group first is also reported as *_sum_acc; it scored lower)
       coarse4 = positive | neutral | negative | surprise
       quad5   = positive | neutral | surprise | neg_high (angry, fear) | neg_low (sad, disgust)
  3) Weak supervision: treat each model as a noisy labeler and combine them without using your labels
       mean_prob  average of the models' probabilities
       vote       majority vote of hard labels (ties broken by mean probability)
       dawid_skene  EM that estimates each labeler's confusion matrix and the true-label posterior
     Your 60 hand labels are used only for scoring, never for fitting the combination.

USAGE (Colab, after emotion_bench.py predict has written emotions_*.csv into the folder):
    python emotion_eval.py --out /content/drive/MyDrive/emotion_bench
Writes emotion_eval_scores.csv in that folder. Rows with 95% bootstrap CIs on accuracy and cost.

Caveats: ~47 labeled crops, so one crop is ~2 points of accuracy. Differences under ~8 points are not
distinguishable. Rare classes (angry, sad: 1 crop each) make the 7-class macro-F1 especially noisy.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EMOS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
# Approximate (valence, arousal) positions, Russell circumplex style. Edit freely: the costs follow from these.
VA = {"happy": (0.8, 0.5), "surprise": (0.3, 0.8), "neutral": (0.0, 0.0), "sad": (-0.7, -0.4),
      "fear": (-0.7, 0.7), "angry": (-0.6, 0.7), "disgust": (-0.6, 0.2)}
SCHEMES = {
    "coarse4": {"happy": "positive", "neutral": "neutral", "surprise": "surprise",
                "angry": "negative", "disgust": "negative", "fear": "negative", "sad": "negative"},
    "quad5": {"happy": "positive", "neutral": "neutral", "surprise": "surprise",
              "angry": "neg_high", "fear": "neg_high", "sad": "neg_low", "disgust": "neg_low"},
}


def cost_matrix():
    v = np.array([VA[e] for e in EMOS])
    d = np.linalg.norm(v[:, None] - v[None], axis=2)
    return d / d.max()


C = cost_matrix()


def group(P, y, scheme):
    names = list(dict.fromkeys(scheme[e] for e in EMOS))
    idx = [[i for i, e in enumerate(EMOS) if scheme[e] == n] for n in names]
    G = np.stack([P[:, ix].sum(1) for ix in idx], 1)
    yg = np.array([names.index(scheme[EMOS[i]]) for i in y])
    return G, yg, names


def macro_f1(y, pred, K):
    f = []
    for k in range(K):
        if (y == k).sum():
            tp = ((y == k) & (pred == k)).sum()
            fp = ((y != k) & (pred == k)).sum()
            fn = ((y == k) & (pred != k)).sum()
            f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


def stats(P, y, idx=None):
    """All metrics for one probability matrix P (n x 7) and integer labels y."""
    if idx is not None:
        P, y = P[idx], y[idx]
    pred = P.argmax(1)
    top2 = np.mean([yy in np.argsort(-p)[:2] for p, yy in zip(P, y)])
    hard = C[y, pred].mean()
    soft = (P * C[y]).sum(1).mean()
    const = C[y].mean(0).min()  # best constant guess, in cost terms
    out = dict(acc=(pred == y).mean(), macro_f1=macro_f1(y, pred, 7), top2=top2,
               cost=hard, soft_cost=soft, skill=1 - hard / const)
    for s, sch in SCHEMES.items():
        G, yg, names = group(P, y, sch)
        # default: take the 7-class argmax, then map it into the group (better in our benchmark)
        pm = np.array([names.index(sch[EMOS[i]]) for i in pred])
        out[f"{s}_acc"] = (pm == yg).mean()
        out[f"{s}_f1"] = macro_f1(yg, pm, len(names))
        # alternative: sum probabilities within each group, then argmax (worse; kept for comparison)
        pg = G.argmax(1)
        out[f"{s}_sum_acc"] = (pg == yg).mean()
    return out


def boot(P, y, key, B, rng):
    n = len(y)
    v = [stats(P, y, rng.randint(0, n, n))[key] for _ in range(B)]
    return np.percentile(v, [2.5, 97.5])


# ---------------------------------------------------------------- weak supervision
def dawid_skene(hard, K=7, iters=50, alpha=1.0):
    n, L = hard.shape
    T = np.full((n, K), 0.1)
    for l in range(L):
        T[np.arange(n), hard[:, l]] += 1
    T /= T.sum(1, keepdims=True)
    for _ in range(iters):
        prior = T.mean(0) + 1e-9
        pi = np.zeros((L, K, K))
        for l in range(L):
            oh = np.eye(K)[hard[:, l]]
            pi[l] = T.T @ oh + alpha
            pi[l] /= pi[l].sum(1, keepdims=True)
        logT = np.log(prior)[None] + sum(np.log(pi[l][:, hard[:, l]]).T for l in range(L))
        logT -= logT.max(1, keepdims=True)
        T = np.exp(logT)
        T /= T.sum(1, keepdims=True)
    return T


def weak_labelers(Ps):
    """Ps: dict name -> (n x 7). Returns dict of combined (n x 7) pseudo-probabilities."""
    arr = np.stack(list(Ps.values()))  # L x n x 7
    mean = arr.mean(0)
    hard = arr.argmax(2).T  # n x L
    votes = np.stack([np.bincount(h, minlength=7) for h in hard]).astype(float)
    vote = votes + 1e-3 * mean  # ties broken by mean probability
    vote /= vote.sum(1, keepdims=True)
    return {"WS mean_prob": mean, "WS vote": vote, "WS dawid_skene": dawid_skene(hard)}


# ---------------------------------------------------------------- main
def load(out):
    bench = pd.read_csv(out / "bench_faces.csv")
    lab = pd.read_csv(out / "labels.csv")
    lab = lab[lab.label.notna() & (lab.label != "unclear")]
    lab = lab.merge(bench[["crop_id", "image", "face_idx"]], on=["crop_id", "image"])
    y = lab.label.map({e: i for i, e in enumerate(EMOS)}).values
    Ps = {}
    for p in sorted(out.glob("emotions_*.csv")):
        d = lab[["image", "face_idx"]].merge(pd.read_csv(p), on=["image", "face_idx"], how="left")
        P = d[[f"p_{e}" for e in EMOS]].values.astype(float)
        if np.isnan(P).any():
            print(f"[skip] {p.name}: missing predictions for {int(np.isnan(P).any(1).sum())} labeled crops")
            continue
        Ps[p.stem[len("emotions_"):]] = P
    return y, Ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="emotion_bench")
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out)
    y, Ps = load(out)
    rng = np.random.RandomState(0)
    print(f"{len(y)} labeled crops; models: {list(Ps)}")
    allP = dict(Ps)
    if len(Ps) >= 3:
        allP.update(weak_labelers(Ps))
    rows = []
    for name, P in allP.items():
        s = stats(P, y)
        lo, hi = boot(P, y, "acc", a.bootstrap, rng)
        clo, chi = boot(P, y, "cost", a.bootstrap, rng)
        rows.append(dict(model=name, **{k: round(v, 3) for k, v in s.items()},
                         acc_ci=f"[{lo:.2f},{hi:.2f}]", cost_ci=f"[{clo:.2f},{chi:.2f}]"))
    df = pd.DataFrame(rows)
    # baselines
    maj = np.bincount(y, minlength=7).argmax()
    base = dict(model="BASELINE majority", acc=round((y == maj).mean(), 3),
                cost=round(C[y, maj].mean(), 3), skill=round(1 - C[y, maj].mean() / C[y].mean(0).min(), 3))
    for s, sch in SCHEMES.items():
        _, yg, _ = group(np.eye(7)[y], y, sch)
        base[f"{s}_acc"] = round(np.bincount(yg).max() / len(yg), 3)
    df = pd.concat([df, pd.DataFrame([base])], ignore_index=True)

    pd.set_option("display.width", 200)
    print("\n== 7-class, similarity-aware (cost: 0 = perfect, 1 = worst; skill: 0 = no better than best constant guess)")
    print(df[["model", "acc", "acc_ci", "macro_f1", "top2", "cost", "cost_ci", "soft_cost", "skill"]
             ].to_string(index=False, na_rep=""))
    print("\n== consolidated categories: 7-class argmax mapped into the group (*_sum_acc = probabilities summed first, worse)")
    print(df[["model", "coarse4_acc", "coarse4_f1", "coarse4_sum_acc", "quad5_acc", "quad5_f1", "quad5_sum_acc"]
             ].to_string(index=False, na_rep=""))

    # paired comparison of each other row vs the best single model (by accuracy), on the same resamples
    ref = max(Ps, key=lambda m: stats(Ps[m], y)["acc"])
    print(f"\n== paired bootstrap vs best single model ({ref}); CI of (row - ref); excludes 0 => real difference")
    n = len(y)
    idxs = [rng.randint(0, n, n) for _ in range(a.bootstrap)]
    for name, P in allP.items():
        if name == ref:
            continue
        da = [stats(P, y, i)["acc"] - stats(Ps[ref], y, i)["acc"] for i in idxs]
        dc = [stats(P, y, i)["cost"] - stats(Ps[ref], y, i)["cost"] for i in idxs]
        print(f"{name:16s} acc diff {np.mean(da):+.3f} [{np.percentile(da, 2.5):+.3f},{np.percentile(da, 97.5):+.3f}]"
              f"   cost diff {np.mean(dc):+.3f} [{np.percentile(dc, 2.5):+.3f},{np.percentile(dc, 97.5):+.3f}]")
    print(f"\nNote: '{ref}' was picked using these same labels, so it is optimistic; ensembles are fit without labels.")
    df.to_csv(out / "emotion_eval_scores.csv", index=False)
    print(f"saved {out / 'emotion_eval_scores.csv'}")


if __name__ == "__main__":
    main()
