"""E4 control, part 2: does the span state tell figurative from literal use beyond the words of the context?
(CPU, from the saved activations, as directions.py.)

    python experiments/e4_increment.py --models gemma3-4b qwen3-4b mamaylm-4b qwen3-0.6b

The context alone separates ORIG from LIT_CONTEXT (directions.py: AUC 0.76-0.85 at layer 0), so a high span-probe AUC
does not show by itself that the model encodes how the idiom is used. Here the baseline is the lexical context:
  ctx0           the sentence and the post-span tokens at layer 0 (embeddings: the words, no mixing; the span words
                 are the same in ORIG and LIT_CONTEXT, so this is the context words only)
and the question is what a state at layer l adds to it:
  ctx0 + span_l  the span state             -> gain over ctx0 = usage information in the span beyond the context words
  ctx0 + right_l the post-span tokens state -> the same for any contextualised block (control)
Logistic regression (as in E4), 5-fold GroupKFold by idiom; AUC ORIG vs LIT_CONTEXT on held-out idioms, and transfer:
the same probes scored on NEUTRAL vs LIT_CONTEXT (NEUTRAL has other context words than ORIG, so lexical cues learnt on
ORIG do not carry over; information about how the idiom is used should). Gains with a 95% bootstrap CI over idioms
(out-of-fold predictions, both rows of an idiom resampled together).
-> data/results/gpu/summary/e4_increment.csv, e4_increment.png
"""
import argparse

import numpy as np
import pandas as pd

from directions import SUMMARY, by_idiom, clean_idioms, load

DEPTHS = (0.0, 0.25, 0.35, 0.5, 0.65, 0.75, 1.0)
B = 2000


def oof(X: np.ndarray, Xn: np.ndarray, y: np.ndarray, g: np.ndarray, folds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p, pn = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(X[tr], y[tr])
        p[te], pn[te] = clf.predict_proba(X[te])[:, 1], clf.predict_proba(Xn[te])[:, 1]
    return p, pn


def auc_boot(y: np.ndarray, preds: dict, n: int, seed: int = 42) -> dict:
    """AUC of each prediction and bootstrap samples over idioms (row k and k + n are one idiom)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    out = {}
    for k, p in preds.items():
        samples = np.array([roc_auc_score(y[np.r_[i, i + n]], p[np.r_[i, i + n]]) for i in idx])
        out[k] = (roc_auc_score(y, p), samples)
    return out


def run(model: str) -> list[dict]:
    m, acts = load(model)
    idioms = sorted(clean_idioms(m))
    X = {c: {p: by_idiom(m, acts[p], c, idioms) for p in acts} for c in ("ORIG", "NEUTRAL", "LIT_CONTEXT")}
    del acts
    ok = np.ones(len(idioms), bool)
    for c in X:
        ok &= ~np.isnan(X[c]["right"][:, -1, 0])
    keep = np.flatnonzero(ok)
    n, L = len(keep), X["ORIG"]["span"].shape[1] - 1
    y = np.r_[np.ones(n), np.zeros(n)]
    g = np.r_[np.array(idioms)[keep], np.array(idioms)[keep]]

    def feats(cond, blocks):
        return np.concatenate([X[cond][p][keep, layer] for p, layer in blocks], axis=1)

    def pair(blocks):           # ORIG vs LIT for training, NEUTRAL vs LIT for transfer
        lit = feats("LIT_CONTEXT", blocks)
        return np.r_[feats("ORIG", blocks), lit], np.r_[feats("NEUTRAL", blocks), lit]

    ctx0 = [("sent", 0), ("right", 0)]
    base, base_n = oof(*pair(ctx0), y, g)
    rows = []
    for layer in sorted({round(d * L) for d in DEPTHS}):
        res = {"ctx0": (base, base_n)}
        res["ctx0+span"] = oof(*pair(ctx0 + [("span", layer)]), y, g)
        res["ctx0+right"] = oof(*pair(ctx0 + [("right", layer)]), y, g)
        res["span"] = oof(*pair([("span", layer)]), y, g)
        for split, i in (("orig_lit", 0), ("transfer_neutral_lit", 1)):
            a = auc_boot(y, {k: v[i] for k, v in res.items()}, n)
            r = {"model": model, "layer": layer, "rel_depth": round(layer / L, 3), "test": split, "idioms": n}
            for k, (est, _) in a.items():
                r[f"auc_{k}"] = round(est, 4)
            for k in ("ctx0+span", "ctx0+right"):
                d = a[k][1] - a["ctx0"][1]
                r[f"gain_{k}"] = round(a[k][0] - a["ctx0"][0], 4)
                r[f"gain_{k}_lo"], r[f"gain_{k}_hi"] = (round(float(q), 4) for q in np.percentile(d, [2.5, 97.5]))
            d = a["ctx0+span"][1] - a["ctx0+right"][1]
            r["span_minus_right"] = round(a["ctx0+span"][0] - a["ctx0+right"][0], 4)
            r["span_minus_right_lo"], r["span_minus_right_hi"] = (round(float(q), 4) for q in np.percentile(d, [2.5, 97.5]))
            rows.append(r)
        o, t = rows[-2], rows[-1]
        print(f"[e4+] {model} layer {layer:2} ({layer / L:.2f}): ORIG/LIT ctx0 {o['auc_ctx0']:.3f} "
              f"+span {o['gain_ctx0+span']:+.3f} [{o['gain_ctx0+span_lo']:+.3f}, {o['gain_ctx0+span_hi']:+.3f}] "
              f"+right {o['gain_ctx0+right']:+.3f} | transfer ctx0 {t['auc_ctx0']:.3f} "
              f"+span {t['gain_ctx0+span']:+.3f} [{t['gain_ctx0+span_lo']:+.3f}, {t['gain_ctx0+span_hi']:+.3f}] "
              f"+right {t['gain_ctx0+right']:+.3f}", flush=True)
    return rows


def plot(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(2, len(models), figsize=(4 * len(models), 6.5), sharey="row", squeeze=False)
    for j, model in enumerate(models):
        for i, (split, title) in enumerate((("orig_lit", "ORIG vs LIT_CONTEXT"),
                                            ("transfer_neutral_lit", "transfer: NEUTRAL vs LIT"))):
            ax, d = axes[i, j], df[(df.model == model) & (df.test == split)]
            for k, label, color in (("ctx0+span", "+ span", "#2a6fdb"), ("ctx0+right", "+ post-span tokens", "#999999")):
                ax.plot(d.rel_depth, d[f"gain_{k}"], marker="o", color=color, label=label)
                ax.fill_between(d.rel_depth, d[f"gain_{k}_lo"], d[f"gain_{k}_hi"], color=color, alpha=0.15)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title(f"{model}\n{title}", fontsize=9)
            ax.set_xlabel("layer (relative depth)")
            if j == 0:
                ax.set_ylabel("AUC gain over context words (layer 0)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SUMMARY / "e4_increment.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    out = SUMMARY / "e4_increment.csv"
    rows = []
    for model in a.models:
        rows += run(model)
        df = pd.DataFrame(rows)
        if out.exists():                                                 # keep models run earlier
            prev = pd.read_csv(out)
            df = pd.concat([prev[~prev.model.isin(df.model.unique())], df], ignore_index=True)
        df.to_csv(out, index=False)
    plot(pd.read_csv(out))
    print(f"-> {out}, {SUMMARY / 'e4_increment.png'}")
