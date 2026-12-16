"""Offline part of the steering method and the E4 context control, from the saved activations (CPU, no GPU).

    python experiments/directions.py --models gemma3-4b qwen3-4b mamaylm-4b qwen3-0.6b
    python experiments/directions.py --models gemma3-4b --skip-probe        # directions only (e.g. on Vast)

Activations: data/acts/<model>/shard_*.npz from the HF dataset KOTAYE/llm-idiom-probe-activations (downloaded when
missing; span / right / sent mean hidden states, all layers, bf16 bits). Only ORIG, NEUTRAL and LIT_CONTEXT of the
276 idioms that have a LIT_CONTEXT sentence are used.

1. Split. The 276 idioms -> 20% dev (layer choice, later the strength alpha) and 80% test, seed 42, the same for
   every model: summary/steer/split.json.
2. Direction "figurative - literal" per layer: mean over idioms of span(ORIG) - span(LIT_CONTEXT). The words of the
   span are the same in both sentences, so the difference is the usage. Leave-one-idiom-out: idiom i is scored and
   steered with the direction computed without it.
3. Layer choice on dev idioms only: how well the projection on the (leave-one-out) direction separates ORIG from
   LIT_CONTEXT of the same idiom, d' = mean / sd of the paired projection difference. The 3 best layers (at least 2
   apart) within relative depth LAYER_BAND = 0.25-0.75 -> summary/steer/steer_config.json; steer.py uses them.
   The band is fixed in advance: the plan expects the layer near the E4 peak (0.3-0.6), and a shift in the last
   layers has few layers left to reach the answer (Gemma's dev d' alone would pick layers 30 and 32 of 34).
   Idioms whose span starts the sentence (char 0) in ORIG, NEUTRAL or LIT_CONTEXT (11 of 276) are left out of the
   direction, the layer choice and the probe: the first token is the attention sink (Qwen has no BOS), its massive
   activations (|x| ~ 1000 in one dimension) dominate the mean difference otherwise. In the steering prompt the
   span is never at the start, so steer.py uses the direction for these idioms too (the one without them).
   Also reported: the same on test idioms, NEUTRAL vs LIT_CONTEXT (transfer to generated sentences), and
   |d| / median |span state| (how big the shift by one mean difference is).
   -> summary/steer/<model>_layers.csv, data/results/gpu/<model>/steer/directions.npz (not in git; rebuilt from HF).
4. E4 context control (the probe from analyze.py: StandardScaler + logistic regression C=0.1, 5-fold GroupKFold by
   idiom, ROC-AUC) on each pool: span (E4 as before), right (tokens after the span), sent (whole sentence).
   Layer 0 of right/sent = the context words alone, before any attention: what the topic of the sentence gives.
   At later layers right/sent also carry the span (attention), so "right as high as span" is not by itself proof
   of a context shortcut; layer 0 is the clean control. Transfer: trained on ORIG vs LIT_CONTEXT, tested on
   NEUTRAL vs LIT_CONTEXT of the held-out idioms. Pools are compared on the idioms with tokens after the span in
   both sentences. -> summary/e4_ctrl.csv, summary/e4_ctrl_summary.csv, summary/e4_ctrl.png
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, ROOT, SEED, bf16_to_float32, load_full  # noqa: E402

ACTS = Path(os.environ.get("IDIOM_ACTS", ROOT / "data" / "acts"))
HF_ACTS = "KOTAYE/llm-idiom-probe-activations"
SUMMARY = RESULTS / "summary"
STEER = SUMMARY / "steer"
CONDS = ("ORIG", "NEUTRAL", "LIT_CONTEXT")
POOLS = ("span", "right", "sent")
DEV_SHARE = 0.2
N_LAYERS_PICK, MIN_GAP = 3, 2
LAYER_BAND = (0.25, 0.75)


# ---------------------------------------------------------------- data
def fetch(model: str) -> Path:
    d = ACTS / model
    if not list(d.glob("shard_*.npz")):
        from huggingface_hub import snapshot_download
        print(f"[acts] {model}: downloading from {HF_ACTS}", flush=True)
        snapshot_download(HF_ACTS, repo_type="dataset", allow_patterns=[f"{model}/*"], local_dir=ACTS)
    return d


def load(model: str) -> tuple[pd.DataFrame, dict]:
    """Rows of ORIG / NEUTRAL / LIT_CONTEXT of the idioms with LIT_CONTEXT; pools as float32 [N, L+1, D]."""
    meta = pd.concat(pd.read_parquet(p, columns=["variant_id", "item_id", "idiom_id", "condition"])
                     for p in sorted((RESULTS / model / "lm_probe").glob("shard_*.parquet")))
    lit_items = set(meta.item_id[meta.condition == "LIT_CONTEXT"])
    want = set(meta.variant_id[meta.condition.isin(CONDS) & meta.item_id.isin(lit_items)])
    rows, acts = [], {p: [] for p in POOLS}
    for f in sorted(fetch(model).glob("shard_*.npz")):
        z = np.load(f)
        keep = np.isin(z["variant_id"], list(want))
        rows += list(z["variant_id"][keep])
        for p in POOLS:
            acts[p].append(z[p][keep])
    m = meta.set_index("variant_id").loc[rows].reset_index()
    full = load_full().set_index("variant_id")
    m["at_start"] = (full.span_start.loc[m.variant_id] == 0).to_numpy()
    return m, {p: bf16_to_float32(np.concatenate(v)) for p, v in acts.items()}


def split(idioms: list[str]) -> dict:
    """20% dev / 80% test over idioms; written once and reused, so every model has the same split."""
    path = STEER / "split.json"
    if path.exists():
        s = json.loads(path.read_text())
        assert sorted(s["dev"] + s["test"]) == sorted(idioms), "idioms differ from summary/steer/split.json"
        return s
    ids = sorted(idioms)
    dev = sorted(random.Random(f"{SEED}-steer").sample(ids, round(DEV_SHARE * len(ids))))
    s = {"seed": f"{SEED}-steer", "dev": dev, "test": [i for i in ids if i not in set(dev)]}
    STEER.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(s, ensure_ascii=False, indent=1))
    return s


def by_idiom(m: pd.DataFrame, x: np.ndarray, cond: str, idioms: list[str]) -> np.ndarray:
    """[len(idioms), L+1, D] rows of one condition in the order of idioms."""
    idx = m[m.condition == cond].reset_index().set_index("idiom_id")["index"]
    return x[idx.loc[idioms].to_numpy()]


# ---------------------------------------------------------------- directions and layers
def dprime(v: np.ndarray) -> float:
    return float(v.mean() / v.std(ddof=1)) if len(v) > 1 and v.std() > 0 else float("nan")


def clean_idioms(m: pd.DataFrame) -> set:
    """Idioms with LIT_CONTEXT whose span is not at the start of the sentence in any of ORIG / NEUTRAL / LIT."""
    lit = set(m.idiom_id[m.condition == "LIT_CONTEXT"])
    return lit - set(m.idiom_id[m.at_start])


def directions(model: str, m: pd.DataFrame, acts: dict, sp: dict) -> dict:
    span = acts["span"]
    idioms = sp["dev"] + sp["test"]
    O, N, L = (by_idiom(m, span, c, idioms) for c in CONDS)            # [n, L+1, D]
    diff = O - L
    n_layers = span.shape[1] - 1
    clean = np.isin(idioms, sorted(clean_idioms(m)))
    total = diff[clean].sum(0)
    # direction without idiom i (for an idiom left out anyway: the direction of all clean idioms)
    loo = (total[None] - diff * clean[:, None, None]) / (clean.sum() - clean)[:, None, None]
    u = loo / np.linalg.norm(loo, axis=-1, keepdims=True)
    m_orig = np.einsum("nld,nld->nl", diff, u)                          # (ORIG - LIT) . u_i
    m_neut = np.einsum("nld,nld->nl", N - L, u)                         # (NEUTRAL - LIT) . u_i
    full = total / clean.sum()
    tok_norm = np.median(np.linalg.norm(span, axis=-1), axis=0)          # median |pooled span state| per layer
    dev = np.flatnonzero(clean[:len(sp["dev"])])
    test = len(sp["dev"]) + np.flatnonzero(clean[len(sp["dev"]):])
    rows = []
    for layer in range(n_layers + 1):
        rows.append({"layer": layer, "rel_depth": layer / n_layers,
                     "dprime_dev": dprime(m_orig[dev, layer]), "acc_dev": float((m_orig[dev, layer] > 0).mean()),
                     "dprime_test": dprime(m_orig[test, layer]), "acc_test": float((m_orig[test, layer] > 0).mean()),
                     "neutral_dprime_test": dprime(m_neut[test, layer]),
                     "neutral_acc_test": float((m_neut[test, layer] > 0).mean()),
                     "d_norm": float(np.linalg.norm(full[layer])), "span_norm_median": float(tok_norm[layer]),
                     "d_over_norm": float(np.linalg.norm(full[layer]) / tok_norm[layer])})
    df = pd.DataFrame(rows)
    cand = df[df.rel_depth.between(*LAYER_BAND)].sort_values("dprime_dev", ascending=False)
    pick = []
    for layer in cand.layer:
        if all(abs(layer - p) >= MIN_GAP for p in pick):
            pick.append(int(layer))
        if len(pick) == N_LAYERS_PICK:
            break
    df["picked"] = df.layer.isin(pick)
    STEER.mkdir(parents=True, exist_ok=True)
    df.to_csv(STEER / f"{model}_layers.csv", index=False)
    out = RESULTS / model / "steer"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "directions.npz", layers=np.array(pick), idioms=np.array(idioms), full=full[pick],
             loo=loo[:, pick].astype(np.float32), d_norm=df.d_norm.to_numpy()[pick],
             span_norm_median=tok_norm[pick])
    print(f"[dir] {model}: layers {pick} (rel. depth {[round(p / n_layers, 2) for p in pick]})")
    print(df[df.picked].round(3).to_string(index=False))
    return {"layers": pick, "n_layers": n_layers, "idioms_clean": int(clean.sum()), "dev_clean": len(dev),
            "test_clean": len(test), "rel_depth": [p / n_layers for p in pick],
            "dprime_dev": [float(df.dprime_dev[p]) for p in pick],
            "d_over_norm": [float(df.d_over_norm[p]) for p in pick]}


# ---------------------------------------------------------------- E4 context control
def probe(model: str, m: pd.DataFrame, acts: dict, folds: int = 5) -> list[dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    idioms = sorted(clean_idioms(m))
    X = {c: {p: by_idiom(m, acts[p], c, idioms) for p in POOLS} for c in CONDS}
    ok = ~np.isnan(X["ORIG"]["right"][:, -1, 0]) & ~np.isnan(X["LIT_CONTEXT"]["right"][:, -1, 0]) \
        & ~np.isnan(X["NEUTRAL"]["right"][:, -1, 0])                     # tokens after the span in all three
    keep = np.flatnonzero(ok)
    n_layers = acts["span"].shape[1] - 1
    groups = np.array(idioms)[keep]
    y = np.r_[np.ones(len(keep)), np.zeros(len(keep))]
    g2 = np.r_[groups, groups]
    rows = []
    for p in POOLS:
        for layer in range(n_layers + 1):
            Xa = np.r_[X["ORIG"][p][keep, layer], X["LIT_CONTEXT"][p][keep, layer]]
            Xn = np.r_[X["NEUTRAL"][p][keep, layer], X["LIT_CONTEXT"][p][keep, layer]]
            pred, pred_n = np.zeros(len(y)), np.zeros(len(y))
            for tr, te in GroupKFold(folds).split(Xa, y, g2):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(Xa[tr], y[tr])
                pred[te] = clf.predict_proba(Xa[te])[:, 1]
                pred_n[te] = clf.predict_proba(Xn[te])[:, 1]                # held-out idioms, NEUTRAL in place of ORIG
            rows.append({"model": model, "pool": p, "layer": layer, "rel_depth": layer / n_layers,
                         "auc_orig_lit": roc_auc_score(y, pred), "auc_transfer_neutral_lit": roc_auc_score(y, pred_n),
                         "idioms": len(keep)})
        best = max((r for r in rows if r["pool"] == p), key=lambda r: r["auc_orig_lit"])
        print(f"[e4] {model} {p:5}: best AUC {best['auc_orig_lit']:.3f} at layer {best['layer']}, "
              f"layer 0 {rows[-n_layers - 1]['auc_orig_lit']:.3f}, transfer at best {best['auc_transfer_neutral_lit']:.3f}",
              flush=True)
    return rows


def probe_outputs(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(rows)
    old = SUMMARY / "e4_ctrl.csv"
    if old.exists():                                                    # keep models run earlier
        prev = pd.read_csv(old)
        df = pd.concat([prev[~prev.model.isin(df.model.unique())], df], ignore_index=True)
    df.to_csv(old, index=False)
    summ = []
    for (mod, p), g in df.groupby(["model", "pool"]):
        b = g.loc[g.auc_orig_lit.idxmax()]
        band = g[(g.rel_depth >= 0.3) & (g.rel_depth <= 0.7)]
        summ.append({"model": mod, "pool": p, "idioms": int(b.idioms), "auc_layer0": g.auc_orig_lit.iloc[0],
                     "auc_best": b.auc_orig_lit, "best_layer": int(b.layer), "best_rel_depth": b.rel_depth,
                     "auc_mid_band": band.auc_orig_lit.mean(), "transfer_at_best": b.auc_transfer_neutral_lit,
                     "transfer_mid_band": band.auc_transfer_neutral_lit.mean()})
    s = pd.DataFrame(summ)
    s.to_csv(SUMMARY / "e4_ctrl_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    models = sorted(df.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6), sharey=True, squeeze=False)
    for ax, mod in zip(axes[0], models):
        for p, c in zip(POOLS, ("#2563eb", "#dc2626", "#16a34a")):
            g = df[(df.model == mod) & (df.pool == p)]
            ax.plot(g.rel_depth, g.auc_orig_lit, color=c, lw=1.6, label=f"{p}: ORIG vs LIT")
            ax.plot(g.rel_depth, g.auc_transfer_neutral_lit, color=c, lw=1, ls="--", label=f"{p}: transfer NEUTRAL")
        ax.axhline(0.5, color="#6b7280", lw=1, ls=":")
        ax.set_title(mod, loc="left", fontsize=10)
        ax.set_xlabel("relative layer depth")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("ROC-AUC, unseen idioms")
    axes[0][-1].legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(SUMMARY / "e4_ctrl.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--skip-probe", action="store_true", help="directions only (no E4 control)")
    a = ap.parse_args()
    cfg_path = STEER / "steer_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    probe_rows = []
    for model in a.models:
        m, acts = load(model)
        sp = split(sorted(set(m.idiom_id[m.condition == "LIT_CONTEXT"])))
        cfg[model] = directions(model, m, acts, sp)
        cfg_path.write_text(json.dumps(cfg, indent=1))
        if not a.skip_probe:
            probe_rows += probe(model, m, acts)
        del acts
    if probe_rows:
        probe_outputs(probe_rows)
    print(f"-> {STEER}, {SUMMARY / 'e4_ctrl_summary.csv'}")
