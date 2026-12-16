"""Confidence intervals and controls for E1-E3, from the results already in data/results/gpu (CPU, ~1 min).

    python experiments/stats.py              # all models -> data/results/gpu/summary/stats/*.csv + stats.txt

Every interval is a percentile bootstrap over idioms (10 000 resamples, seed 42). In v1 each idiom has exactly one
sentence (824 items = 824 idioms) and one T1 question per condition, so resampling idioms resamples questions
without breaking any dependence. Paired differences resample the same idioms in both arms.

E1 (T1 only):
  e1_acc            accuracy per model x condition with CI
  e1_pairs          paired differences between models (Qwen3 scale, Gemma vs MamayLM, Lapa) per condition
  e1_rand_reading   what RAND (random words instead of the idiom) is read as: gold is "none", but how often does
                    the model still pick the idiom's meaning ("same")? An upper bound on guessing from context/options
  e1_position       accuracy by the position of the gold option (A-E); "none" is always F, so it is left out
  e1_orig_lit_pair  the 276 idioms that have both ORIG and LIT_CONTEXT: correct in both / one / neither
  e1_orig_errors    what wrong ORIG answers are (share of each option kind among errors)
  e1_partial        how PARTIAL is read: same / literal / other
  e1_orig_source    ORIG accuracy by sentence source
E2:
  e2_partial_vs_syn surprisal of the 3 tokens after the span (and of the span): PARTIAL - SYN_LIT, paired by idiom
E3 (right context = tokens after the span: identical in all variants of an item, so shared span tokens cannot
    inflate the similarity):
  e3_right          share of idioms where variant A is closer to ORIG than variant B, mean over the middle band of
                    layers (relative depth 0.3-0.7); contrasts SYN_LIT vs ANT_LIT and SYN_LIT vs PARTIAL
  e3_right_layers   the same share per layer (for plots)
E1 control set (questions_ctrl.py -> e1_ctrl.jsonl; models that have it):
  ctrl_acc          accuracy per model x mode x condition: "shift0" (v1 order), "mean" (over the 6 cyclic shifts of
                    the options) and "debiased" (option-kind probabilities averaged over the shifts, then argmax)
  ctrl_chosen       what is chosen (same / none / literal, mean over shifts): "same" on NEUTRAL_RAND and with the
                    options only = how often the idiom's meaning is picked without the idiom / without the sentence
  ctrl_gap          paired by idiom: accuracy - the same option picked without the idiom (NEUTRAL - NEUTRAL_RAND)
                    or without the sentence (ORIG / NEUTRAL - options only); the part of accuracy not explained by
                    guessing from the options and the context
  ctrl_position     accuracy by the position (A-F) of the gold option over all shifts ("none" moves too)
Steering (steer.py -> steer_dev.jsonl / steer_test.jsonl; models that have them):
  steer_check       does the direction carry over into the E1 prompt? At alpha = 0 the span state's projection on
                    the direction, ORIG vs LIT_CONTEXT of the same dev idiom: d' and share ORIG > LIT, per layer,
                    next to the same on the raw sentences (directions.py)
  steer_curve       test idioms, per alpha and direction (mean / random): accuracy per condition, share of literal
                    and of idiom-meaning answers, mass, and the paired metric (correct in both ORIG and LIT_CONTEXT)
  steer_effect      chosen alpha (on dev) minus alpha = 0, paired by idiom, 95% CI; the random direction at the
                    same alpha; and, for comparison, MamayLM-4B - Gemma3-4B on the same idioms (e1.jsonl)
Human baseline (labeling.py t1_human -> data/labels/t1_human/results.csv), if labeled:
  human_vs_models   accuracy on the same 140 v1 questions (70 ORIG + 70 NEUTRAL): participants and every model
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# same default as common.RESULTS, without importing common (it pulls in torch, not needed here)
RESULTS = Path(os.environ.get("IDIOM_RESULTS", Path(__file__).resolve().parent.parent / "data" / "results" / "gpu"))
OUT = RESULTS / "summary" / "stats"
LABELS = Path(os.environ.get("IDIOM_LABELS", Path(__file__).resolve().parent.parent / "data" / "labels"))
KINDS = ["same", "opposite", "literal", "near", "other", "none"]
B = 10_000
SEED = 42
BAND = (0.3, 0.7)                     # middle layers, relative depth
PAIRS = [("mamaylm-4b", "gemma3-4b"), ("mamaylm-12b", "gemma3-12b"), ("lapa-12b", "gemma3-12b"),
         ("lapa-12b", "mamaylm-12b"), ("qwen3-1.7b", "qwen3-0.6b"), ("qwen3-4b", "qwen3-1.7b"),
         ("qwen3-8b", "qwen3-4b"), ("qwen3-14b", "qwen3-8b"), ("qwen3-32b", "qwen3-14b")]
PAIR_CONDS = ["ORIG", "NEUTRAL", "SYN_IDIOM", "LIT_CONTEXT", "SYN_LIT"]
E3_CONTRASTS = [("SYN_LIT", "ANT_LIT"), ("SYN_LIT", "PARTIAL"), ("SYN_LIT", "RAND")]
TEXT: list[str] = []


# ---------------------------------------------------------------- bootstrap
def _idx(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, n, size=(B, n))


def boot_mean(v) -> tuple[float, float, float, int]:
    """Mean of per-idiom values and its 95% percentile CI."""
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    m = v[_idx(len(v))].mean(axis=1)
    return v.mean(), *np.percentile(m, [2.5, 97.5]), len(v)


def boot_ratio(num, den) -> tuple[float, float, float, int]:
    """sum(num) / sum(den) over idioms, resampling idioms (for shares among a subset, e.g. among errors)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return np.nan, np.nan, np.nan, 0
    i = _idx(len(num))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num[i].sum(1) / den[i].sum(1)
    return num.sum() / den.sum(), *np.nanpercentile(r, [2.5, 97.5]), int(den.sum())


def row(est, **keys) -> dict:
    v, lo, hi, n = est
    return {**keys, "value": v, "lo": lo, "hi": hi, "n": n}


def pct(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df[["value", "lo", "hi"]] *= 100
    return df


def save(df: pd.DataFrame, name: str, title: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    TEXT.append(f"\n=== {name}: {title}\n{df.round(3).to_string(index=False)}")
    print(TEXT[-1])


def order_models(names) -> list[str]:
    def key(n):
        size = "".join(c for c in n.split("-")[-1] if c.isdigit() or c == ".")
        return (n.split("-")[0], float(size) if size else 0.0)
    return sorted(names, key=key)


def models() -> list[Path]:
    return [RESULTS / m for m in order_models(p.name for p in RESULTS.iterdir()
                                              if p.is_dir() and (p / "e1.jsonl").exists())]


# ---------------------------------------------------------------- E1
def load_t1() -> pd.DataFrame:
    frames = [pd.DataFrame(map(json.loads, open(d / "e1.jsonl", encoding="utf-8"))).assign(model=d.name)
              for d in models()]
    a = pd.concat(frames, ignore_index=True)
    t1 = a[a.task == "T1"].copy()
    t1["correct"] = t1.correct.astype(float)                # None for PARTIAL (no gold)
    return t1


def wide(t1: pd.DataFrame, cond: str, col: str = "correct") -> pd.DataFrame:
    """idiom x model table of one condition."""
    return t1[t1.condition == cond].pivot_table(index="idiom_id", columns="model", values=col, aggfunc="mean")


def e1_acc(t1: pd.DataFrame) -> None:
    rows = []
    graded = t1[t1.gold.notna()]
    for (m, c), g in graded.groupby(["model", "condition"]):
        rows.append(row(boot_mean(g.groupby("idiom_id").correct.mean()), model=m, condition=c))
    df = pct(pd.DataFrame(rows))
    df["model"] = pd.Categorical(df.model, order_models(df.model.unique()))
    save(df.sort_values(["condition", "model"]), "e1_acc", "T1 accuracy, %, 95% CI over idioms")


def e1_pairs(t1: pd.DataFrame) -> None:
    rows = []
    for cond in PAIR_CONDS:
        w = wide(t1, cond)
        for a, b in PAIRS:
            if {a, b} <= set(w):
                d = (w[a] - w[b]).dropna()
                rows.append(row(boot_mean(d), pair=f"{a} - {b}", condition=cond))
    df = pct(pd.DataFrame(rows))
    if not df.empty:
        df["ci_excludes_0"] = ((df.lo > 0) | (df.hi < 0)) if len(df) else []
    save(df, "e1_pairs", "paired accuracy difference, p.p., 95% CI over idioms")


def e1_rand_reading(t1: pd.DataFrame) -> None:
    rows = []
    r = t1[t1.condition == "RAND"]
    for m, g in r.groupby("model"):
        for kind in ("same", "none", "literal"):
            rows.append(row(boot_mean((g.chosen_kind == kind).astype(float)), model=m, chose=kind))
    df = pct(pd.DataFrame(rows)).pivot(index="model", columns="chose", values=["value", "lo", "hi"])
    df.columns = [f"{k}_{s}" for s, k in df.columns]
    df = df.reindex(order_models(df.index)).reset_index()
    save(df[["model"] + [f"{k}_{s}" for k in ("same", "none", "literal") for s in ("value", "lo", "hi")]],
         "e1_rand_reading", "RAND (gold = none): share of answers by option kind, %; 'same' = idiom meaning")


def e1_position(t1: pd.DataFrame) -> None:
    rows = []
    for scope, sub in (("ORIG", t1[t1.condition == "ORIG"]),
                       ("all graded, gold A-E", t1[t1.gold.isin(list("ABCDE"))])):
        for (m, gold), g in sub.groupby(["model", "gold"]):
            rows.append(row(boot_mean(g.groupby("idiom_id").correct.mean()), model=m, scope=scope, gold=gold))
    df = pct(pd.DataFrame(rows))
    tab = df.pivot_table(index=["scope", "model"], columns="gold", values="value")
    tab["spread_max_min"] = tab.max(axis=1) - tab.min(axis=1)
    tab = tab.reindex(pd.MultiIndex.from_product([["ORIG", "all graded, gold A-E"],
                                                   order_models(df.model.unique())])).dropna(how="all")
    tab.index.names = ["scope", "model"]
    # where do the answers go: share of each predicted letter on ORIG (gold uniform over A-E up to shuffling noise)
    o = t1[t1.condition == "ORIG"]
    pred = pd.crosstab(o.model, o.pred, normalize="index") * 100
    save(df, "e1_position_ci", "accuracy by gold position, %, 95% CI")
    save(tab.reset_index(), "e1_position", "accuracy by gold position, %; spread = max - min over A-E")
    save(pred.reindex(order_models(pred.index)).reset_index(), "e1_position_pred",
         "ORIG: share of predicted letters, %")


def e1_orig_lit_pair(t1: pd.DataFrame) -> None:
    o, lc = wide(t1, "ORIG"), wide(t1, "LIT_CONTEXT")
    rows = []
    for m in order_models(set(o) & set(lc)):
        both = pd.concat([o[m].rename("o"), lc[m].rename("l")], axis=1).dropna()
        cells = {"both": both.o * both.l, "orig_only": both.o * (1 - both.l),
                 "lit_only": (1 - both.o) * both.l, "neither": (1 - both.o) * (1 - both.l)}
        r = {"model": m, "n": len(both)}
        for k, v in cells.items():
            est, lo, hi, _ = boot_mean(v)
            r.update({k: est * 100, f"{k}_lo": lo * 100, f"{k}_hi": hi * 100} if k == "both" else {k: est * 100})
        r["acc_ORIG"], r["acc_LIT_CONTEXT"] = both.o.mean() * 100, both.l.mean() * 100
        rows.append(r)
    save(pd.DataFrame(rows), "e1_orig_lit_pair",
         "idioms with ORIG and LIT_CONTEXT: correct in both (with CI) / only one / neither, %")
    w_both = (o * lc).dropna(how="all")
    prow = []
    for a, b in PAIRS:
        if {a, b} <= set(w_both):
            prow.append(row(boot_mean((w_both[a] - w_both[b]).dropna()), pair=f"{a} - {b}"))
    df = pct(pd.DataFrame(prow))
    df["ci_excludes_0"] = ((df.lo > 0) | (df.hi < 0)) if len(df) else []
    save(df, "e1_orig_lit_pair_diff", "'correct in both' paired difference between models, p.p.")


def e1_orig_errors(t1: pd.DataFrame) -> None:
    o = t1[(t1.condition == "ORIG")]
    rows = []
    for m, g in o.groupby("model"):
        wrong = (g.correct == 0).astype(float).to_numpy()
        r = {"model": m, "n_wrong": int(wrong.sum()), "acc": g.correct.mean() * 100}
        for kind in ("literal", "near", "opposite", "other", "none"):
            est, lo, hi, _ = boot_ratio(((g.chosen_kind == kind) & (g.correct == 0)).astype(float), wrong)
            r[kind] = est * 100
            if kind == "literal":
                r["literal_lo"], r["literal_hi"] = lo * 100, hi * 100
        r["literal_of_all_answers"] = ((g.chosen_kind == "literal").mean()) * 100
        rows.append(r)
    df = pd.DataFrame(rows)
    save(df.set_index("model").reindex(order_models(df.model)).reset_index(), "e1_orig_errors",
         "ORIG: share of option kinds among wrong answers, %")


def e1_partial(t1: pd.DataFrame) -> None:
    p = t1[t1.condition == "PARTIAL"]
    rows = []
    for m, g in p.groupby("model"):
        r = {"model": m, "n": len(g)}
        for kind, mask in (("same", g.chosen_kind == "same"), ("literal", g.chosen_kind == "literal"),
                           ("other", ~g.chosen_kind.isin(["same", "literal"]))):
            est, lo, hi, _ = boot_mean(mask.astype(float))
            r.update({kind: est * 100, f"{kind}_lo": lo * 100, f"{kind}_hi": hi * 100})
        rows.append(r)
    df = pd.DataFrame(rows)
    save(df.set_index("model").reindex(order_models(df.model)).reset_index(), "e1_partial",
         "PARTIAL read as: same (figurative) / literal / other, %, 95% CI")


def e1_orig_source(t1: pd.DataFrame) -> None:
    o = t1[t1.condition == "ORIG"]
    rows = [row(boot_mean(g.correct), model=m, source=s) for (m, s), g in o.groupby(["model", "source"])]
    save(pct(pd.DataFrame(rows)), "e1_orig_source", "ORIG accuracy by sentence source, %")


# ---------------------------------------------------------------- E2 / E3
def load_probe(d: Path) -> pd.DataFrame | None:
    files = sorted((d / "lm_probe").glob("shard_*.parquet"))
    return pd.concat(map(pd.read_parquet, files), ignore_index=True) if files else None


def e2_rows(df: pd.DataFrame, m: str) -> list[dict]:
    rows = []
    for col in ("post_surprisal_mean", "span_surprisal_mean"):
        w = df.pivot_table(index="idiom_id", columns="condition", values=col, aggfunc="mean")
        for other in ("SYN_LIT", "SYN_LIT_MATCHED"):
            if {"PARTIAL", other} <= set(w):
                d = (w["PARTIAL"] - w[other]).dropna()
                rows.append(row(boot_mean(d), model=m, measure=col, contrast=f"PARTIAL - {other}"))
    return rows


def e3_rows(df: pd.DataFrame, m: str) -> tuple[list[dict], list[dict]]:
    col = "cos_right_vs_ORIG"
    s = df.dropna(subset=[col])
    s = s[s[col].map(lambda v: v is not None and len(v) > 0)]
    n_layers = len(s.iloc[0][col]) - 1
    depth = np.arange(n_layers + 1) / n_layers
    band = (depth >= BAND[0]) & (depth <= BAND[1])
    vec = {c: g.set_index("idiom_id")[col] for c, g in s.groupby("condition")}
    summ, per_layer = [], []
    for a, b in E3_CONTRASTS:
        if a not in vec or b not in vec:
            continue
        ids = vec[a].index.intersection(vec[b].index)
        A = np.stack(vec[a].loc[ids].to_numpy()).astype(float)
        Bm = np.stack(vec[b].loc[ids].to_numpy()).astype(float)
        ok = ~(np.isnan(A).any(1) | np.isnan(Bm).any(1))     # idiom at the end of the sentence: no right context
        A, Bm = A[ok], Bm[ok]
        win = (A > Bm) + 0.5 * (A == Bm)                     # ties (cosine saturated at 1.0 in fp) count half
        ties = float((A == Bm)[:, band].mean())
        band_win = (A[:, band].mean(1) > Bm[:, band].mean(1)) + 0.5 * (A[:, band].mean(1) == Bm[:, band].mean(1))
        summ.append({**row(boot_mean(band_win), model=m, contrast=f"{a} closer than {b}"),
                     # layer 0 = embeddings: right-context tokens are identical, so every item is a tie there
                     "mean_share_over_band_layers": win[:, band].mean(), "max_share_rel_depth": float(depth[
                         1 + win[:, 1:].mean(0).argmax()]), "max_share": win[:, 1:].mean(0).max(),
                     "tie_share_in_band": ties,
                     "gap_cos_band": float((A[:, band] - Bm[:, band]).mean())})
        for l, v in enumerate(win.mean(0)):
            per_layer.append({"model": m, "contrast": f"{a} closer than {b}", "layer": l, "rel_depth": depth[l],
                              "share": v})
    return summ, per_layer


def e2_e3() -> None:
    e2, e3, e3l = [], [], []
    for d in models():
        df = load_probe(d)
        if df is None:
            continue
        e2 += e2_rows(df, d.name)
        s, pl = e3_rows(df, d.name)
        e3 += s
        e3l += pl
    if not e2:
        print("\n(no lm_probe/*.parquet: E2-E3 skipped)")
        return
    df = pd.DataFrame(e2)
    df["ci_excludes_0"] = ((df.lo > 0) | (df.hi < 0)) if len(df) else []
    save(df, "e2_partial_vs_syn", "surprisal difference (nats), paired by idiom; > 0 = PARTIAL more surprising")
    e3df = pct(pd.DataFrame(e3))
    for c in ("mean_share_over_band_layers", "max_share", "tie_share_in_band"):
        e3df[c] *= 100
    save(e3df, "e3_right", f"right context: share of idioms (%) where A is closer to ORIG than B, "
                           f"cosine averaged over layers at depth {BAND[0]}-{BAND[1]}")
    pd.DataFrame(e3l).to_csv(OUT / "e3_right_layers.csv", index=False)


# ---------------------------------------------------------------- E1 control set
def load_ctrl() -> pd.DataFrame | None:
    """One row per question; p_<kind> = probability of the option of that kind (kinds move with the shift)."""
    rows = []
    for d in models():
        p = d / "e1_ctrl.jsonl"
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            k = r["kinds"]
            rows.append({"model": d.name, "mode": r["mode"], "condition": r["condition"], "idiom_id": r["idiom_id"],
                         "shift": r["shift"], "gold_pos": r["gold"], "gold_kind": k.get(r["gold"]) if r["gold"] else None,
                         "correct": float(r["correct"]) if r["correct"] is not None else np.nan,
                         "chosen_kind": r["chosen_kind"],
                         **{f"p_{kd}": sum(v for l, v in r["probs"].items() if k[l] == kd) for kd in KINDS}})
    return pd.DataFrame(rows) if rows else None


def debiased(g: pd.DataFrame) -> pd.Series:
    """Per idiom: argmax over kinds of the probabilities averaged over the shifts == the gold kind."""
    m = g.groupby("idiom_id")[[f"p_{kd}" for kd in KINDS] + ["gold_kind"]].agg(
        {**{f"p_{kd}": "mean" for kd in KINDS}, "gold_kind": "first"})
    top = m[[f"p_{kd}" for kd in KINDS]].idxmax(axis=1).str[2:]
    return (top == m.gold_kind).astype(float)


def ctrl_acc(c: pd.DataFrame) -> None:
    rows = []
    for (m, mode, cond), g in c[c.gold_kind.notna()].groupby(["model", "mode", "condition"]):
        k = dict(model=m, mode=mode, condition=cond)
        rows.append(row(boot_mean(g[g["shift"] == 0].groupby("idiom_id").correct.mean()), **k, metric="shift0"))
        rows.append(row(boot_mean(g.groupby("idiom_id").correct.mean()), **k, metric="mean"))
        rows.append(row(boot_mean(debiased(g)), **k, metric="debiased"))
    save(pct(pd.DataFrame(rows)), "ctrl_acc", "T1 accuracy on the control set, %, 95% CI over idioms "
                                             "(shift0 = v1 order, mean over shifts, debiased)")


def ctrl_chosen(c: pd.DataFrame) -> None:
    rows = []
    for (m, mode, cond), g in c.groupby(["model", "mode", "condition"]):
        for kd in ["same", "none", "literal"]:
            v = g.assign(x=(g.chosen_kind == kd).astype(float)).groupby("idiom_id").x.mean()
            rows.append(row(boot_mean(v), model=m, mode=mode, condition=cond, chosen=kd))
    save(pct(pd.DataFrame(rows)), "ctrl_chosen", "share of answers of each kind, %, mean over shifts, 95% CI")


CTRL_GAPS = [  # (label, accuracy of (mode, condition), minus "same" picked in (mode, condition))
    ("NEUTRAL - NEUTRAL_RAND", ("with_sentence", "NEUTRAL"), ("with_sentence", "NEUTRAL_RAND")),
    ("NEUTRAL - options only", ("with_sentence", "NEUTRAL"), ("options_only", "NEUTRAL")),
    ("ORIG - options only", ("with_sentence", "ORIG"), ("options_only", "ORIG")),
]


def ctrl_gap(c: pd.DataFrame) -> None:
    rows = []
    for m, g in c.groupby("model"):
        for name, (ma, ca), (mb, cb) in CTRL_GAPS:
            a = g[(g["mode"] == ma) & (g.condition == ca)].groupby("idiom_id").correct.mean()
            b = g[(g["mode"] == mb) & (g.condition == cb)]
            b = (b.chosen_kind == "same").groupby(b.idiom_id).mean()
            if len(a) and len(b):
                rows.append(row(boot_mean((a - b).dropna()), model=m, gap=name))
    df = pct(pd.DataFrame(rows))
    df["ci_excludes_0"] = ((df.lo > 0) | (df.hi < 0)) if len(df) else []
    save(df, "ctrl_gap", "accuracy minus the meaning picked without the idiom / sentence, p.p., paired, 95% CI")


def ctrl_position(c: pd.DataFrame) -> None:
    g = c[(c["mode"] == "with_sentence") & c.gold_kind.notna()]
    df = g.pivot_table(index="model", columns="gold_pos", values="correct", aggfunc="mean") * 100
    df["spread_max_min"] = df.max(axis=1) - df.min(axis=1)
    save(df.reset_index(), "ctrl_position", "accuracy (%) by position of the gold option, all graded conditions "
                                            "and shifts (each option visits every position)")


def human_vs_models(t1: pd.DataFrame) -> None:
    p = LABELS / "t1_human" / "results.csv"
    if not p.exists():
        return
    h = pd.read_csv(p)
    key = json.loads((LABELS / "t1_human" / "answer_key.json").read_text(encoding="utf-8"))
    rows = []
    for cond, g in h.groupby("condition"):                       # participants pooled: mean per question first
        rows.append(row(boot_mean(g.groupby("id").correct.mean()), who=f"human (n={g.who.nunique()})",
                        condition=cond))
        for who, gw in g.groupby("who"):
            rows.append(row(boot_mean(gw.set_index("id").correct.astype(float)), who=f"  {who}", condition=cond))
    sub = t1[t1.qid.isin(key)]
    for (m, cond), g in sub.groupby(["model", "condition"]):
        rows.append(row(boot_mean(g.correct), who=m, condition=cond))
    df = pct(pd.DataFrame(rows))
    save(df.sort_values(["condition"], kind="stable"), "human_vs_models",
         "accuracy on the 140 human-baseline questions, %, 95% CI over questions")


# ---------------------------------------------------------------- steering
def load_steer(phase: str) -> pd.DataFrame | None:
    frames = [pd.read_json(d / f"steer_{phase}.jsonl", lines=True).assign(model=d.name)
              for d in models() if (d / f"steer_{phase}.jsonl").exists()]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["correct"] = df.correct.astype(float)
    return df


def both_correct(g: pd.DataFrame) -> pd.Series:
    """Per idiom: 1 if correct in both ORIG and LIT_CONTEXT (idioms with both only)."""
    w = g[g.condition.isin(["ORIG", "LIT_CONTEXT"])].pivot_table(index="idiom_id", columns="condition",
                                                                 values="correct", aggfunc="mean")
    w = w.dropna() if {"ORIG", "LIT_CONTEXT"} <= set(w) else w.iloc[0:0]
    return (w == 1).all(axis=1).astype(float) if len(w) else pd.Series(dtype=float)


def steer_check(dev: pd.DataFrame) -> None:
    rows = []
    for (m, layer), g in dev[dev.alpha == 0].groupby(["model", "layer"]):
        w = g.pivot_table(index="idiom_id", columns="condition", values="proj", aggfunc="mean")
        if not {"ORIG", "LIT_CONTEXT"} <= set(w):
            continue
        d = (w.ORIG - w.LIT_CONTEXT).dropna()
        raw = pd.read_csv(OUT.parent / "steer" / f"{m}_layers.csv").set_index("layer")
        rows.append({"model": m, "layer": layer, "idioms": len(d), "prompt_dprime": d.mean() / d.std(ddof=1),
                     "prompt_share_orig_gt_lit": (d > 0).mean(), "raw_dprime_dev": raw.dprime_dev[layer],
                     "raw_share_dev": raw.acc_dev[layer]})
    if rows:
        save(pd.DataFrame(rows), "steer_check", "direction inside the E1 prompt (alpha = 0, dev idioms) vs raw sentences")


def steer_curve(test: pd.DataFrame) -> None:
    rows = []
    for (m, pos, direction, alpha), g in test.groupby(["model", "positions", "direction", "alpha"]):
        k = dict(model=m, positions=pos, direction=direction, alpha=alpha)
        for cond, gc in g.groupby("condition"):
            if gc.gold.notna().any():
                rows.append(row(boot_mean(gc.groupby("idiom_id").correct.mean()), **k, condition=cond, metric="acc"))
            for kd in ["literal", "same"]:
                rows.append(row(boot_mean((gc.chosen_kind == kd).astype(float).groupby(gc.idiom_id).mean()),
                                **k, condition=cond, metric=f"chose_{kd}"))
        rows.append(row(boot_mean(both_correct(g)), **k, condition="ORIG+LIT_CONTEXT", metric="both_correct"))
        mass = g.groupby("idiom_id").mass.mean()
        rows.append(row(boot_mean(mass), **k, condition="all", metric="mass"))
    df = pd.DataFrame(rows)
    pc = df.metric != "mass"
    df.loc[pc, ["value", "lo", "hi"]] *= 100
    save(df, "steer_curve", "steering on test idioms: %, 95% CI over idioms (mass: probability, not %)")


def steer_effect(test: pd.DataFrame, t1: pd.DataFrame) -> None:
    cfg = json.loads((OUT.parent / "steer" / "steer_config.json").read_text())
    rows = []
    for m, g in test.groupby("model"):
        alpha = cfg.get(m, {}).get("chosen_alpha")
        if alpha is None:
            continue
        base = g[(g.direction == "mean") & (g.alpha == 0)]
        for direction in ["mean", "random"]:
            st = g[(g.direction == direction) & (g.alpha == alpha)]
            if st.empty:
                continue
            k = dict(model=m, positions=cfg[m].get("chosen_positions"), alpha=alpha, direction=direction)
            for cond in ["ORIG", "NEUTRAL", "LIT_CONTEXT", "SYN_LIT", "RAND"]:
                a = st[st.condition == cond].groupby("idiom_id").correct.mean()
                b = base[base.condition == cond].groupby("idiom_id").correct.mean()
                rows.append(row(boot_mean((a - b).dropna()), **k, metric=f"acc {cond}"))
            o_a, o_b = (x[x.condition == "ORIG"] for x in (st, base))
            lit = lambda x: (x.chosen_kind == "literal").astype(float).groupby(x.idiom_id).mean()  # noqa: E731
            rows.append(row(boot_mean((lit(o_a) - lit(o_b)).dropna()), **k, metric="chose literal on ORIG"))
            rows.append(row(boot_mean((both_correct(st) - both_correct(base)).dropna()), **k,
                            metric="both correct ORIG+LIT_CONTEXT"))
        if m == "gemma3-4b":                     # the general Ukrainian adaptation, on the same test idioms
            ids = set(base.idiom_id)
            for cond in ["ORIG", "NEUTRAL"]:
                w = wide(t1[t1.idiom_id.isin(ids)], cond)
                if {"mamaylm-4b", "gemma3-4b"} <= set(w):
                    rows.append(row(boot_mean((w["mamaylm-4b"] - w["gemma3-4b"]).dropna()), model=m, alpha=np.nan,
                                    direction="MamayLM-4B - Gemma3-4B (e1)", metric=f"acc {cond}"))
    if rows:
        df = pct(pd.DataFrame(rows))
        df["ci_excludes_0"] = ((df.lo > 0) | (df.hi < 0)) if len(df) else []
        save(df, "steer_effect", "chosen alpha minus alpha = 0, p.p., paired by idiom, 95% CI (test idioms)")


def hint_effect(t1: pd.DataFrame) -> None:
    """Prompt hint (behavioral.py --set hint) minus the plain prompt (e1.jsonl), same questions, paired by idiom, on the
    idioms outside the steering dev split (as steer_effect), so the two interventions can be set side by side."""
    split = OUT.parent / "steer" / "split.json"
    dev = set(json.loads(split.read_text())["dev"]) if split.exists() else set()
    rows = []
    for d in models():
        f = d / "e1_hint.jsonl"
        if not f.exists():
            continue
        h = pd.read_json(f, lines=True)
        h["qid"] = h.qid.str.removesuffix("|hint")
        h["correct"] = h.correct.astype(float)
        b = t1[(t1.model == d.name) & t1.qid.isin(set(h.qid))]
        h, b = (x[~x.idiom_id.isin(dev)] for x in (h, b))
        k = dict(model=d.name)
        for cond in ["ORIG", "NEUTRAL", "LIT_CONTEXT", "SYN_LIT", "RAND"]:
            a = h[h.condition == cond].groupby("idiom_id").correct.mean()
            c = b[b.condition == cond].groupby("idiom_id").correct.mean()
            rows.append(row(boot_mean((a - c).dropna()), **k, metric=f"acc {cond}", base=c.mean() * 100))
        lit = lambda x: (x.chosen_kind == "literal").astype(float).groupby(x.idiom_id).mean()  # noqa: E731
        o_h, o_b = (x[x.condition == "ORIG"] for x in (h, b))
        rows.append(row(boot_mean((lit(o_h) - lit(o_b)).dropna()), **k, metric="chose literal on ORIG",
                        base=lit(o_b).mean() * 100))
        rows.append(row(boot_mean((both_correct(h) - both_correct(b)).dropna()), **k,
                        metric="both correct ORIG+LIT_CONTEXT", base=both_correct(b).mean() * 100))
    if rows:
        df = pct(pd.DataFrame(rows))
        df["ci_excludes_0"] = ((df.lo > 0) | (df.hi < 0)) if len(df) else []
        save(df, "hint_effect", "prompt hint minus plain prompt, p.p., paired by idiom, 95% CI (idioms outside the "
                                "steering dev split); base = plain-prompt level, %")


if __name__ == "__main__":
    t1 = load_t1()
    for f in (e1_acc, e1_pairs, e1_rand_reading, e1_position, e1_orig_lit_pair, e1_orig_errors, e1_partial,
              e1_orig_source, human_vs_models):
        f(t1)
    ctrl = load_ctrl()
    if ctrl is not None:
        for f in (ctrl_acc, ctrl_chosen, ctrl_gap, ctrl_position):
            f(ctrl)
    dev, test = load_steer("dev"), load_steer("test")
    if dev is not None:
        steer_check(dev)
    if test is not None:
        steer_curve(test)
        steer_effect(test, t1)
    hint_effect(t1)
    e2_e3()
    (OUT / "stats.txt").write_text("\n".join(TEXT), encoding="utf-8")
    print(f"\n-> {OUT}")
