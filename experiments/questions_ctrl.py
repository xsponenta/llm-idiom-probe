"""E1-T1 control question set: controls for guessing and for answer position (plan for the final defence, direction 1).

    python experiments/questions_ctrl.py          # build, print counts, write data/processed/e1_ctrl_questions.jsonl

Three additions to the v1 T1 questions (common.questions(), seed 42, unchanged):
  NEUTRAL_RAND   the NEUTRAL question (same options, same order) with the idiom replaced by random words (same
                 number of words), made like RAND (random lowercase words, > 2 letters, from the ORIG sentences).
                 Gold = "none".
                 Tells how often the idiom's meaning is picked when the idiom is not there: the guessing baseline
                 for NEUTRAL.
  shifts         every question of PERM_CONDS is asked with all cyclic shifts of its 6 options, "none" included,
                 so each option appears once at each position (A-F). Shift 0 is the v1 order (a check that the
                 rerun reproduces v1). Analysis averages the probabilities per option kind over the shifts.
  options only   the same option sets (of ORIG and NEUTRAL) without the sentence (mode = "options_only"):
                 how often the meaning is picked from the options alone. All shifts too.

behavioral.py --set ctrl scores these into data/results/gpu/<model>/e1_ctrl.jsonl (method v2-prefix-bold,
as e1.jsonl; "ctrl" not "v2" because e1_v1.jsonl / rerun_v2.sh already mean the scoring method).
"""
import json
import random
import re

from common import DATA_DIR, LETTERS, SEED, load_full, questions

PERM_CONDS = ["ORIG", "NEUTRAL", "NEUTRAL_RAND", "RAND", "LIT_CONTEXT", "SYN_LIT", "PARTIAL"]
OPTIONS_ONLY_CONDS = ["ORIG", "NEUTRAL"]
WORD_RE = re.compile(r"\w+(?:[-'’]\w+)*")          # as in substitutions.py


def starts_sentence(text: str, i: int) -> bool:     # as in substitutions.py
    before = text[:i].rstrip(" «\"„“'(—–-")
    return not before or before[-1] in ".!?…:"


def neutral_rand(df_full) -> dict:
    """item_id -> (replacement, marked sentence): the NEUTRAL span replaced by random words, as RAND is made."""
    orig = df_full[df_full.condition == "ORIG"]
    vocab = [w for x in orig.sentence for w in WORD_RE.findall(x) if w.isalpha() and w.islower() and len(w) > 2]
    rng = random.Random(f"{SEED}-NEUTRAL_RAND")
    out = {}
    for r in df_full[df_full.condition == "NEUTRAL"].sort_values("item_id").itertuples():
        a, b = int(r.span_start), int(r.span_end)
        span = r.sentence[a:b]
        rep = " ".join(rng.choice(vocab).lower() for _ in WORD_RE.findall(span))
        if span[:1].isupper() and starts_sentence(r.sentence, a):
            rep = rep[:1].upper() + rep[1:]
        out[r.item_id] = (rep, f"{r.sentence[:a]}[[{rep}]]{r.sentence[b:]}")
    return out


def shifted(q: dict, k: int, mode: str = "with_sentence") -> dict:
    """Question q with its options rotated by k (option at position i moves to position i - k)."""
    order = list(q["options"])                          # letters in v1 order
    rot = order[k:] + order[:k]
    gold_kind = q["kinds"].get(q["gold"]) if q["gold"] else None
    kinds = {LETTERS[i]: q["kinds"][l] for i, l in enumerate(rot)}
    if mode == "options_only":
        gold_kind = "same"                              # the option set of ORIG / NEUTRAL: the meaning is "same"
    gold = next((l for l, kd in kinds.items() if kd == gold_kind), None) if gold_kind else None
    tag = "T1O" if mode == "options_only" else "T1"
    return {**q, "qid": f"{tag}|{q['item_id']}|{q['condition']}|s{k}", "shift": k, "mode": mode, "gold": gold,
            "kinds": kinds, "options": {LETTERS[i]: q["options"][l] for i, l in enumerate(rot)}}


def build(df_full=None) -> list[dict]:
    df_full = load_full() if df_full is None else df_full
    base = [q for q in questions(df_full) if q["task"] == "T1"]
    # NEUTRAL_RAND = the NEUTRAL question (same options, same order) with the span replaced; gold = "none".
    # NEUTRAL rows flagged for grammar are already dropped by questions(), so their NEUTRAL_RAND is too.
    rand = neutral_rand(df_full)
    nr = []
    for q in base:
        if q["condition"] == "NEUTRAL":
            rep, marked = rand[q["item_id"]]
            gold = next(l for l, kd in q["kinds"].items() if kd == "none")
            nr.append({**q, "condition": "NEUTRAL_RAND", "qid": f"T1|{q['item_id']}|NEUTRAL_RAND", "gold": gold,
                       "sentence": marked, "replacement": rep, "variant_id": f"{q['item_id']}|NEUTRAL_RAND"})
    out = []
    for q in base + nr:
        if q["condition"] in PERM_CONDS:
            out += [shifted(q, k) for k in range(len(q["options"]))]
        if q["condition"] in OPTIONS_ONLY_CONDS:
            out += [shifted(q, k, "options_only") for k in range(len(q["options"]))]
    assert len({q["qid"] for q in out}) == len(out)
    return out


if __name__ == "__main__":
    from collections import Counter
    qs = build()
    print(Counter((q["mode"], q["condition"]) for q in qs))
    print("total", len(qs))
    path = DATA_DIR / "e1_ctrl_questions.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    ex = next(q for q in qs if q["condition"] == "NEUTRAL_RAND")
    print(json.dumps(ex, ensure_ascii=False, indent=1)[:1500])
    print(f"-> {path}")
