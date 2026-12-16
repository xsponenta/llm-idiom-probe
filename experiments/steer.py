"""Steering without fine-tuning: add the "figurative - literal" direction (directions.py) to the hidden states of
the [[marked]] span tokens while the model answers E1-T1. Weights do not change.

    python experiments/steer.py --models gemma3-4b qwen3-4b --phase dev     # dev idioms: every picked layer x alpha
    python experiments/steer.py --models gemma3-4b qwen3-4b --phase test    # test idioms: chosen layer, all alphas,
                                                                            # + a random direction of the same length
    python experiments/steer.py --models qwen3-0.6b --phase dev --limit-items 3      # CPU smoke test
    python experiments/steer.py --models gemma3-4b --phase dev --shard 2/8   # one of 8 parts (run_parallel.py)
    python experiments/steer.py --models gemma3-4b --phase choose            # only the choice on dev -> steer_config

Needs data/results/gpu/<model>/steer/directions.npz and summary/steer/{split.json, steer_config.json}
(python experiments/directions.py --models <model> --skip-probe; downloads the activations from HF if missing).

Shift: at hidden-state layer l (= output of decoder block l-1; 0 = embeddings), the tokens get alpha * d_l(i), where
d_l(i) is the mean span(ORIG) - span(LIT_CONTEXT) difference computed without idiom i. Two position modes:
  span       the span tokens only (as in the plan). By the middle layers the span has already been read into the
             later tokens, so this alone barely moves the answer (CPU test on Qwen3-0.6B: alpha = 64 and 1000 give
             the same answers; the blocks normalise their input, the shift saturates).
  from_span  the span and every token after it, incl. the answer position (as steering vectors usually are added).
             Moves the answer, but so can any vector: the random-direction control is what tells them apart.
alpha = 1 moves the mean span state by one average "figurative - literal" difference; alpha < 0 towards literal.
The size relative to the state norm is in steer_config.json (d_over_norm), so alpha also reads as
alpha * d_over_norm of the typical state norm.

Questions: the v1 E1-T1 questions (same options and order as e1.jsonl) of ORIG, NEUTRAL, LIT_CONTEXT, SYN_LIT, RAND.
Idioms: dev = the 20% dev idioms of split.json; test = every other idiom (all 824 have ORIG/NEUTRAL/SYN_LIT/RAND,
the 221 test idioms of the split also LIT_CONTEXT).
  dev:  every picked layer x position mode x ALPHAS -> steer_dev.jsonl. At alpha = 0 the projection of the span state on the
        direction is recorded (proj): does the direction separate ORIG from LIT_CONTEXT inside the prompt too?
  choose: pick the layer, position mode and alpha on dev (choose()) and write them to steer_config.json.
  test: the layer, position mode and alpha chosen on dev (steer_config.json; chosen here if missing), every alpha of ALPHAS with the mean direction, and
        RANDOM_ALPHAS with a random direction of the same length (should do nothing) -> steer_test.jsonl.
Resumes by (qid, layer, alpha, direction, positions).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from behavioral import BOLD, METHOD, PREFIX, T1_PROMPT, ids_of, left_pad
from common import (LETTERS, RESULTS, SEED, answer_token_ids, chat_prompt, device, free, in_shard, limit_items,
                    load_full, load_model, out_dir, parse_shard, questions, resolve, shard_path, span_token_positions)

STEER = RESULTS / "summary" / "steer"
CONDS = ["ORIG", "NEUTRAL", "LIT_CONTEXT", "SYN_LIT", "RAND"]
ALPHAS = [-8, -4, -2, -1, 0, 1, 2, 4, 8]
RANDOM_ALPHAS = [-8, -2, 2, 8]
POSITIONS = ["span", "from_span"]
SYN_LIT_DROP, MASS_DROP = 0.05, 0.05          # choose(): allowed drop of SYN_LIT accuracy and of mass vs alpha = 0


# ---------------------------------------------------------------- directions
class Directions:
    def __init__(self, model: str):
        z = np.load(RESULTS / model / "steer" / "directions.npz")
        self.layers = [int(x) for x in z["layers"]]
        self.row = {i: k for k, i in enumerate(z["idioms"])}
        self.loo, self.full = z["loo"], z["full"]                     # [n, k, D], [k, D]
        rng = np.random.default_rng(SEED)
        r = rng.standard_normal(self.full.shape)
        self.random = r / np.linalg.norm(r, axis=-1, keepdims=True) * np.linalg.norm(self.full, axis=-1, keepdims=True)

    def vec(self, idiom_id: str, layer: int, kind: str) -> np.ndarray:
        k = self.layers.index(layer)
        if kind == "random":
            return self.random[k]
        i = self.row.get(idiom_id)
        return self.full[k] if i is None else self.loo[i, k]          # idioms outside the 276: the full direction


def decoder_layers(model) -> torch.nn.ModuleList:
    """The list of decoder blocks of the (text) model, whatever the wrapper (Gemma3 multimodal, Qwen3, ...)."""
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    found = [(n, m) for n, m in model.named_modules()
             if isinstance(m, torch.nn.ModuleList) and n.endswith("layers") and len(m) == cfg.num_hidden_layers]
    found.sort(key=lambda nm: ("language_model" not in nm[0], len(nm[0])))
    return found[0][1]


# ---------------------------------------------------------------- prompts
def render(tok, q: dict) -> tuple[str, tuple[int, int]]:
    opts = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    text = chat_prompt(tok, T1_PROMPT.format(sentence=q["sentence"], options=opts)) + PREFIX
    s = text.index(q["sentence"])                    # not the first "[[": the instruction itself says "[[ ]]"
    return text, (s + q["sentence"].index("[[") + 2, s + q["sentence"].index("]]"))


def encode(tok, q: dict) -> tuple[list[int], list[int]]:
    """Prompt ids (as behavioral.py) and the positions of the span tokens."""
    text, (a, b) = render(tok, q)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert enc.input_ids == ids_of(tok, text)
    return enc.input_ids, span_token_positions([tuple(o) for o in enc.offset_mapping], a, b)


@torch.no_grad()
def steered_logprobs(tok, model, blocks, qs: list[dict], cand: dict, dirs: Directions, layer: int,
                     alpha: float, kind: str, positions: str = "span") -> tuple[list[dict], list[float | None]]:
    """behavioral.letter_logprobs with alpha * direction added to the span tokens after block layer-1.
    Also returns the projection of the unshifted mean span state on the unit direction (per question)."""
    dev = device(model)
    enc = [encode(tok, q) for q in qs]
    bold = ids_of(tok, BOLD)
    nb = len(bold)
    seqs = [e[0] + bold for e in enc]                        # one pass: see behavioral.letter_logprobs
    n = max(map(len, seqs))
    D = dirs.full.shape[-1]
    vecs = torch.tensor(np.stack([dirs.vec(q["idiom_id"], layer, kind) for q in qs]), dtype=torch.float32)
    units = vecs / vecs.norm(dim=-1, keepdim=True)
    span_mask = torch.zeros(len(seqs), n)                      # the span tokens (for the projection)
    for r in range(len(seqs)):
        pad = n - len(seqs[r])
        for p in enc[r][1]:
            span_mask[r, pad + p] = 1.0
    # where the shift goes: the span only, or the span and every token after it (incl. the answer position)
    mask = span_mask if positions == "span" else (span_mask.cumsum(1) > 0).float()
    proj = [None] * len(qs)

    def hook(_module, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        sm = span_mask.to(h.device, torch.float32)
        span_mean = (h.float() * sm[:, :, None]).sum(1) / sm.sum(1, keepdim=True)
        m = mask.to(h.device, h.dtype)
        for k, v in enumerate((span_mean * units.to(h.device)).sum(-1).tolist()):
            proj[k] = v
        if alpha:
            h = h + alpha * m[:, :, None] * vecs.to(h.device, h.dtype)[:, None, :]
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    handle = blocks[layer - 1].register_forward_hook(hook)
    try:
        logits = model(**left_pad(tok, seqs, dev)).logits[:, -(nb + 1):, :].float()
    finally:
        handle.remove()
    assert D == vecs.shape[-1]
    logp = torch.log_softmax(logits, dim=-1)
    out = []
    for k, q in enumerate(qs):
        lb = logp[k]
        lp = lb[0]                                                # after the prompt (causal: same as prompt alone)
        p_bold = sum(lb[t, bold[t]] for t in range(nb))
        out.append({a: torch.logaddexp(torch.logsumexp(lp[cand[a]], 0),
                                       p_bold + torch.logsumexp(lb[-1][cand[a]], 0)).item() for a in q["options"]})
    return out, proj


def finish(q: dict, per: dict) -> dict:
    """Same fields as behavioral.score()."""
    vals = torch.tensor(list(per.values()))
    mass = float(torch.exp(vals).sum())
    z = torch.logsumexp(vals, 0).item()
    probs = {a: round(float(np.exp(v - z)), 4) for a, v in per.items()}
    pred = max(probs, key=probs.get)
    return {"method": METHOD, "qid": q["qid"], "task": "T1", "condition": q["condition"], "item_id": q["item_id"],
            "idiom_id": q["idiom_id"], "source": q["source"], "gold": q["gold"], "pred": pred,
            "correct": None if q["gold"] is None else pred == q["gold"], "chosen_kind": q["kinds"].get(pred),
            "probs": probs, "mass": round(mass, 4)}


# ---------------------------------------------------------------- choice on dev
def choose(model: str) -> tuple[int, str, float]:
    """Layer, positions and alpha != 0 with the best paired metric (correct in both ORIG and LIT_CONTEXT) on dev
    idioms, keeping SYN_LIT accuracy and mass within SYN_LIT_DROP / MASS_DROP of alpha = 0; ties: smaller |alpha|.
    One alpha for all sentences: in real use we do not know whether a sentence is figurative."""
    import pandas as pd
    df = pd.read_json(out_dir(model) / "steer_dev.jsonl", lines=True)

    def summary(g):
        w = g[g.condition.isin(["ORIG", "LIT_CONTEXT"])].pivot_table(index="idiom_id", columns="condition",
                                                                     values="correct", aggfunc="mean")
        return float((w.dropna() == 1).all(axis=1).mean()), g[g.condition == "SYN_LIT"].correct.mean(), g.mass.mean()

    best = None
    for layer, g in df.groupby("layer"):
        base = summary(g[g.alpha == 0])
        for (positions, alpha), ga in g[g.alpha != 0].groupby(["positions", "alpha"]):
            both, syn, mass = summary(ga)
            print(f"  dev layer {layer} {positions:9} alpha {alpha:+g}: both {both:.1%} (base {base[0]:.1%}), "
                  f"SYN_LIT {syn:.1%}, mass {mass:.3f}")
            if syn < base[1] - SYN_LIT_DROP or mass < base[2] - MASS_DROP:
                continue
            key = (both, -abs(alpha))
            if best is None or key > best[0]:
                best = (key, int(layer), positions, float(alpha))
    if best is None:
        raise SystemExit(f"[steer] {model}: no alpha keeps SYN_LIT and mass on dev")
    print(f"[steer] {model}: chosen on dev: layer {best[1]}, {best[2]}, alpha {best[3]} (both correct {best[0][0]:.1%})")
    return best[1], best[2], best[3]


def save_choice(model: str) -> None:
    """choose() -> steer_config.json. Once per model, not per shard; the lock keeps two models choosing at the
    same time from overwriting each other's entry."""
    import fcntl
    layer, pos, alpha = choose(model)
    cfg_path = STEER / "steer_config.json"
    with open(STEER / ".steer_config.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg = json.loads(cfg_path.read_text())
        cfg[model].update(chosen_layer=layer, chosen_positions=pos, chosen_alpha=alpha)
        tmp = cfg_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=1))
        tmp.replace(cfg_path)


# ---------------------------------------------------------------- run
def jobs_for(phase: str, model: str, dirs: Directions) -> list[tuple[int, float, str, str]]:
    """(layer, alpha, direction, positions). alpha = 0 is the same for both position modes: run once per layer."""
    if phase == "dev":
        return [(layer, a, "mean", pos) for layer in dirs.layers for pos in POSITIONS for a in ALPHAS
                if a != 0 or pos == POSITIONS[0]]
    cfg = json.loads((STEER / "steer_config.json").read_text())[model]
    if "chosen_alpha" not in cfg:
        save_choice(model)
        cfg = json.loads((STEER / "steer_config.json").read_text())[model]
    layer, pos, alpha = cfg["chosen_layer"], cfg["chosen_positions"], cfg["chosen_alpha"]
    print(f"[steer] {model} test: layer {layer}, {pos}, alpha {alpha} (steer_config.json)", flush=True)
    return [(layer, a, "mean", pos) for a in ALPHAS] + \
        [(layer, a, "random", pos) for a in sorted(set(RANDOM_ALPHAS) | {alpha})]


def run_model(name: str, phase: str, qs_all: list[dict], batch: int, shard=None) -> None:
    short, hf_id = resolve(name)
    split = json.loads((STEER / "split.json").read_text())
    dev = set(split["dev"])
    qs = [q for q in qs_all if (q["idiom_id"] in dev) == (phase == "dev") and in_shard(q["item_id"], shard)]
    dirs = Directions(short)
    jobs = jobs_for(phase, short, dirs)
    merged = out_dir(short) / f"steer_{phase}.jsonl"
    path = shard_path(merged, shard)                   # a shard writes its own file; run_parallel.py merges them
    done = set()
    for f in {merged, path}:
        if not f.exists():
            continue
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["qid"], r["layer"], r["alpha"], r["direction"], r["positions"]))
    todo = [(j, q) for j in jobs for q in qs if (q["qid"], *j) not in done]
    print(f"[steer] {short} {phase}: {len(todo)} of {len(jobs) * len(qs)} to score "
          f"({len(qs)} questions x {len(jobs)} settings)", flush=True)
    if not todo:
        return
    tok, model = load_model(hf_id)
    tok.padding_side = "left"
    blocks = decoder_layers(model)
    cand = {a: answer_token_ids(tok, [a, " " + a]) for a in LETTERS}
    t0, n_done = time.time(), 0
    with open(path, "a", encoding="utf-8") as f:
        for job in jobs:
            part = sorted((q for j, q in todo if j == job), key=lambda q: len(q["sentence"]))
            i, bs = 0, batch
            while i < len(part):
                chunk = part[i:i + bs]
                try:
                    per, proj = steered_logprobs(tok, model, blocks, chunk, cand, dirs, *job)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    continue
                for q, p, pr in zip(chunk, per, proj):
                    row = finish(q, p)
                    row.update(layer=job[0], alpha=job[1], direction=job[2], positions=job[3], phase=phase,
                               proj=round(pr, 4) if job[1] == 0 else None)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                i += len(chunk)
            n_done += len(part)
            if part:
                print(f"  layer {job[0]} {job[3]} alpha {job[1]:+g} {job[2]}: {n_done}/{len(todo)}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    free(model)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--phase", choices=["dev", "choose", "test"], required=True)
    ap.add_argument("--shard", help="I/N: only the I-th of N parts of the sentences (0-based), own output file")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit-items", type=int, help="only N random sentences (quick test)")
    a = ap.parse_args()
    if a.phase == "choose":
        for m in a.models:
            save_choice(resolve(m)[0])
        raise SystemExit(0)
    full = load_full()
    qs = [q for q in questions(full) if q["task"] == "T1" and q["condition"] in CONDS]
    if a.limit_items:
        in_phase = full.idiom_id.isin(json.loads((STEER / "split.json").read_text())[a.phase])   # LIT idioms
        keep = set(limit_items(full[in_phase], a.limit_items).item_id)
        qs = [q for q in qs if q["item_id"] in keep]
    for m in a.models:
        run_model(m, a.phase, qs, a.batch, parse_shard(a.shard))
