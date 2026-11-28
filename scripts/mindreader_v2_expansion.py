"""MindReader v2 expansion worker (extends the 14-model sweep worker).

One worker process mines ONE list of models sequentially on ONE GPU (the
launcher pins CUDA_VISIBLE_DEVICES). Per model: shared-cache probing of
every head (one cached forward per probe prompt yields all heads'
patterns), classification, shortlist falsification (behavioural fidelity +
zero-ablation), same-layer tier-2 groups, cross-layer composed circuits,
MODEL-WIDE functional family groups, factual-retrieval MLP neurons, and
SAE features where a pretrained release exists in sae_lens.

Calibrations (user, 2026-11-25):
- Scale-aware single-head causal gate: fidelity >= 0.85 strict; drop
  >= 0.10 (<250M params), >= 0.06 (250M-800M), >= 0.04 (>800M).
- Model-wide family grouping: all same-class heads with fidelity >= 0.90
  across the whole model ablated together, joint drop >= 0.25.
- first_token_sink is excluded from every form of grouping.
- SAE features: fidelity >= 0.85, feature ablation drop >= 0.04.

Probe suite: 70% canonical core (identical across models) + 30%
paraphrased variants regenerated per model from that model's own
verified single-token pools.

Held-out guard: gemma / llama models are refused outright - they are the
unseen benchmark set and must never be mined, EXCEPT the two exact
benchmark ids (google/gemma-2-2b, meta-llama/Llama-3.2-1B) when
MR_BENCHMARK=1, which mines them for the blind test set only.

Run:  CUDA_VISIBLE_DEVICES=0 python mindreader_sweep_worker.py model1,model2
"""

import gc
import json
import os
import subprocess
import sys
import traceback

import importlib.metadata


def _pkg_ok(name, pred):
    try:
        return pred(importlib.metadata.version(name))
    except Exception:
        return False


if not _pkg_ok("transformer_lens", lambda v: int(v.split(".")[0]) < 4):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "transformer_lens<4"])
if os.environ.get("MR_SKIP_SAE_PIN") != "1" and \
        not _pkg_ok("sae_lens", lambda v: v == "6.56.1"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "sae_lens==6.56.1"], check=False)

import random
from collections import Counter

import torch
from transformer_lens import HookedTransformer

try:
    from sae_lens import SAE
    SAE_AVAILABLE = True
except Exception:
    SAE_AVAILABLE = False

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
DEVICE = "cuda"
MIN_FIDELITY = 0.85
GROUP_MIN_FIDELITY = 0.90
MIN_GROUP_DROP = 0.25
MIN_SAE_DROP = 0.04
HELD_OUT_MARKERS = ("gemma", "llama")
# Benchmark-only exception: these two exact ids may be mined ONLY with
# MR_BENCHMARK=1, for the blind test set. Anything else matching a
# held-out marker is still refused (see the guard below and main()).
BENCH_IDS = {"google/gemma-2-2b", "meta-llama/llama-3.2-1b"}

MODELS = sys.argv[1].split(",") if len(sys.argv) > 1 else []
PASSES_ONLY = os.environ.get("MR_PASSES_ONLY") == "1"
for _m in MODELS:
    if any(h in _m.lower() for h in HELD_OUT_MARKERS) and not (
            os.environ.get("MR_BENCHMARK") == "1"
            and _m.lower() in BENCH_IDS):
        raise SystemExit(f"REFUSED: {_m} is a held-out benchmark model")


def scale_gate(n_params):
    """Scale-aware single-unit causal threshold by parameter count."""
    if n_params < 250_000_000:
        return 0.10
    if n_params <= 800_000_000:
        return 0.06
    return 0.04


def slug(model_id):
    return model_id.split("/")[-1].lower().replace(".", "_")


# --------------------------------------------------------------------------
# Pools and probe material
# --------------------------------------------------------------------------
NAME_POOL = ["John", "Mary", "Tom", "Anna", "James", "Sarah", "David",
             "Emily", "Michael", "Jessica", "Peter", "Laura", "Kevin",
             "Susan", "Robert", "Lisa", "Mark", "Julia", "Chris", "Emma"]
WORD_POOL = ["cat", "dog", "bird", "fish", "tree", "house", "river", "road",
             "book", "fire", "water", "wind", "rain", "snow", "rock", "gold",
             "silver", "green", "blue", "red", "black", "white", "night",
             "day", "sun", "moon", "star", "king", "queen", "man", "woman",
             "boy", "girl", "heart", "hand", "eye", "door", "wood", "stone"]
PARA_PLACES = ["store", "park", "market", "beach", "office", "library",
               "garden", "station"]
PARA_OBJECTS = ["bottle", "book", "bag", "box", "cup", "ball", "key",
                "letter", "apple", "watch"]
PARA_VERBS = ["gave", "handed", "passed", "offered", "brought"]
LIST_PREFIXES = ["List:", "Sequence:", "Items:", "Words:", "Series:"]

FACTS = [
    ("France", "capital", "The capital of France is", " Paris"),
    ("Japan", "capital", "The capital of Japan is", " Tokyo"),
    ("Italy", "capital", "The capital of Italy is", " Rome"),
    ("Spain", "capital", "The capital of Spain is", " Madrid"),
    ("Germany", "capital", "The capital of Germany is", " Berlin"),
    ("Canada", "capital", "The capital of Canada is", " Ottawa"),
    ("Australia", "capital", "The capital of Australia is", " Canberra"),
    ("Egypt", "capital", "The capital of Egypt is", " Cairo"),
    ("China", "capital", "The capital of China is", " Beijing"),
    ("Russia", "capital", "The capital of Russia is", " Moscow"),
    ("Jupiter", "planet", "The largest planet in our solar system is",
     " Jupiter"),
    ("Shakespeare", "author", "The author of the play Hamlet is",
     " Shakespeare"),
]
FACT_PARA = {
    "capital": ["The capital city of {s} is", "{s}'s capital is",
                "The capital of {s} is called"],
    "planet": ["The biggest planet in our solar system is",
               "The largest planet in the solar system is"],
    "author": ["The playwright who wrote Hamlet is",
               "Hamlet was written by"],
}

GENERIC_PROMPTS = [
    "The cat sat on the mat and the dog sat on the floor",
    "John went to the store to buy milk and bread for dinner",
    "The quick brown fox jumps over the lazy dog near the river",
    "She opened the book and began to read the first chapter aloud",
    "The train arrived at the station just before noon on Tuesday",
    "He played the guitar and sang a song about the sea and stars",
    "The old house on the hill had a red door and a stone wall",
    "They walked through the forest until they reached the lake",
]


# --------------------------------------------------------------------------
# Per-model context
# --------------------------------------------------------------------------
class Ctx:
    pass


def norm_token_strs(toks):
    """Normalise tokenizer surface forms across families: NeoX returns
    'Ġcat' where GPT-2 returns ' cat' (the pythia-410m Loop 2 crash)."""
    return [t.replace("Ġ", " ").replace("▁", " ") for t in toks]


def is_single_token(model, text):
    base = model.to_tokens("").shape[1]
    return model.to_tokens(text).shape[1] == base + 1


def single_token_strings(model, words, spaced=True):
    """Robust single-token check: tokenising ' '+word must yield exactly
    one token beyond the model's empty-string (BOS) baseline, whatever
    the BOS convention or surface form (the pythia Loop 2 crash came from
    assuming exactly [BOS, token]). Returns the normalised token string.
    """
    base = model.to_tokens("").shape[1]
    out = []
    for w in words:
        text = (" " if spaced else "") + w
        ids = model.to_tokens(text)
        if ids.shape[1] != base + 1:
            continue
        toks = norm_token_strs(model.to_str_tokens(text))
        out.append(toks[-1])
    return out


def load_model(model_id):
    m = _load_model_raw(model_id)
    if "gemma" in model_id.lower():
        # TL 3.9.0 bug (HookedTransformer.to_str_tokens): its gemma
        # special case unsqueezes the 1-D token tensor on axis 1,
        # producing shape [seq, 1]; the next line then calls int() on
        # each inner list and raises TypeError for ANY string input.
        # Workaround: per-token batch_decode over to_tokens, identical
        # to TL's non-gemma path. All worker call sites pass strings.
        _orig = m.to_str_tokens

        def _str_tokens(input, _orig=_orig, _m=m, **kw):
            if isinstance(input, str):
                ids = _m.to_tokens(input)[0].tolist()
                return _m.tokenizer.batch_decode(
                    [[int(i)] for i in ids],
                    clean_up_tokenization_spaces=False)
            return _orig(input, **kw)

        m.to_str_tokens = _str_tokens
        print(f"[LOAD] {model_id}: gemma to_str_tokens workaround "
              f"installed (TL 3.9.0 wrong-axis unsqueeze bug)",
              flush=True)
    return m


def _load_model_raw(model_id):
    """HookedTransformer first; for architectures its allowlist rejects
    (SmolLM2, Cerebras-GPT), fall back to TransformerBridge with
    compatibility mode (verified by diag3/diag4 probes: cfg, to_tokens,
    run_with_cache hook keys and run_with_hooks all match the surface
    this worker uses)."""
    try:
        if os.environ.get("MR_FP16_NOPROC") == "1":
            # Wave 2 big models (Qwen2.5-3B, pythia-2.8b, bloom-1b1):
            # fp32 weights do not fit a T4 with cache headroom. fp16 +
            # no_processing is the gemma-proven route (processing is
            # an output-preserving reparameterisation).
            print(f"[LOAD] {model_id}: fp16 no_processing "
                  f"(MR_FP16_NOPROC=1)", flush=True)
            return HookedTransformer.from_pretrained_no_processing(
                model_id, device=DEVICE, torch_dtype=torch.float16)
        if "gemma" in model_id.lower():
            # 3.2B counted params: fp32 weights alone are ~12.8 GB and
            # OOM a T4 in run_with_cache. fp16 halves that (~6.4 GB).
            # Processing in reduced precision OOMs Kaggle host RAM
            # (exit 137, three times) -- TL itself advises
            # from_pretrained_no_processing for reduced precision.
            # Processing is an output-preserving reparameterisation,
            # so patterns / hook_z ablation drops are unaffected.
            return HookedTransformer.from_pretrained_no_processing(
                model_id, device=DEVICE, torch_dtype=torch.float16)
        return HookedTransformer.from_pretrained(model_id, device=DEVICE)
    except Exception as e:
        print(f"[LOAD] HookedTransformer rejected {model_id} "
              f"({type(e).__name__}); trying TransformerBridge",
              flush=True)
    from transformer_lens.model_bridge import TransformerBridge
    m = TransformerBridge.boot_transformers(model_id, device=DEVICE)
    if os.environ.get("MR_BRIDGE_NO_COMPAT") == "1":
        # Route B (diag5-verified for SmolLM2-1.7B): compatibility
        # mode's weight folding OOMs on a T4 for this model; without it
        # the bridge still exposes post-softmax hook_pattern (rows sum
        # to 1.0) and causally wired hook_z ablation.
        print(f"[LOAD] {model_id} booted via TransformerBridge "
              f"(NO compatibility mode, MR_BRIDGE_NO_COMPAT=1)",
              flush=True)
        return m
    m.enable_compatibility_mode()
    print(f"[LOAD] {model_id} booted via TransformerBridge "
          f"(compatibility mode)", flush=True)
    return m


def build_ctx(model_id):
    M = Ctx()
    M.model_id = model_id
    M.slug = slug(model_id)
    print(f"\n=== MODEL {model_id} (slug {M.slug}) ===", flush=True)
    M.model = load_model(model_id)
    M.n_layers = M.model.cfg.n_layers
    M.n_heads = M.model.cfg.n_heads
    M.n_params = sum(p.numel() for p in M.model.parameters())
    M.gate = scale_gate(M.n_params)
    print(f"[CTX] layers={M.n_layers} heads={M.n_heads} "
          f"params={M.n_params/1e6:.0f}M single_gate={M.gate}", flush=True)
    name_strs = single_token_strings(M.model, NAME_POOL)
    word_strs = single_token_strings(M.model, WORD_POOL)
    M.good_names = [s.strip() for s in name_strs]
    M.good_words = [s.strip() for s in word_strs]
    M.name_strs = name_strs
    M.name_set_code = "{" + ", ".join(repr(s) for s in name_strs) + "}"
    assert len(M.good_names) >= 8 and len(M.good_words) >= 8, \
        f"pools too small: {len(M.good_names)} names {len(M.good_words)} words"
    if M.model.to_tokens("").shape[1] == 0:
        M.bos_str = ""  # BOS-less tokenizer (NeoX): nothing to filter
    else:
        M.bos_str = norm_token_strs(M.model.to_str_tokens("x"))[0]
    M.facts = []
    for subj, rel, prompt, ans in FACTS:
        if len(M.model.to_str_tokens(prompt + ans)) == \
                len(M.model.to_str_tokens(prompt)) + 1:
            M.facts.append((subj, rel, prompt, ans))
    print(f"[CTX] names={len(M.good_names)} words={len(M.good_words)} "
          f"facts={len(M.facts)} bos={M.bos_str!r}", flush=True)
    M.shard = f"shard_{M.slug}.jsonl"
    if os.path.exists(M.shard) and not PASSES_ONLY:
        os.remove(M.shard)
    M.count = 0
    if PASSES_ONLY and os.path.exists(M.shard):
        with open(M.shard) as f:
            M.count = sum(1 for _ in f)
    return M


# --------------------------------------------------------------------------
# Case generators (canonical 70% + paraphrased 30%)
# --------------------------------------------------------------------------
def ioi_prompt(rng, names, para=False, places=None, objects=None, verbs=None):
    subj, io = rng.sample(names, 2)
    if para:
        place = rng.choice(places)
        obj = rng.choice(objects)
        verb = rng.choice(verbs)
        return (f"When {subj} and {io} went to the {place}, "
                f"{subj} {verb} a {obj} to", " " + io)
    return (f"When {subj} and {io} went to the store, "
            f"{subj} gave a bottle to", " " + io)


def induction_prompt(rng, words, para=False):
    ws = rng.sample(words, 5)
    prefix = rng.choice(LIST_PREFIXES) if para else "List:"
    return f"{prefix} " + " ".join(ws + [ws[0]]), " " + ws[1]


def make_ioi_cases(M, rng, n=20, para=False):
    places = [w for w in PARA_PLACES if is_single_token(M.model, " " + w)]
    objects = [w for w in PARA_OBJECTS if is_single_token(M.model, " " + w)]
    verbs = [w for w in PARA_VERBS if is_single_token(M.model, " " + w)]
    pos, neg = [], []
    for _ in range(n):
        p, t = ioi_prompt(rng, M.good_names, para, places, objects, verbs)
        pos.append({"prompt": p, "target": t})
        a, b = rng.sample(M.good_names, 2)
        neg.append({"prompt": p, "target": " " + (a if " " + a != t else b)})
    return pos, neg


def make_induction_cases(M, rng, n=20, para=False):
    pos, neg = [], []
    for _ in range(n):
        p, t = induction_prompt(rng, M.good_words, para)
        pos.append({"prompt": p, "target": t})
        wrong = " " + rng.choice([w for w in M.good_words
                                  if " " + w != t])
        neg.append({"prompt": p, "target": wrong})
    return pos, neg


BRACKET_PAIRS = [("(", ")"), ("[", "]"), ("{", "}")]


def make_bracket_cases(M, rng, n=16):
    """Prompt ends inside nested brackets; target = the matching closer."""
    pos, neg = [], []
    for _ in range(n):
        (o1, c1), (o2, c2) = rng.sample(BRACKET_PAIRS, 2)
        w1, w2, w3 = rng.sample(M.good_words, 3)
        prompt = f"{o1} {w1} {o2} {w2} {c2} {w3}"
        pos.append({"prompt": prompt, "target": " " + c1})
        wrong = " " + rng.choice([c for _, c in BRACKET_PAIRS if c != c1])
        neg.append({"prompt": prompt, "target": wrong})
    return pos, neg


def bracket_probe_prompts(M, rng, n=6):
    """Prompts ending with a closer; the head should attend to its opener."""
    out = []
    for _ in range(n):
        (o1, c1), (o2, c2) = rng.sample(BRACKET_PAIRS, 2)
        w1, w2, w3 = rng.sample(M.good_words, 3)
        out.append(f"{o1} {w1} {o2} {w2} {c2} {w3} {c1}")
    return out


def fact_prompts(M, para=False):
    out = []
    for subj, rel, prompt, ans in M.facts:
        if para:
            for tmpl in FACT_PARA.get(rel, []):
                out.append((tmpl.format(s=subj), ans, subj))
        else:
            out.append((prompt, ans, subj))
    return out


# --------------------------------------------------------------------------
# Shared-cache probing: one cached forward per prompt, stats for all heads
# --------------------------------------------------------------------------
STAT_KEYS = ["prev", "first", "self_attn", "dup", "dup_first", "induction",
             "ind_near", "ind_first", "name_mover", "name_subj", "bracket",
             "num_max", "num_min", "neg", "pivot"]


def _patterns(M, prompt):
    tokens = M.model.to_tokens(prompt)
    _, cache = M.model.run_with_cache(tokens)
    pats = {}
    for layer in range(M.n_layers):
        pats[layer] = cache["pattern", layer][0].detach().float().cpu()
    return norm_token_strs(M.model.to_str_tokens(prompt)), pats


def _accum_final(M, acc, counts, tokens, pats, keys):
    S = len(tokens)
    for layer in range(M.n_layers):
        row = pats[layer][:, -1, :]  # [heads, src]
        if "first" in keys:
            acc["first"][layer] += row[:, 0]
        if "self_attn" in keys:
            acc["self_attn"][layer] += row[:, -1]
        if "prev" in keys and S >= 2:
            acc["prev"][layer] += row[:, -2]
    for k in keys:
        counts[k] += 1


def probe_all(M, rng):
    acc = {k: [torch.zeros(M.n_heads) for _ in range(M.n_layers)]
           for k in STAT_KEYS}
    counts = Counter()

    def blank(layer):
        return torch.zeros(M.n_heads)

    # generic prompts: prev / first / self
    for p in GENERIC_PROMPTS:
        tokens, pats = _patterns(M, p)
        _accum_final(M, acc, counts, tokens, pats,
                     ["first", "self_attn", "prev"])

    # induction structure prompts: A B C A D E A after "List:"
    # (positions found by search - BOS conventions differ per family)
    for _ in range(8):
        ws = rng.sample(M.good_words, 6)
        a, b, c, d, e = ws[0], ws[1], ws[2], ws[3], ws[4]
        prompt = f"List: {a} {b} {c} {a} {d} {e} {a}"
        tokens, pats = _patterns(M, prompt)
        a_tok = " " + a
        occ = [i for i, t in enumerate(tokens) if t == a_tok]
        if len(occ) != 3 or occ[-1] != len(tokens) - 1:
            continue
        first, near = occ[0], occ[1]
        for layer in range(M.n_layers):
            row = pats[layer][:, -1, :]
            acc["ind_first"][layer] += row[:, first + 1]
            acc["ind_near"][layer] += row[:, near + 1]
            acc["induction"][layer] += row[:, first + 1]
            acc["dup_first"][layer] += row[:, first]
            acc["dup"][layer] += row[:, near]
        counts["ind"] += 1

    # simple induction prompts (loop2 induction stat compatibility)
    for _ in range(8):
        p, _t = induction_prompt(rng, M.good_words)
        tokens, pats = _patterns(M, p)
        ws = p.split(": ", 1)[1].split(" ")
        a_tok = " " + ws[0]
        occ = [i for i, t in enumerate(tokens) if t == a_tok]
        if len(occ) != 2 or occ[-1] != len(tokens) - 1:
            continue
        for layer in range(M.n_layers):
            acc["induction"][layer] += pats[layer][:, -1, occ[0] + 1]
        counts["ind_simple"] += 1

    # IOI prompts: name_mover / name_subj from the final position
    for _ in range(8):
        p, _t = ioi_prompt(rng, M.good_names)
        tokens, pats = _patterns(M, p)
        names_here = {}
        for i, t in enumerate(tokens):
            if t in M.name_strs:
                names_here.setdefault(t, []).append(i)
        if len(names_here) != 2:
            continue
        subj = [v for v in names_here.values() if len(v) == 2]
        io = [v for v in names_here.values() if len(v) == 1]
        if not subj or not io:
            continue
        for layer in range(M.n_layers):
            row = pats[layer][:, -1, :]
            acc["name_mover"][layer] += row[:, io[0][0]]
            acc["name_subj"][layer] += row[:, subj[0]].mean(dim=1)
        counts["ioi"] += 1

    # bracket prompts: attention from final closer to its matching opener
    for p in bracket_probe_prompts(M, rng):
        tokens, pats = _patterns(M, p)
        stack = []
        match = None
        pairs = dict(BRACKET_PAIRS)
        closers = {c: o for o, c in BRACKET_PAIRS}
        for i, t in enumerate(tokens):
            s = t.strip()
            if s in pairs:
                stack.append((s, i))
            elif s in closers:
                if stack and stack[-1][0] == closers[s]:
                    _, oi = stack.pop()
                    if i == len(tokens) - 1:
                        match = oi
        if match is None:
            continue
        for layer in range(M.n_layers):
            acc["bracket"][layer] += pats[layer][:, -1, match]
        counts["bracket"] += 1

    # v2: number-comparison battery (attention to larger / smaller digit)
    for p in number_battery_prompts(rng):
        tokens, pats = _patterns(M, p)
        digs = [(i, t) for i, t in enumerate(tokens)
                if t.strip().isdigit() and len(t.strip()) == 1]
        if len(digs) != 2:
            continue
        (i1, t1), (i2, t2) = digs
        hi, lo = (i1, i2) if int(t1) > int(t2) else (i2, i1)
        for layer in range(M.n_layers):
            row = pats[layer][:, -1, :]
            acc["num_max"][layer] += row[:, hi]
            acc["num_min"][layer] += row[:, lo]
        counts["num"] += 1

    # v2: negation battery (attention to the first negation marker)
    for p in NEG_BATTERY:
        tokens, pats = _patterns(M, p)
        marks = [i for i, t in enumerate(tokens) if t in NEG_MARKERS]
        if not marks:
            continue
        for layer in range(M.n_layers):
            acc["neg"][layer] += pats[layer][:, -1, marks[0]]
        counts["neg"] += 1

    # v2: step-transition battery (attention to the last pivot token)
    for p in STEP_BATTERY:
        tokens, pats = _patterns(M, p)
        pivs = [i for i, t in enumerate(tokens) if t in PIVOT_WORDS]
        if not pivs:
            continue
        for layer in range(M.n_layers):
            acc["pivot"][layer] += pats[layer][:, -1, pivs[-1]]
        counts["pivot"] += 1

    stats = {}
    denom = {"first": counts["first"] if "first" in counts else 0}
    n_gen = len(GENERIC_PROMPTS)
    for layer in range(M.n_layers):
        for head in range(M.n_heads):
            s = {
                "prev": float(acc["prev"][layer][head]) / max(n_gen, 1),
                "first": float(acc["first"][layer][head]) / max(n_gen, 1),
                "self_attn": float(acc["self_attn"][layer][head])
                / max(n_gen, 1),
                "ind_first": float(acc["ind_first"][layer][head])
                / max(counts["ind"], 1),
                "ind_near": float(acc["ind_near"][layer][head])
                / max(counts["ind"], 1),
                "induction": float(acc["induction"][layer][head])
                / max(counts["ind"] + counts["ind_simple"], 1),
                "dup": float(acc["dup"][layer][head]) / max(counts["ind"], 1),
                "dup_first": float(acc["dup_first"][layer][head])
                / max(counts["ind"], 1),
                "name_mover": float(acc["name_mover"][layer][head])
                / max(counts["ioi"], 1),
                "name_subj": float(acc["name_subj"][layer][head])
                / max(counts["ioi"], 1),
                "bracket": float(acc["bracket"][layer][head])
                / max(counts["bracket"], 1),
                "num_max": float(acc["num_max"][layer][head])
                / max(counts["num"], 1),
                "num_min": float(acc["num_min"][layer][head])
                / max(counts["num"], 1),
                "neg": float(acc["neg"][layer][head])
                / max(counts["neg"], 1),
                "pivot": float(acc["pivot"][layer][head])
                / max(counts["pivot"], 1),
            }
            stats[(layer, head)] = s
    print(f"[PROBE] counts={dict(counts)}", flush=True)
    return stats


def classify(s):
    if s["name_mover"] >= 0.20 and s["name_mover"] > s["name_subj"]:
        return "name_mover"
    if s["induction"] >= 0.30:
        return "induction"
    if s["prev"] >= 0.40:
        return "previous_token"
    if s["dup"] >= 0.40:
        return "duplicate_token"
    if s["bracket"] >= 0.40:
        return "bracket_matching"
    if s["first"] >= 0.40:
        return "first_token_sink"
    ranked = sorted(
        [("induction", s["induction"]), ("previous_token", s["prev"]),
         ("duplicate_token", s["dup"]), ("first_token_sink", s["first"]),
         ("name_mover", s["name_mover"]), ("bracket_matching", s["bracket"])],
        key=lambda kv: kv[1], reverse=True)
    return ranked[0][0]


# --------------------------------------------------------------------------
# Dynamic synthesis (self-contained, validated before saving)
# --------------------------------------------------------------------------
IMPORTS = "from collections import Counter\n\n\n"
PAIRS = {"(": ")", "[": "]", "{": "}"}


def _doc(M, title, layer, head, detects, routing, stat_lines):
    return (f'    """{title} ({M.model_id} L{layer} H{head}).\n\n'
            f"    Detects: {detects}. Routing: {routing}.\n\n"
            f"    Measured on the probe battery:\n{stat_lines}\"\"\"")


def pick_variant(cls, s):
    if cls == "induction":
        return "first" if s["ind_first"] >= s["ind_near"] else "nearest"
    if cls == "copy_suppression":
        return "first" if s["ind_first"] >= s["ind_near"] else "nearest"
    if cls == "duplicate_token":
        return "first" if s["dup_first"] > s["dup"] else "last"
    if cls == "number_comparison":
        return "max" if s["num_max"] >= s["num_min"] else "min"
    return "standard"


def build_circuit(M, cls, layer, head, s):
    variant = pick_variant(cls, s)
    label = f"L{layer} H{head}"
    if cls == "previous_token":
        doc = _doc(M, "Previous-token head", layer, head,
                   "the token immediately before the current position",
                   "attends almost exclusively to position-1, copying the "
                   "previous token's identity into the residual stream",
                   f"    - mean attention to previous token = {s['prev']:.3f}\n"
                   f"    - mean attention to self = {s['self_attn']:.3f}")
        body = ('    if len(tokens) < 2:\n'
                '        return {"fires": False, "attended_token": None}\n'
                '    return {"fires": True, "attended_token": tokens[-2], '
                '"rule": "previous_token"}')
    elif cls == "induction":
        doc = _doc(M, "Induction head", layer, head,
                   "the current token occurred earlier in the sequence",
                   "prefix matching - attends to the token that FOLLOWED an "
                   "earlier occurrence of the current token ([A][B] ... [A] "
                   "-> attend [B]), boosting B as the next-token prediction",
                   f"    - mean attention to induction target = "
                   f"{s['induction']:.3f}\n"
                   f"    - variant scores: nearest-occurrence "
                   f"{s['ind_near']:.3f} vs first-occurrence "
                   f"{s['ind_first']:.3f} -> synthesised the "
                   f"'{variant}' variant")
        rng = "range(len(tokens) - 2, 0, -1)" if variant == "nearest" \
            else "range(0, len(tokens) - 1)"
        body = ('    if len(tokens) < 3:\n'
                '        return {"fires": False, "attended_token": None}\n'
                '    last = tokens[-1]\n'
                f'    for i in {rng}:\n'
                '        if tokens[i] == last:\n'
                '            return {"fires": True, '
                '"attended_token": tokens[i + 1], "rule": "induction"}\n'
                '    return {"fires": False, "attended_token": None}')
    elif cls == "duplicate_token":
        doc = _doc(M, "Duplicate-token head", layer, head,
                   "the current token appeared earlier in the sequence",
                   "attends back to a previous occurrence of the same token",
                   f"    - mean attention to previous occurrence = "
                   f"{s['dup']:.3f}\n"
                   f"    - variant scores: last-occurrence {s['dup']:.3f} "
                   f"vs first-occurrence {s['dup_first']:.3f} -> "
                   f"synthesised the '{variant}' variant")
        rng = "range(len(tokens) - 2, 0, -1)" if variant == "last" \
            else "range(0, len(tokens) - 1)"
        body = ('    if len(tokens) < 2:\n'
                '        return {"fires": False, "attended_token": None}\n'
                '    last = tokens[-1]\n'
                f'    for i in {rng}:\n'
                '        if tokens[i] == last:\n'
                '            return {"fires": True, '
                '"attended_token": tokens[i], "rule": "duplicate_token"}\n'
                '    return {"fires": False, "attended_token": None}')
    elif cls == "name_mover":
        doc = _doc(M, "Name-mover head", layer, head,
                   "an indirect-object-identification context - two names "
                   "where one (the subject) is repeated in a giving "
                   "construction",
                   "at the final position it attends to the name that "
                   "appears exactly ONCE (the indirect object) and copies "
                   "it into the output as the predicted next token",
                   f"    - mean attention to indirect-object name = "
                   f"{s['name_mover']:.3f}\n"
                   f"    - mean attention to subject name = "
                   f"{s['name_subj']:.3f}")
        body = (f"    NAMES = {M.name_set_code}\n"
                "    counts = Counter([t for t in tokens if t in NAMES])\n"
                "    singles = [n for n, k in counts.items() if k == 1]\n"
                "    if len(singles) == 1 and "
                "any(k >= 2 for k in counts.values()):\n"
                '        return {"fires": True, '
                '"attended_token": singles[0], "rule": "name_mover"}\n'
                '    return {"fires": False, "attended_token": None}')
    elif cls == "bracket_matching":
        doc = _doc(M, "Bracket-matching head", layer, head,
                   "an unmatched opening bracket earlier in the sequence",
                   "at the current position it attends to the most recent "
                   "unmatched opening bracket, identifying the bracket "
                   "type the model must close next",
                   f"    - mean attention to matching opener = "
                   f"{s['bracket']:.3f}")
        body = ('    pairs = {"(": ")", "[": "]", "{": "}"}\n'
                '    closers = {v: k for k, v in pairs.items()}\n'
                '    stack = []\n'
                '    for i, t in enumerate(tokens):\n'
                '        x = t.strip()\n'
                '        if x in pairs:\n'
                '            stack.append(i)\n'
                '        elif x in closers and stack and '
                'tokens[stack[-1]].strip() == closers[x]:\n'
                '            stack.pop()\n'
                '    if stack:\n'
                '        return {"fires": True, '
                '"attended_token": tokens[stack[-1]], '
                '"rule": "bracket_matching"}\n'
                '    return {"fires": False, "attended_token": None}')
    elif cls == "copy_suppression":
        doc = _doc(M, "Copy-suppression head", layer, head,
                   "the current token occurred earlier in the sequence",
                   "attends to the token that FOLLOWED an earlier occurrence "
                   "of the current token ([A][B] ... [A] -> attend [B]) and "
                   "SUPPRESSES it in the output - ablating this head "
                   "INCREASES B's probability (anti-induction)",
                   f"    - mean attention to induction target = "
                   f"{s['induction']:.3f}\n"
                   f"    - causal effect is negative (suppression), the "
                   f"mirror image of an induction head; variant scores: "
                   f"nearest {s['ind_near']:.3f} vs first "
                   f"{s['ind_first']:.3f} -> synthesised the "
                   f"'{variant}' variant")
        rng = "range(len(tokens) - 2, 0, -1)" if variant == "nearest" \
            else "range(0, len(tokens) - 1)"
        body = ('    if len(tokens) < 3:\n'
                '        return {"fires": False, "attended_token": None}\n'
                '    last = tokens[-1]\n'
                f'    for i in {rng}:\n'
                '        if tokens[i] == last:\n'
                '            return {"fires": True, '
                '"attended_token": tokens[i + 1], '
                '"rule": "copy_suppression"}\n'
                '    return {"fires": False, "attended_token": None}')
    elif cls == "number_comparison":
        doc = _doc(M, "Number-comparison head", layer, head,
                   "two number tokens in a comparison context",
                   "attends to the "
                   + ("larger" if variant == "max" else "smaller")
                   + " of the number tokens, routing it as the "
                   "comparison result",
                   f"    - mean attention to larger number = "
                   f"{s['num_max']:.3f}\n"
                   f"    - mean attention to smaller number = "
                   f"{s['num_min']:.3f} -> synthesised the "
                   f"'{variant}' variant")
        op = "max" if variant == "max" else "min"
        body = ('    nums = [t for t in tokens if t.strip().isdigit()]\n'
                '    if len(nums) < 2:\n'
                '        return {"fires": False, "attended_token": None}\n'
                f'    best = {op}(nums, key=lambda t: int(t))\n'
                '    return {"fires": True, "attended_token": best, '
                '"rule": "number_comparison"}')
    elif cls == "negation_switch":
        doc = _doc(M, "Negation-switch head", layer, head,
                   "a negation marker (not / never / except) earlier in "
                   "the sequence",
                   "attends to the first negation marker, routing the "
                   "polarity flip into the residual stream so downstream "
                   "computation inverts the negated content",
                   f"    - mean attention to first negation marker = "
                   f"{s['neg']:.3f}")
        body = ('    MARKERS = {" not", " never", " except"}\n'
                '    idx = [i for i, t in enumerate(tokens) '
                'if t in MARKERS]\n'
                '    if not idx:\n'
                '        return {"fires": False, "attended_token": None}\n'
                '    return {"fires": True, '
                '"attended_token": tokens[idx[0]], '
                '"rule": "negation_switch"}')
    elif cls == "step_transition":
        doc = _doc(M, "Step-transition head", layer, head,
                   "a reasoning pivot token (Therefore / However / Wait) "
                   "marking a step boundary",
                   "attends back to the most recent pivot token, anchoring "
                   "the new reasoning step to the transition that "
                   "introduced it",
                   f"    - mean attention to last pivot token = "
                   f"{s['pivot']:.3f}")
        body = ('    PIVOTS = {" Therefore", " However", " Wait"}\n'
                '    idx = [i for i, t in enumerate(tokens) '
                'if t in PIVOTS]\n'
                '    if not idx:\n'
                '        return {"fires": False, "attended_token": None}\n'
                '    return {"fires": True, '
                '"attended_token": tokens[idx[-1]], '
                '"rule": "step_transition"}')
    else:  # first_token_sink
        doc = _doc(M, "First-token sink head", layer, head,
                   "the start of the sequence",
                   "dumps attention mass on the first token (BOS), a "
                   "no-op resting state",
                   f"    - mean attention to first token = {s['first']:.3f}")
        body = ('    if not tokens:\n'
                '        return {"fires": False, "attended_token": None}\n'
                '    return {"fires": True, "attended_token": tokens[0], '
                '"rule": "first_token_sink"}')
    src = (IMPORTS + f"def circuit_logic(tokens: list[str]) -> dict:\n"
           + doc + "\n" + body + "\n")
    ns = {}
    exec(src, ns)
    return src, ns["circuit_logic"], variant


def build_factual_source(M, layer, neuron, subj, rel, ans, mean_act,
                         ctrl_mean, key=None):
    if key is None or key == subj:
        cond = f'{subj!r} in text and {rel!r} in text.lower()'
        desc = f"asking for the {rel} of {subj}"
    else:
        cond = f'{key!r}.lower() in text.lower()'
        desc = f"asking for the {rel} of {subj} (key phrase {key!r})"
    return f'''from collections import Counter


def circuit_logic(tokens: list[str]) -> dict:
    """Factual-retrieval MLP neuron ({M.model_id} blocks.{layer}.mlp neuron {neuron}).

    Fires on prompts {desc} and routes the
    memorised answer {ans.strip()!r} toward the output.
    Measured: mean final-position activation {mean_act:.3f} on its fact's
    prompts vs {ctrl_mean:.3f} on control prompts.
    """
    text = "".join(tokens)
    if {cond}:
        return {{"fires": True, "attended_token": {ans!r},
                "rule": "factual_retrieval"}}
    return {{"fires": False, "attended_token": None}}
'''


def pick_fact_key(M, fi, subj, prompt):
    """Search key for the generated rule: the subject itself when the
    canonical prompt names it (capitals); otherwise a phrase shared by
    all of the fact's prompts and absent from every other prompt
    (planet/author prompts never name their subject)."""
    if subj in prompt:
        return subj
    mine = [prompt] + [p for p, _a, s in fact_prompts(M, para=True)
                       if s == subj]
    others = [p for _s, _r, p, _a in M.facts if p != prompt] + \
        list(GENERIC_PROMPTS)
    words = prompt.replace(",", " ").split()
    cands = {" ".join(words[i:i + 2]) for i in range(len(words) - 1)}
    cands |= set(words)
    for c in sorted(cands, key=len, reverse=True):
        cl = c.lower()
        if all(cl in p.lower() for p in mine) and \
                not any(cl in p.lower() for p in others):
            return c
    return subj


def _renamed(src, layer, head):
    return src.replace("def circuit_logic(",
                       f"def circuit_logic_L{layer}_H{head}(")


def build_chain_source(M, up, down, info):
    (l1, h1), (l2, h2) = up, down
    parts = [IMPORTS,
             _renamed(info[up]["src"], l1, h1), "\n",
             _renamed(info[down]["src"], l2, h2), "\n",
             f'''def circuit_logic(tokens: list[str]) -> dict:
    """Composed circuit: previous-token head L{l1} H{h1} feeding induction head L{l2} H{h2} ({M.model_id}).

    Step 1 (L{l1} H{h1}): every position is annotated with the token before it.
    Step 2 (L{l2} H{h2}): the final position matches its own token against those annotations; the position whose annotation equals the current token is the [A][B] successor position, and its token B is returned."""
    if len(tokens) < 3:
        return {{"fires": False, "attended_token": None}}
    prev_attended = [None] + list(tokens[:-1])
    last = tokens[-1]
    for p in range(len(tokens) - 1, 0, -1):
        if prev_attended[p] == last:
            return {{"fires": True, "attended_token": tokens[p],
                    "rule": "previous_token->induction"}}
    return {{"fires": False, "attended_token": None}}
''']
    return "".join(parts)


def build_nm_pair_source(M, a_ref, b_ref, info):
    (l1, h1), (l2, h2) = a_ref, b_ref
    parts = [IMPORTS,
             _renamed(info[a_ref]["src"], l1, h1), "\n",
             _renamed(info[b_ref]["src"], l2, h2), "\n",
             f'''def circuit_logic(tokens: list[str]) -> dict:
    """Composed circuit: two name-mover heads (L{l1} H{h1} and L{l2} H{h2}) on {M.model_id}.

    Each head independently identifies the single-occurrence name (the indirect object) in a two-name giving construction; their outputs are then combined. The pair is verified when both heads agree on the attended name."""
    a = circuit_logic_L{l1}_H{h1}(tokens)
    b = circuit_logic_L{l2}_H{h2}(tokens)
    if a["fires"] and b["fires"]:
        return {{"fires": True, "attended_token": a["attended_token"], "rule": "name_mover_pair", "agreement": a["attended_token"] == b["attended_token"]}}
    return {{"fires": False, "attended_token": None}}
''']
    return "".join(parts)


def validate_generated(src, kind, ctx=None):
    try:
        ns = {}
        exec(src, ns)
        fn = ns["circuit_logic"]
        out = fn([])
        assert isinstance(out, dict) and "fires" in out
        if kind == "previous_token":
            r = fn(["<|endoftext|>", "The", " cat", " sat"])
            assert r["fires"] and r["attended_token"] == " cat", r
        elif kind in ("induction", "chain"):
            r = fn(["<|endoftext|>", "List", ":", " cat", " dog", " bird",
                    " fish", " cat"])
            assert r["fires"] and r["attended_token"] == " dog", r
            r = fn(["<|endoftext|>", "The", " cat", " sat"])
            assert not r["fires"], r
        elif kind == "duplicate_token":
            r = fn(["<|endoftext|>", "The", " cat", " sat", " the", " cat"])
            assert r["fires"] and r["attended_token"] == " cat", r
        elif kind in ("name_mover", "nm_pair"):
            ioi = ["<|endoftext|>", "When", " John", " and", " Mary",
                   " went", " to", " the", " store", ",", " John", " gave",
                   " a", " bottle", " to"]
            r = fn(ioi)
            assert r["fires"] and r["attended_token"] == " Mary", r
            r = fn(["<|endoftext|>", "The", " cat", " sat"])
            assert not r["fires"], r
        elif kind == "bracket_matching":
            r = fn(["<|endoftext|>", "(", " cat", " [", " dog", " ]",
                    " bird"])
            assert r["fires"] and r["attended_token"] == "(", r
            r = fn(["<|endoftext|>", "The", " cat", " sat"])
            assert not r["fires"], r
        elif kind == "copy_suppression":
            r = fn(["<|endoftext|>", "List", ":", " cat", " dog", " bird",
                    " fish", " cat"])
            assert r["fires"] and r["attended_token"] == " dog", r
            r = fn(["<|endoftext|>", "The", " cat", " sat"])
            assert not r["fires"], r
        elif kind == "number_comparison_max":
            r = fn(["<|endoftext|>", "Which", " number", " is", " larger",
                    ",", " 3", " or", " 7", "?"])
            assert r["fires"] and r["attended_token"] == " 7", r
            r = fn(["<|endoftext|>", "The", " cat", " sat"])
            assert not r["fires"], r
        elif kind == "number_comparison_min":
            r = fn(["<|endoftext|>", "Which", " number", " is", " smaller",
                    ",", " 3", " or", " 7", "?"])
            assert r["fires"] and r["attended_token"] == " 3", r
            r = fn(["<|endoftext|>", "The", " cat", " sat"])
            assert not r["fires"], r
        elif kind == "negation_switch":
            r = fn(["<|endoftext|>", "The", " door", " is", " not",
                    " open"])
            assert r["fires"] and r["attended_token"] == " not", r
            r = fn(["<|endoftext|>", "The", " cat", " sat"])
            assert not r["fires"], r
        elif kind == "step_transition":
            r = fn(["<|endoftext|>", "2", " +", " 3", " =", " 5", ".",
                    " Therefore", " the", " answer", " is"])
            assert r["fires"] and r["attended_token"] == " Therefore", r
            r = fn(["<|endoftext|>", "The", " cat", " sat"])
            assert not r["fires"], r
        elif kind == "first_token_sink":
            r = fn(["<|endoftext|>", "The", " cat"])
            assert r["fires"] and r["attended_token"] == "<|endoftext|>", r
        elif kind in ("factual_neuron", "sae_feature"):
            r = fn(ctx["fire_tokens"])
            assert r["fires"], r
            r = fn(ctx["control_tokens"])
            assert not r["fires"], r
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------
# Falsification: fidelity (cached patterns) + ablation (hooked forwards)
# --------------------------------------------------------------------------
def head_argmax(M, pats, layer, head, tokens):
    row = pats[layer][head, -1, :]
    j = int(torch.argmax(row).item())
    return tokens[j]


def target_token_id(M, target):
    toks = M.model.to_str_tokens("X" + target)
    full = M.model.to_tokens("X" + target)
    if len(toks) < 2:
        return None
    return int(full[0, -1].item())


def _hooks_for(pairs):
    by_layer = {}
    for layer, head in pairs:
        by_layer.setdefault(layer, []).append(head)

    def make_hook(heads):
        def hook(z, hook):
            z = z.clone()
            for h in heads:
                z[:, :, h, :] = 0.0
            return z
        return hook

    return [(f"blocks.{layer}.attn.hook_z", make_hook(heads))
            for layer, heads in by_layer.items()]


def next_token_prob(M, prompt, target, ablate=None):
    tid = target_token_id(M, target)
    if tid is None:
        return None
    return next_token_prob_by_id(M, prompt, tid, ablate)


def next_token_prob_by_id(M, prompt, tid, ablate=None):
    tokens = M.model.to_tokens(prompt)
    with torch.no_grad():
        if ablate:
            logits = M.model.run_with_hooks(tokens,
                                            fwd_hooks=_hooks_for(ablate))
        else:
            logits = M.model(tokens)
    return float(torch.softmax(logits[0, -1].float(), dim=-1)[tid].item())


def fidelity_prompts(M, cls, ind_pos, ioi_pos, br_pos):
    if cls == "name_mover":
        return [c["prompt"] for c in ioi_pos]
    if cls == "induction":
        return [c["prompt"] for c in ind_pos]
    if cls == "bracket_matching":
        return [c["prompt"] for c in br_pos]
    return GENERIC_PROMPTS + [c["prompt"] for c in ind_pos[:6]]


def evaluate_fidelity(M, cls, layer, head, fn, ind_pos, ioi_pos, br_pos,
                      pat_cache):
    prompts = fidelity_prompts(M, cls, ind_pos, ioi_pos, br_pos)
    agree = 0
    for prompt in prompts:
        if prompt not in pat_cache:
            pat_cache[prompt] = _patterns(M, prompt)
        tokens, pats = pat_cache[prompt]
        pred = fn(tokens)
        if not pred["fires"]:
            continue
        if pred["attended_token"] == head_argmax(M, pats, layer, head,
                                                 tokens):
            agree += 1
    return agree / max(len(prompts), 1)


def evaluate_ablation(M, cls, pairs, ind_pos, ioi_pos, br_pos):
    if cls == "name_mover":
        cases = ioi_pos
    elif cls == "bracket_matching":
        cases = br_pos
    else:
        cases = ind_pos
    base_sum, abl_sum, n = 0.0, 0.0, 0
    detail = []
    for case in cases:
        p_base = next_token_prob(M, case["prompt"], case["target"])
        if p_base is None or p_base <= 1e-6:
            continue
        p_abl = next_token_prob(M, case["prompt"], case["target"],
                                ablate=pairs)
        base_sum += p_base
        abl_sum += p_abl
        n += 1
        detail.append((case["prompt"], case["target"],
                       (p_base - p_abl) / p_base))
    if not n or base_sum <= 1e-9:
        return None, []
    return (base_sum - abl_sum) / base_sum, detail


def top_examples(M, detail, k=3):
    out = []
    for prompt, target, _d in sorted(detail, key=lambda d: d[2],
                                     reverse=True):
        if target.strip() in (M.bos_str.strip(), "<|endoftext|>"):
            continue
        out.append(f"{prompt} -> {target}")
        if len(out) >= k:
            break
    return out


def append_entry(M, entry):
    with open(M.shard, "a") as f:
        f.write(json.dumps(entry) + "\n")
    M.count += 1
    if M.count % 25 == 0:
        print(f"[checkpoint] {M.count} verified circuits saved "
              f"({M.model_id})", flush=True)


def mean_act_for(M, cls, s):
    return {"previous_token": s["prev"], "induction": s["induction"],
            "duplicate_token": s["dup"], "name_mover": s["name_mover"],
            "bracket_matching": s["bracket"],
            "first_token_sink": s["first"],
            "copy_suppression": s["induction"],
            "number_comparison": max(s["num_max"], s["num_min"]),
            "negation_switch": s["neg"],
            "step_transition": s["pivot"]}.get(cls, 0.0)


# --------------------------------------------------------------------------
# Scan: singles -> same-layer groups -> family groups -> composed
# --------------------------------------------------------------------------
def scan_model(M, stats, ind_pos, ind_neg, ioi_pos, ioi_neg, br_pos, br_neg):
    rng = random.Random(M.slug)
    pat_cache = {}
    classes = {ref: classify(s) for ref, s in stats.items()}
    candidates = {ref for ref, c in classes.items()
                  if c != "first_token_sink"}
    for stat_key, cls in (("name_mover", "name_mover"),
                          ("induction", "induction"), ("prev", "previous_token"),
                          ("bracket", "bracket_matching"),
                          ("dup", "duplicate_token")):
        top = sorted(stats.items(), key=lambda kv: kv[1][
            {"name_mover": "name_mover", "induction": "induction",
             "prev": "prev", "bracket": "bracket",
             "dup": "dup"}[stat_key]], reverse=True)[:5]
        for ref, _s in top:
            candidates.add(ref)
    print(f"[SCAN] {len(candidates)} candidate heads to falsify",
          flush=True)
    verified = {}
    evaluated = {}
    for (layer, head) in sorted(candidates):
        cls = classes[(layer, head)]
        s = stats[(layer, head)]
        src, fn, variant = build_circuit(M, cls, layer, head, s)
        fidelity = evaluate_fidelity(M, cls, layer, head, fn, ind_pos,
                                     ioi_pos, br_pos, pat_cache)
        drop, detail = evaluate_ablation(M, cls, [(layer, head)], ind_pos,
                                         ioi_pos, br_pos)
        evaluated[(layer, head)] = {"cls": cls, "fidelity": fidelity,
                                    "drop": drop}
        ok = (fidelity >= MIN_FIDELITY and drop is not None
              and drop >= M.gate
              and validate_generated(src, cls))
        if not ok and cls == "induction" \
                and fidelity >= MIN_FIDELITY and drop is not None \
                and drop <= -M.gate:
            # v2: an induction-shaped head whose ablation INCREASES the
            # target probability is a copy-suppression head - verify it
            # under the suppression sign with the same magnitude gate.
            csrc, _cfn, cvar = build_circuit(M, "copy_suppression",
                                             layer, head, s)
            if validate_generated(csrc, "copy_suppression"):
                verified[(layer, head)] = {
                    "cls": "copy_suppression", "stats": s,
                    "fidelity": fidelity, "drop": drop, "src": csrc}
                append_entry(M, {
                    "id": f"{M.slug}_L{layer}_H{head}",
                    "model": M.model_id,
                    "component": f"blocks.{layer}.attn.hook_z[{head}]",
                    "tier": "single",
                    "brain_signature": {
                        "top_activating_examples": top_examples(M, detail),
                        "mean_activation": round(
                            mean_act_for(M, "copy_suppression", s), 3),
                        "ablation_impact_drop": round(-drop, 3),
                        "attention_pattern_stats": pattern_stats(s),
                    },
                    "behavioral_fidelity_score": round(fidelity, 3),
                    "decompiled_python": csrc,
                })
                print(f"[L{layer} H{head}] class=copy_suppression"
                      f"({cvar}) suppression={-drop:.3f} "
                      f"-> VERIFIED", flush=True)
                continue
        print(f"[L{layer} H{head}] class={cls}({variant}) "
              f"fidelity={fidelity:.2f} ablation_drop="
              f"{drop if drop is None else round(drop, 3)} "
              f"-> {'VERIFIED' if ok else 'discarded'}", flush=True)
        if not ok:
            continue
        info = {"cls": cls, "stats": s, "fidelity": fidelity, "drop": drop,
                "src": src}
        verified[(layer, head)] = info
        append_entry(M, {
            "id": f"{M.slug}_L{layer}_H{head}",
            "model": M.model_id,
            "component": f"blocks.{layer}.attn.hook_z[{head}]",
            "tier": "single",
            "brain_signature": {
                "top_activating_examples": top_examples(M, detail),
                "mean_activation": round(mean_act_for(M, cls, s), 3),
                "ablation_impact_drop": round(drop, 3),
                "attention_pattern_stats": pattern_stats(s),
            },
            "behavioral_fidelity_score": round(fidelity, 3),
            "decompiled_python": src,
        })

    # tier 2: same-layer groups (sinks excluded)
    by_layer_cls = {}
    for ref, ev in evaluated.items():
        if ev["cls"] == "first_token_sink":
            continue
        if ev["fidelity"] >= GROUP_MIN_FIDELITY:
            by_layer_cls.setdefault((ref[0], ev["cls"]), []).append(ref)
    for (layer, cls), members in sorted(by_layer_cls.items()):
        if len(members) < 2:
            continue
        drop, detail = evaluate_ablation(M, cls, members, ind_pos, ioi_pos,
                                         br_pos)
        ok = drop is not None and drop >= MIN_GROUP_DROP
        print(f"[GROUP L{layer} {cls} "
              f"{'+'.join(str(h) for _, h in members)}] "
              f"group_ablation_drop="
              f"{drop if drop is None else round(drop, 3)} "
              f"-> {'VERIFIED' if ok else 'discarded'}", flush=True)
        if not ok:
            continue
        rep = members[0]
        gsrc, _fn, _v = build_circuit(M, cls, layer,
                                      "+".join(str(h) for _, h in members),
                                      stats[rep])
        if not validate_generated(gsrc, cls):
            continue
        fidelity = min(evaluated[m]["fidelity"] for m in members)
        append_entry(M, {
            "id": f"{M.slug}_L{layer}_" + "+".join(f"H{h}" for _, h in members),
            "model": M.model_id,
            "component": f"blocks.{layer}.attn.hook_z["
                         + ",".join(str(h) for _, h in members) + "]",
            "tier": "group",
            "members": [f"{M.slug}_L{l}_H{h}" for l, h in members],
            "brain_signature": {
                "top_activating_examples": top_examples(M, detail),
                "mean_activation": round(mean_act_for(M, cls,
                                                      stats[rep]), 3),
                "ablation_impact_drop": round(drop, 3),
                "attention_pattern_stats": pattern_stats_mean(
                    [stats[m] for m in members]),
            },
            "behavioral_fidelity_score": round(fidelity, 3),
            "decompiled_python": gsrc,
        })

    # tier 2 upgrade: model-wide functional family groups (sinks excluded)
    by_cls = {}
    for ref, ev in evaluated.items():
        if ev["cls"] == "first_token_sink":
            continue
        if ev["fidelity"] >= GROUP_MIN_FIDELITY:
            by_cls.setdefault(ev["cls"], []).append(ref)
    for cls, members in sorted(by_cls.items()):
        if len(members) < 2:
            continue
        layers_in = {l for l, _ in members}
        if len(layers_in) < 2:
            continue  # same-layer case already covered above
        drop, detail = evaluate_ablation(M, cls, members, ind_pos, ioi_pos,
                                         br_pos)
        ok = drop is not None and drop >= MIN_GROUP_DROP
        print(f"[FAMILY {cls} x{len(members)} across "
              f"{len(layers_in)} layers] family_ablation_drop="
              f"{drop if drop is None else round(drop, 3)} "
              f"-> {'VERIFIED' if ok else 'discarded'}", flush=True)
        if not ok:
            continue
        rep = members[0]
        gsrc, _fn, _v = build_circuit(M, cls, rep[0],
                                      "+".join(f"L{l}H{h}" for l, h in members),
                                      stats[rep])
        if not validate_generated(gsrc, cls):
            continue
        fidelity = min(evaluated[m]["fidelity"] for m in members)
        append_entry(M, {
            "id": f"{M.slug}_family_{cls}_x{len(members)}",
            "model": M.model_id,
            "component": " + ".join(f"blocks.{l}.attn.hook_z[{h}]"
                                    for l, h in members),
            "tier": "family",
            "members": [f"{M.slug}_L{l}_H{h}" for l, h in members],
            "brain_signature": {
                "top_activating_examples": top_examples(M, detail),
                "mean_activation": round(mean_act_for(M, cls,
                                                      stats[rep]), 3),
                "ablation_impact_drop": round(drop, 3),
                "attention_pattern_stats": pattern_stats_mean(
                    [stats[m] for m in members]),
            },
            "behavioral_fidelity_score": round(fidelity, 3),
            "decompiled_python": gsrc,
        })

    composed_pass(M, verified, ind_pos, ioi_pos, pat_cache)
    reasoning_pass(M, stats, verified, pat_cache)
    return verified


def composed_pass(M, verified, ind_pos, ioi_pos, pat_cache):
    prevs = [r for r, i in verified.items() if i["cls"] == "previous_token"]
    inds = [r for r, i in verified.items() if i["cls"] == "induction"]
    nms = [r for r, i in verified.items() if i["cls"] == "name_mover"]
    for up in prevs:
        for down in inds:
            if up[0] >= down[0]:
                continue
            src = build_chain_source(M, up, down, verified)
            if not validate_generated(src, "chain"):
                continue
            ns = {}
            exec(src, ns)
            fn = ns["circuit_logic"]
            fidelity = evaluate_fidelity(M, "induction", down[0], down[1],
                                         fn, ind_pos, ioi_pos, [], pat_cache)
            drop, detail = evaluate_ablation(M, "induction", [up, down],
                                             ind_pos, ioi_pos, [])
            ok = (fidelity >= MIN_FIDELITY and drop is not None
                  and drop >= MIN_GROUP_DROP)
            print(f"[COMPOSED chain L{up[0]}H{up[1]}->L{down[0]}H{down[1]}] "
                  f"fidelity={fidelity:.2f} joint_drop="
                  f"{drop if drop is None else round(drop, 3)} "
                  f"-> {'VERIFIED' if ok else 'discarded'}", flush=True)
            if ok:
                append_entry(M, {
                    "id": f"{M.slug}_L{up[0]}_H{up[1]}+L{down[0]}_H{down[1]}",
                    "model": M.model_id,
                    "component": f"blocks.{up[0]}.attn.hook_z[{up[1]}] + "
                                 f"blocks.{down[0]}.attn.hook_z[{down[1]}]",
                    "tier": "composed",
                    "members": [f"{M.slug}_L{up[0]}_H{up[1]}",
                                f"{M.slug}_L{down[0]}_H{down[1]}"],
                    "brain_signature": {
                        "top_activating_examples": top_examples(M, detail),
                        "mean_activation": round(
                            mean_act_for(M, "induction",
                                         verified[down]["stats"]), 3),
                        "ablation_impact_drop": round(drop, 3),
                        "attention_pattern_stats": pattern_stats(
                            verified[down]["stats"]),
                    },
                    "behavioral_fidelity_score": round(fidelity, 3),
                    "decompiled_python": src,
                })
    for i in range(len(nms)):
        for j in range(i + 1, len(nms)):
            a, b = nms[i], nms[j]
            src = build_nm_pair_source(M, a, b, verified)
            if not validate_generated(src, "nm_pair"):
                continue
            ns = {}
            exec(src, ns)
            fn = ns["circuit_logic"]
            fidelity = evaluate_fidelity(M, "name_mover", b[0], b[1], fn,
                                         ind_pos, ioi_pos, [], pat_cache)
            drop, detail = evaluate_ablation(M, "name_mover", [a, b],
                                             ind_pos, ioi_pos, [])
            ok = (fidelity >= MIN_FIDELITY and drop is not None
                  and drop >= MIN_GROUP_DROP)
            print(f"[COMPOSED nm_pair L{a[0]}H{a[1]}+L{b[0]}H{b[1]}] "
                  f"fidelity={fidelity:.2f} joint_drop="
                  f"{drop if drop is None else round(drop, 3)} "
                  f"-> {'VERIFIED' if ok else 'discarded'}", flush=True)
            if ok:
                append_entry(M, {
                    "id": f"{M.slug}_L{a[0]}_H{a[1]}+L{b[0]}_H{b[1]}",
                    "model": M.model_id,
                    "component": f"blocks.{a[0]}.attn.hook_z[{a[1]}] + "
                                 f"blocks.{b[0]}.attn.hook_z[{b[1]}]",
                    "tier": "composed",
                    "members": [f"{M.slug}_L{a[0]}_H{a[1]}",
                                f"{M.slug}_L{b[0]}_H{b[1]}"],
                    "brain_signature": {
                        "top_activating_examples": top_examples(M, detail),
                        "mean_activation": round(
                            mean_act_for(M, "name_mover",
                                         verified[b]["stats"]), 3),
                        "ablation_impact_drop": round(drop, 3),
                        "attention_pattern_stats": pattern_stats(
                            verified[b]["stats"]),
                    },
                    "behavioral_fidelity_score": round(fidelity, 3),
                    "decompiled_python": src,
                })


# --------------------------------------------------------------------------
# Factual-retrieval MLP neuron pass
# --------------------------------------------------------------------------
def _final_post_acts(M, prompt):
    """{layer: 1-D tensor of hook_post activations at the final position}."""
    tokens = M.model.to_tokens(prompt)
    _, cache = M.model.run_with_cache(
        tokens, names_filter=lambda n: n.endswith("hook_post"))
    return {l: cache[f"blocks.{l}.mlp.hook_post"][0, -1, :].detach().float()
            for l in range(M.n_layers)}


def _neuron_prob(M, prompt, tid, layer, neuron):
    def zero_neuron(act, hook):
        act = act.clone()
        act[:, -1, neuron] = 0.0
        return act
    hooks = [(f"blocks.{layer}.mlp.hook_post", zero_neuron)] if layer >= 0 \
        else []
    with torch.no_grad():
        logits = M.model.run_with_hooks(M.model.to_tokens(prompt),
                                        fwd_hooks=hooks)
    probs = torch.softmax(logits[0, -1, :].float(), dim=-1)
    return float(probs[tid].item())


def factual_pass(M, rng):
    if not M.facts:
        print("[FACT] no single-token facts for this tokenizer - skipped",
              flush=True)
        return
    canon = fact_prompts(M, para=False)
    para = fact_prompts(M, para=True)
    controls = list(GENERIC_PROMPTS)
    fact_acts = {}    # fact_idx -> {layer: mean act over its prompts}
    for fi, (prompt, _ans, _s) in enumerate(canon):
        acts = _final_post_acts(M, prompt)
        fact_acts[fi] = acts
    ctrl_sum = None
    for prompt in controls:
        acts = _final_post_acts(M, prompt)
        if ctrl_sum is None:
            ctrl_sum = {l: acts[l].clone() for l in acts}
        else:
            for l in acts:
                ctrl_sum[l] += acts[l]
    ctrl_mean = {l: ctrl_sum[l] / len(controls) for l in ctrl_sum}
    # candidate neurons: global top scores of fact-mean minus control-mean
    cands = []
    for fi, acts in fact_acts.items():
        for l in range(M.n_layers):
            diff = acts[l] - ctrl_mean[l]
            top = torch.topk(diff, k=3)
            for val, neu in zip(top.values.tolist(), top.indices.tolist()):
                if acts[l][neu].item() > 0.5:
                    cands.append((val, fi, l, neu))
    cands.sort(reverse=True)
    seen, shortlist = set(), []
    for val, fi, l, neu in cands:
        if (l, neu) in seen:
            continue
        seen.add((l, neu))
        shortlist.append((val, fi, l, neu))
        if len(shortlist) >= 8:
            break
    print(f"[FACT] {len(shortlist)} candidate neurons shortlisted",
          flush=True)
    for val, fi, l, neu in shortlist:
        subj, rel, prompt, ans = M.facts[fi]
        mean_act = fact_acts[fi][l][neu].item()
        ctrl_act = ctrl_mean[l][neu].item()
        thresh = (mean_act + ctrl_act) / 2.0
        # fidelity on held-out paraphrases (fire) + other prompts (no fire)
        correct = total = 0
        for p_prompt, _a, p_subj in para:
            act = _final_post_acts(M, p_prompt)[l][neu].item()
            correct += int((act > thresh) == (p_subj == subj))
            total += 1
        for p_prompt in controls:
            act = _final_post_acts(M, p_prompt)[l][neu].item()
            correct += int(act <= thresh)
            total += 1
        fidelity = correct / max(total, 1)
        tid = target_token_id(M, ans)
        base_p = _neuron_prob(M, prompt, tid, -1, neu)
        abl_p = _neuron_prob(M, prompt, tid, l, neu)
        drop = None if base_p <= 1e-9 else (base_p - abl_p) / base_p
        ok = (fidelity >= MIN_FIDELITY and drop is not None
              and drop >= M.gate)
        print(f"[FACT L{l} N{neu} {subj}/{rel}] fidelity={fidelity:.2f} "
              f"drop={drop if drop is None else round(drop, 3)} "
              f"-> {'VERIFIED' if ok else 'discarded'}", flush=True)
        if not ok:
            continue
        src = build_factual_source(M, l, neu, subj, rel, ans, mean_act,
                                   ctrl_act,
                                   key=pick_fact_key(M, fi, subj, prompt))
        fire_toks = norm_token_strs(M.model.to_str_tokens(prompt))
        ctrl_toks = norm_token_strs(M.model.to_str_tokens(controls[0]))
        if not validate_generated(src, "factual_neuron",
                                  {"fire_tokens": fire_toks,
                                   "control_tokens": ctrl_toks}):
            print(f"[FACT L{l} N{neu}] generated code failed validation",
                  flush=True)
            continue
        append_entry(M, {
            "id": f"{M.slug}_L{l}_MLP{neu}",
            "model": M.model_id,
            "component": f"blocks.{l}.mlp.hook_post[{neu}]",
            "tier": "single",
            "brain_signature": {
                "top_activating_examples": [prompt] +
                    [p for p, _a, s in para if s == subj][:2],
                "mean_activation": round(mean_act, 3),
                "ablation_impact_drop": round(drop, 3),
            },
            "behavioral_fidelity_score": round(fidelity, 3),
            "decompiled_python": src,
        })


# --------------------------------------------------------------------------
# SAE feature pass (generic: only runs where a pretrained release exists)
# --------------------------------------------------------------------------
def build_sae_source(M, layer, fid, rule, tok, mean_act):
    if rule == "final":
        cond = f"len(tokens) >= 1 and tokens[-1] == {tok!r}"
        desc = f"fires when the final token is {tok.strip()!r}"
    elif rule == "prev":
        cond = f"len(tokens) >= 2 and tokens[-2] == {tok!r}"
        desc = f"fires when the token before the final one is {tok.strip()!r}"
    else:
        cond = f"{tok!r} in tokens"
        desc = f"fires when the token {tok.strip()!r} appears anywhere"
    return f'''from collections import Counter


def circuit_logic(tokens: list[str]) -> dict:
    """SAE feature {fid} at blocks.{layer}.hook_resid_post ({M.model_id}).

    Synthesised rule: {desc}.
    Measured: mean final-position feature activation {mean_act:.3f} on
    generic prompts; causal effect verified by zeroing the feature at
    the final position (drop gate {MIN_SAE_DROP}).
    """
    if {cond}:
        return {{"fires": True, "attended_token": {tok!r},
                "rule": "sae_feature_{rule}"}}
    return {{"fires": False, "attended_token": None}}
'''


def sae_pass(M):
    try:
        from sae_lens import SAE
        from sae_lens.pretrained_saes_directory import \
            get_pretrained_saes_directory
        directory = get_pretrained_saes_directory()
    except Exception:
        traceback.print_exc()
        print("[SAE] sae_lens directory unavailable - skipped", flush=True)
        return
    release = None
    for rel_name, info in directory.items():
        model_name = str(info.get("model", ""))
        if model_name == M.model_id or \
                model_name.split("/")[-1] == M.slug.replace("_", "-"):
            release = rel_name
            break
    if release is None:
        print(f"[SAE] no pretrained SAE release for {M.model_id} - skipped",
              flush=True)
        return
    try:
        sae_ids = [sid for sid in directory[release]["saes_map"].keys()
                   if "hook_resid_post" in sid]
        layers = sorted({int(sid.split(".")[1]) for sid in sae_ids})[:2]
    except Exception:
        traceback.print_exc()
        print("[SAE] could not parse release layout - skipped", flush=True)
        return
    prompts = list(GENERIC_PROMPTS)
    for layer in layers:
        try:
            sae = SAE.from_pretrained(
                release, f"blocks.{layer}.hook_resid_post", device=DEVICE)
            if isinstance(sae, (tuple, list)):
                sae = sae[0]
            acts = []
            resids = []
            for p in prompts:
                tokens = M.model.to_tokens(p)
                _, cache = M.model.run_with_cache(
                    tokens, names_filter=lambda n, l=layer:
                    n == f"blocks.{l}.hook_resid_post")
                resid = cache[f"blocks.{layer}.hook_resid_post"][0, -1, :]
                resids.append(resid)
                acts.append(sae.encode(resid.unsqueeze(0))[0])
            mean_act = torch.stack(acts).mean(dim=0)
            top = torch.topk(mean_act, k=min(10, mean_act.shape[0]))
            print(f"[SAE L{layer}] release={release} shortlist="
                  f"{top.indices.tolist()}", flush=True)
            for fid, mact in zip(top.indices.tolist(),
                                 top.values.tolist()):
                if mact <= 0:
                    continue
                # rule candidates from the prompts where it fires most
                fire_scores = [a[fid].item() for a in acts]
                best_i = int(torch.tensor(fire_scores).argmax().item())
                toks = norm_token_strs(
                    M.model.to_str_tokens(prompts[best_i]))
                cands = [("final", toks[-1]), ("prev", toks[-2]),
                         ("anywhere", toks[-1])]
                chosen = None
                for rule, tok in cands:
                    src = build_sae_source(M, layer, fid, rule, tok, mact)
                    fire_t = toks
                    ctrl_t = norm_token_strs(M.model.to_str_tokens(
                        prompts[(best_i + 1) % len(prompts)]))
                    probe = {"fire_tokens": fire_t, "control_tokens": ctrl_t}
                    if rule == "anywhere" and tok in ctrl_t:
                        continue
                    if validate_generated(src, "sae_feature", probe):
                        chosen = (rule, tok, src)
                        break
                if chosen is None:
                    continue
                rule, tok, src = chosen
                # fidelity of the rule against actual feature firing
                thresh = mact / 2.0
                correct = 0
                ns = {}
                exec(src, ns)
                fn = ns["circuit_logic"]
                for pi, p in enumerate(prompts):
                    ptoks = norm_token_strs(M.model.to_str_tokens(p))
                    correct += int(fn(ptoks)["fires"] ==
                                   (acts[pi][fid].item() > thresh))
                fidelity = correct / len(prompts)
                # causal: zero the feature at the final position, add the
                # reconstruction error back, measure P(top-1) drop
                drops = []
                for pi, p in enumerate(prompts):
                    tokens = M.model.to_tokens(p)
                    with torch.no_grad():
                        logits = M.model(tokens)
                    top_id = int(logits[0, -1, :].argmax().item())
                    base = float(torch.softmax(
                        logits[0, -1, :].float(), dim=-1)[top_id].item())
                    resid = resids[pi]
                    feats = sae.encode(resid.unsqueeze(0))
                    # subtract the feature's decoder contribution from
                    # the true residual (decode() is unreliable on some
                    # releases; subtraction is exact for the linear part)
                    patched = resid - feats[0, fid] * sae.W_dec[fid]

                    def patch_hook(act, hook, patched=patched):
                        act = act.clone()
                        act[:, -1, :] = patched
                        return act
                    with torch.no_grad():
                        logits2 = M.model.run_with_hooks(
                            tokens, fwd_hooks=[(
                                f"blocks.{layer}.hook_resid_post",
                                patch_hook)])
                    abl = float(torch.softmax(
                        logits2[0, -1, :].float(), dim=-1)[top_id].item())
                    if base > 1e-9:
                        drops.append((base - abl) / base)
                drop = sum(drops) / len(drops) if drops else None
                ok = (fidelity >= MIN_FIDELITY and drop is not None
                      and drop >= MIN_SAE_DROP)
                print(f"[SAE L{layer} F{fid} rule={rule}] "
                      f"fidelity={fidelity:.2f} drop="
                      f"{drop if drop is None else round(drop, 3)} "
                      f"-> {'VERIFIED' if ok else 'discarded'}", flush=True)
                if ok:
                    append_entry(M, {
                        "id": f"{M.slug}_L{layer}_SAE{fid}",
                        "model": M.model_id,
                        "component":
                            f"blocks.{layer}.hook_resid_post sae[{fid}]",
                        "tier": "single",
                        "brain_signature": {
                            "top_activating_examples":
                                [prompts[best_i]],
                            "mean_activation": round(mact, 3),
                            "ablation_impact_drop": round(drop, 3),
                        },
                        "behavioral_fidelity_score": round(fidelity, 3),
                        "decompiled_python": src,
                    })
            del sae
            torch.cuda.empty_cache()
        except Exception:
            traceback.print_exc()
            print(f"[SAE L{layer}] failed - continuing", flush=True)


# --------------------------------------------------------------------------
# Per-model driver + worker main
# --------------------------------------------------------------------------
def run_model(model_id):
    M = None
    try:
        M = build_ctx(model_id)
        rng = random.Random(1234)
        if PASSES_ONLY:
            factual_pass(M, rng)
            sae_pass(M)
            print(f"=== MODEL DONE {model_id} (passes only): "
                  f"{M.count} verified -> {M.shard} ===", flush=True)
            return
        ind_pos, ind_neg = [], []
        for para in (False, True):
            p, n = make_induction_cases(M, rng, n=14, para=para)
            ind_pos += p
            ind_neg += n
        ioi_pos, ioi_neg = [], []
        for para in (False, True):
            p, n = make_ioi_cases(M, rng, n=14, para=para)
            ioi_pos += p
            ioi_neg += n
        br_pos, br_neg = make_bracket_cases(M, rng)
        stats = probe_all(M, rng)
        scan_model(M, stats, ind_pos, ind_neg, ioi_pos, ioi_neg,
                   br_pos, br_neg)
        factual_pass(M, rng)
        sae_pass(M)
        print(f"=== MODEL DONE {model_id}: {M.count} verified "
              f"-> {M.shard} ===", flush=True)
    except Exception:
        traceback.print_exc()
        print(f"=== MODEL FAILED {model_id} (isolated, continuing) ===",
              flush=True)
    finally:
        if M is not None and getattr(M, "model", None) is not None:
            del M.model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    print(f"[WORKER] models={MODELS} device={DEVICE} "
          f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})",
          flush=True)
    for model_id in MODELS:
        low = model_id.lower()
        if "gemma" in low or "llama" in low:
            if os.environ.get("MR_BENCHMARK") == "1" and \
                    low in BENCH_IDS:
                print(f"[WORKER] BENCHMARK MODE: mining held-out "
                      f"{model_id} for the blind test set ONLY",
                      flush=True)
            else:
                print(f"[WORKER] REFUSING held-out model {model_id}",
                      flush=True)
                continue
        run_model(model_id)
    print("[WORKER] ALL MODELS DONE", flush=True)

# ==========================================================================
# v2 expansion: attention_pattern_stats, reasoning probes, backfill mode
# ==========================================================================
import re


def pattern_stats(s):
    """The v2 disambiguation block: the four scores that separate the
    classes v1 confused (previous_token vs induction vs sink)."""
    return {"prev_token_score": round(float(s["prev"]), 3),
            "induction_nearest_score": round(float(s["ind_near"]), 3),
            "induction_first_score": round(float(s["ind_first"]), 3),
            "first_token_sink_score": round(float(s["first"]), 3)}


def pattern_stats_mean(stats_list):
    n = max(len(stats_list), 1)
    avg = {k: sum(float(s[k]) for s in stats_list) / n
           for k in ("prev", "ind_near", "ind_first", "first")}
    return {"prev_token_score": round(avg["prev"], 3),
            "induction_nearest_score": round(avg["ind_near"], 3),
            "induction_first_score": round(avg["ind_first"], 3),
            "first_token_sink_score": round(avg["first"], 3)}


NEG_MARKERS = (" not", " never", " except")
PIVOT_WORDS = (" Therefore", " However", " Wait")

NEG_BATTERY = [
    "The door is not open and the window is shut",
    "She did not win the race but she tried very hard",
    "The answer is never simple when the question is hard",
    "He took everything except the last piece of cake",
    "The store is not far from the house on the hill",
    "They never call before they visit the old house",
    "The soup is not hot and the bread is not fresh",
    "He did not read the letter that came in the mail",
]

STEP_BATTERY = [
    "2 + 3 = 5. Therefore the answer is",
    "She counted 4 and then 5. However the total is",
    "The first step gives 9. Wait the result is",
    "7 - 2 = 5. Therefore the value is",
    "He added 1 and 8. However the sum is",
    "The count was 6. Wait the count is",
]


def number_battery_prompts(rng, n=12):
    out = []
    for i in range(n):
        a, b = rng.sample(range(2, 10), 2)
        if i % 3 == 0:
            out.append(f"Which number is smaller, {a} or {b}? "
                       f"The smaller number is")
        elif i % 3 == 1:
            out.append(f"Compare {a} and {b}. The bigger one is")
        else:
            out.append(f"Which number is larger, {a} or {b}? "
                       f"The larger number is")
    return out


def make_number_cases(M, rng, n=12):
    mx, mn = [], []
    for i in range(n):
        a, b = rng.sample(range(2, 10), 2)
        hi, lo = max(a, b), min(a, b)
        if i % 2 == 0:
            mx.append({"prompt": f"Which number is larger, {a} or {b}? "
                                 f"The larger number is",
                       "target": f" {hi}"})
            mn.append({"prompt": f"Which number is smaller, {a} or {b}? "
                                 f"The smaller number is",
                       "target": f" {lo}"})
        else:
            mx.append({"prompt": f"Compare {a} and {b}. "
                                 f"The bigger one is",
                       "target": f" {hi}"})
            mn.append({"prompt": f"Compare {a} and {b}. "
                                 f"The smaller one is",
                       "target": f" {lo}"})
    return mx, mn


NEG_CASES = [
    ("The soup is hot. The soup is not hot, the soup is", " cold"),
    ("The door is open. The door is not open, the door is", " closed"),
    ("He is happy. He is not happy, he is", " sad"),
    ("The box is full. The box is not full, the box is", " empty"),
    ("The light is on. The light is not on, the light is", " off"),
    ("The answer is right. The answer is not right, the answer is",
     " wrong"),
    ("The room is big. The room is not big, the room is", " small"),
    ("The road is long. The road is not long, the road is", " short"),
]


def make_negation_cases(M, rng):
    return [{"prompt": p, "target": t} for p, t in NEG_CASES]


STEP_CASES = [
    ("3 + 4 = 7. Therefore, 7 + 1 =", " 8"),
    ("5 - 2 = 3. Therefore, 3 + 6 =", " 9"),
    ("2 + 6 = 8. Therefore, 8 - 3 =", " 5"),
    ("9 - 4 = 5. Therefore, 5 + 2 =", " 7"),
    ("4 + 4 = 8. Wait, 8 - 5 =", " 3"),
    ("6 - 1 = 5. Therefore, 5 + 4 =", " 9"),
    ("1 + 7 = 8. Therefore, 8 - 6 =", " 2"),
    ("8 - 3 = 5. Wait, 5 + 3 =", " 8"),
]


def make_step_cases(M, rng):
    return [{"prompt": p, "target": t} for p, t in STEP_CASES]


def fidelity_on_prompts(M, layer, head, fn, prompts, pat_cache):
    agree = 0
    for prompt in prompts:
        if prompt not in pat_cache:
            pat_cache[prompt] = _patterns(M, prompt)
        tokens, pats = pat_cache[prompt]
        pred = fn(tokens)
        if not pred["fires"]:
            continue
        if pred["attended_token"] == head_argmax(M, pats, layer, head,
                                                 tokens):
            agree += 1
    return agree / max(len(prompts), 1)


def ablation_on_cases(M, pairs, cases):
    base_sum, abl_sum, n = 0.0, 0.0, 0
    detail = []
    for case in cases:
        p_base = next_token_prob(M, case["prompt"], case["target"])
        if p_base is None or p_base <= 1e-6:
            continue
        p_abl = next_token_prob(M, case["prompt"], case["target"],
                                ablate=pairs)
        base_sum += p_base
        abl_sum += p_abl
        n += 1
        detail.append((case["prompt"], case["target"],
                       (p_base - p_abl) / p_base))
    if not n or base_sum <= 1e-9:
        return None, []
    return (base_sum - abl_sum) / base_sum, detail


def _vkind(cls, var):
    return f"number_comparison_{var}" if cls == "number_comparison" else cls


def reasoning_pass(M, stats, verified, pat_cache):
    """v2 probe batteries: number_comparison, negation_switch,
    step_transition. copy_suppression is rescued inside scan_model
    (it is defined by the SIGN of the induction ablation)."""
    rng = random.Random(M.slug + "-v2")
    num_mx, num_mn = make_number_cases(M, rng)
    num_prompts = [c["prompt"] for c in num_mx + num_mn]
    jobs = []
    for variant, key, cases in (("max", "num_max", num_mx),
                                ("min", "num_min", num_mn)):
        top = sorted(stats.items(), key=lambda kv: kv[1][key],
                     reverse=True)[:8]
        for (layer, head), s in top:
            jobs.append(("number_comparison", variant, layer, head, s,
                         cases, num_prompts))
    neg_cases = make_negation_cases(M, rng)
    top = sorted(stats.items(), key=lambda kv: kv[1]["neg"],
                 reverse=True)[:4]
    for (layer, head), s in top:
        jobs.append(("negation_switch", "standard", layer, head, s,
                     neg_cases, NEG_BATTERY))
    step_cases = make_step_cases(M, rng)
    top = sorted(stats.items(), key=lambda kv: kv[1]["pivot"],
                 reverse=True)[:4]
    for (layer, head), s in top:
        jobs.append(("step_transition", "standard", layer, head, s,
                     step_cases, STEP_BATTERY))
    for _key in ("num_max", "num_min", "neg", "pivot"):
        _tops = sorted(stats.items(), key=lambda kv: kv[1][_key],
                       reverse=True)[:4]
        print("[V2-DIAG] " + _key + " top: " + ", ".join(
            f"L{_l}H{_h}={_s[_key]:.3f}" for (_l, _h), _s in _tops),
            flush=True)
    for cls, variant, layer, head, s, cases, fprompts in jobs:
        if (layer, head) in verified:
            print(f"[V2-DIAG] L{layer} H{head} class={cls} skipped "
                  f"(already verified)", flush=True)
            continue
        stat_val = {"number_comparison":
                    s["num_max"] if variant == "max" else s["num_min"],
                    "negation_switch": s["neg"],
                    "step_transition": s["pivot"]}[cls]
        if stat_val < 0.30:
            print(f"[V2-DIAG] L{layer} H{head} class={cls} "
                  f"stat={stat_val:.3f} below 0.30, not attempted",
                  flush=True)
            continue
        src, fn, var = build_circuit(M, cls, layer, head, s)
        if cls == "number_comparison" and var != variant:
            continue
        fidelity = fidelity_on_prompts(M, layer, head, fn, fprompts,
                                       pat_cache)
        drop, detail = ablation_on_cases(M, [(layer, head)], cases)
        ok = (fidelity >= MIN_FIDELITY and drop is not None
              and drop >= M.gate
              and validate_generated(src, _vkind(cls, var)))
        print(f"[V2 L{layer} H{head}] class={cls}({var}) "
              f"fidelity={fidelity:.2f} ablation_drop="
              f"{drop if drop is None else round(drop, 3)} "
              f"-> {'VERIFIED' if ok else 'discarded'}", flush=True)
        if not ok:
            continue
        verified[(layer, head)] = {"cls": cls, "stats": s,
                                   "fidelity": fidelity, "drop": drop,
                                   "src": src}
        append_entry(M, {
            "id": f"{M.slug}_L{layer}_H{head}",
            "model": M.model_id,
            "component": f"blocks.{layer}.attn.hook_z[{head}]",
            "tier": "single",
            "brain_signature": {
                "top_activating_examples": top_examples(M, detail),
                "mean_activation": round(mean_act_for(M, cls, s), 3),
                "ablation_impact_drop": round(drop, 3),
                "attention_pattern_stats": pattern_stats(s),
            },
            "behavioral_fidelity_score": round(fidelity, 3),
            "decompiled_python": src,
        })


# --------------------------------------------------------------------------
# Backfill: attach attention_pattern_stats to existing dataset entries.
# One probe_all per model; entries grouped by their model id. Benchmark
# models are only touched with MR_BENCHMARK=1 (blind set stays isolated).
# --------------------------------------------------------------------------
def _entry_head_pairs(entry):
    comp = entry.get("component", "")
    pairs = []
    for layer, heads in re.findall(
            r"blocks\.(\d+)\.attn\.hook_z\[([\d,]+)\]", comp):
        for h in heads.split(","):
            pairs.append((int(layer), int(h)))
    if pairs:
        return pairs
    for m in entry.get("members", []):
        mm = re.search(r"_L(\d+)_H(\d+)$", m)
        if mm:
            pairs.append((int(mm.group(1)), int(mm.group(2))))
    if not pairs:
        mm = re.search(r"_L(\d+)_H(\d+)$", entry.get("id", ""))
        if mm:
            pairs.append((int(mm.group(1)), int(mm.group(2))))
    return pairs


def backfill_main():
    files = [f for f in os.environ.get("MR_FILES", "").split(",") if f]
    per_file, by_model = {}, {}
    for path in files:
        ents = [json.loads(l) for l in open(path) if l.strip()]
        per_file[path] = ents
        for e in ents:
            by_model.setdefault(e["model"], []).append(e)
    print(f"[BACKFILL] files={files} models={sorted(by_model)}",
          flush=True)
    for model_id, ents in sorted(by_model.items()):
        if model_id.lower() in BENCH_IDS and \
                os.environ.get("MR_BENCHMARK") != "1":
            print(f"[BACKFILL] skipping benchmark model {model_id} "
                  f"(MR_BENCHMARK!=1)", flush=True)
            continue
        M = None
        try:
            M = build_ctx(model_id)
            stats = probe_all(M, random.Random(1234))
            n_ok = 0
            for e in ents:
                pairs = _entry_head_pairs(e)
                if not pairs:
                    continue
                if e.get("tier") in ("group", "family"):
                    have = [stats[p] for p in pairs if p in stats]
                    if not have:
                        continue
                    ps = pattern_stats_mean(have)
                else:
                    if pairs[-1] not in stats:
                        continue
                    ps = pattern_stats(stats[pairs[-1]])
                e.setdefault("brain_signature", {})[
                    "attention_pattern_stats"] = ps
                n_ok += 1
            print(f"[BACKFILL] {model_id}: stats attached to "
                  f"{n_ok}/{len(ents)} entries", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"[BACKFILL] FAILED {model_id} (isolated, "
                  f"continuing)", flush=True)
        finally:
            if M is not None and getattr(M, "model", None) is not None:
                del M.model
            gc.collect()
            torch.cuda.empty_cache()
    for path, ents in per_file.items():
        out = path.rsplit(".jsonl", 1)[0] + ".v2.jsonl"
        with open(out, "w") as f:
            for e in ents:
                f.write(json.dumps(e) + "\n")
        print(f"[BACKFILL] wrote {out} ({len(ents)} entries)",
              flush=True)
    print("[BACKFILL] DONE", flush=True)


if __name__ == "__main__":
    if os.environ.get("MR_MODE") == "backfill":
        backfill_main()
    else:
        main()
