#!/usr/bin/env python3
"""MindReader v3.0 — combined training-data prep.

Combines:
  * the polarity-tagged v2 circuit ChatML pairs
    (mindreader_train_v3.jsonl, from mindreader_prep_data_v3.py)
  * causally verified neuron-firing profiler records
    (neuron_profiler_v3.jsonl, from mindreader_v3_dataset.py)

into mindreader_train_v3_combined.jsonl, so MindReader-7B-v3
learns BOTH circuit decompilation (circuit_logic) and native
4-metric neuron profiling (neuron_profile) in one model.

Profiler pair format:
  system: profiler system prompt (below)
  user:   compact JSON signature — model family, prompt,
          predicted next token, total MLP neurons, and the
          candidate list with short keys (l, n, act, d, c, z).
          Non-active candidates with the lowest |activation|
          are trimmed until the pair fits MAX_TOKENS; trimming
          them cannot change the target (the summary depends
          only on the active set, the totals, and the active
          candidates' concepts/zones).
  assistant: the record's target_code (neuron_profile()).

Each profiler record yields 3 pairs: 2 exact + 1 jittered
(activations/deltas jittered by <= 0.003, never crossing the
0.1 causal threshold; concepts shuffled; target identical).

Hard asserts: no blind-architecture model in the profiler
records; every kept record's active neurons are present in
its (trimmed) signature; every pair fits MAX_TOKENS.
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mindreader_v3_profiler import _summarise  # noqa: E402

CONCEPT_K = 4


def retarget(record, k=CONCEPT_K):
    """Recompute a record's summary + target over the top-k
    logit-lens concepts per candidate. The stored top-8
    profiles are too long to train on (worst pair 4,890
    tokens); the top-4 profile is the v3 definition, applied
    identically in training prep and in the blind grader.
    Only shared_consensus / unique_contributions change —
    active set, zones and verification are concept-free."""
    sig = record["signature"]
    act = active_keys(record)
    cands = []
    for c in sig["candidates"]:
        c2 = dict(c)
        c2["concepts"] = list(c["concepts"])[:k]
        cands.append(c2)
    active = [(c["layer"], c["neuron"], c["causal_delta"])
              for c in cands if (c["layer"], c["neuron"]) in act]
    concept_sets = {(c["layer"], c["neuron"]): set(c["concepts"])
                    for c in cands
                    if (c["layer"], c["neuron"]) in act}
    zone_shares = {z["zone"]: z["cluster_share"]
                   for z in record["summary"]["dormant_zones"]}
    summ = _summarise(record["model"], record["prompt"],
                      record["summary"]["predicted_next_token"],
                      active, sig["total_mlp_neurons"],
                      concept_sets, zone_shares)
    body = {kk: summ[kk] for kk in ("active_scale",
                                    "shared_consensus",
                                    "unique_contributions",
                                    "dormant_zones")}
    out = dict(record)
    out["signature"] = {**sig, "candidates": cands}
    out["summary"] = {kk: summ[kk] for kk in
                      ("predicted_next_token", "active_scale",
                       "shared_consensus", "unique_contributions",
                       "dormant_zones")}
    out["target_code"] = (
        "def neuron_profile() -> dict:\n"
        f"    return {body!r}\n")
    return out

CIRCUITS_IN = "mindreader_train_v3.jsonl"
PROFILER_IN = "neuron_profiler_v3.jsonl"
OUT = "mindreader_train_v3_combined.jsonl"
MAX_TOKENS = 3584

PROFILER_SYSTEM = (
    "You are MindReader, a mechanistic interpretability "
    "decompiler. Given a query-conditioned neuron activation "
    "signature from a language model, output a standalone, "
    "executable Python function `neuron_profile() -> dict` "
    "reporting the causally verified 4-metric neural activity "
    "summary: active_scale, shared_consensus, "
    "unique_contributions, dormant_zones. In the signature, "
    "each candidate neuron has keys l (layer), n (neuron), "
    "a (activation), d (causal ablation delta on the "
    "predicted token), c (logit-lens concepts, |-separated), "
    "z (functional zones it belongs to, omitted when empty). "
    "A neuron is causally active when d >= 0.1.")

BLIND_MARKERS = ("llama", "gemma", "phi-3", "phi3", "olmo",
                 "stablelm")

FAMILY_MAP = [
    ("deepseek", "deepseek-r1-distill"),
    ("smollm2", "smollm2"),
    ("pythia", "pythia"),
    ("qwen", "qwen2.5"),
    ("gpt2", "gpt-2"),
    ("gpt-2", "gpt-2"),
    ("bloom", "bloom"),
    ("opt", "opt"),
    ("cerebras", "cerebras-gpt"),
    ("gpt-neo", "gpt-neo"),
]


def family_of(model_id):
    m = model_id.lower()
    for key, fam in FAMILY_MAP:
        if key in m:
            return fam
    return m.split("/")[-1]


def compact_candidates(record, jitter=0.0, rng=None):
    sig = record["signature"]
    out = []
    for c in sig["candidates"]:
        act = c["activation"]
        d = c["causal_delta"]
        if jitter and rng is not None:
            act = round(act + rng.uniform(-jitter, jitter), 3)
            if abs(d - 0.1) > 0.01:
                d = round(d + rng.uniform(-jitter, jitter), 4)
        concepts = list(c["concepts"])
        if jitter and rng is not None:
            rng.shuffle(concepts)
        item = {"l": c["layer"], "n": c["neuron"],
                "a": round(act, 2), "d": d,
                "c": "|".join(concepts)}
        if c["zones"]:
            item["z"] = list(c["zones"])
        out.append(item)
    return out


def build_user(record, candidates):
    payload = {
        "task": "neuron_profile",
        "model_family": family_of(record["model"]),
        "model": record["model"],
        "category": record["category"],
        "prompt": record["prompt"],
        "predicted_next_token":
            record["summary"]["predicted_next_token"],
        "total_mlp_neurons":
            record["signature"]["total_mlp_neurons"],
        "candidates": candidates,
    }
    return json.dumps(payload)


def active_keys(record):
    return {tuple(int(x) for x in name[1:].split("N"))
            for name in record["summary"]["active_scale"]
            ["neurons"]}


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-Coder-7B-Instruct")

    def render(system, user, assistant_code):
        return (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n```python\n"
                f"{assistant_code}```<|im_end|>")

    def ntokens(system, user, assistant_code):
        return len(tok(render(system, user, assistant_code))
                   ["input_ids"])

    rows = []
    with open(CIRCUITS_IN) as f:
        for line in f:
            rows.append(json.loads(line))
    n_circuits = len(rows)

    records = []
    with open(PROFILER_IN) as f:
        for line in f:
            records.append(retarget(json.loads(line)))

    rng = random.Random(1234)
    n_prof, n_trimmed, n_skipped = 0, 0, 0
    for rec in records:
        mid = rec["model"].lower()
        assert not any(m in mid for m in BLIND_MARKERS), \
            f"blind model in profiler train records: {mid}"
        assert rec["split"] == "train", rec["id"]
        act = active_keys(rec)
        skipped = False
        for copy_idx in range(3):
            jitter = 0.003 if copy_idx == 2 else 0.0
            cands = compact_candidates(rec, jitter, rng)
            user = build_user(rec, cands)
            # trim lowest-|act| non-active candidates until fit
            while ntokens(PROFILER_SYSTEM, user,
                          rec["target_code"]) > MAX_TOKENS:
                removable = [c for c in cands
                             if (c["l"], c["n"]) not in act]
                if not removable:
                    # active-only floor exceeds the cap: skip
                    # this record (it stays in the dataset
                    # file; only its training pairs are lost)
                    print(f"[SKIP] {rec['id']}: active-only "
                          f"floor > {MAX_TOKENS} tokens")
                    skipped = True
                    break
                victim = min(removable,
                             key=lambda c: abs(c["a"]))
                cands.remove(victim)
                n_trimmed += 1
                user = build_user(rec, cands)
            if skipped:
                n_skipped += 1
                break
            present = {(c["l"], c["n"]) for c in cands}
            assert act <= present, \
                f"{rec['id']}: active neuron trimmed away"
            rows.append({
                "text": render(PROFILER_SYSTEM, user,
                               rec["target_code"]),
                "source_id": rec["id"],
                "rule_class": "neuron_profile",
                "component_type": "mlp_neuron_cluster",
                "model_family": family_of(rec["model"]),
            })
            n_prof += 1

    rng.shuffle(rows)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"circuit pairs: {n_circuits}")
    print(f"profiler records skipped (floor > cap): {n_skipped}")
    print(f"profiler records: {len(records)} -> pairs: {n_prof}")
    print(f"candidates trimmed for length: {n_trimmed}")
    print(f"total combined pairs: {len(rows)} -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
