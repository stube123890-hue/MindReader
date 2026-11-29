#!/usr/bin/env python3
"""MindReader v3.0 — blind evaluation of neuron profiling.

Grades MindReader-7B-v3 (and the base model) on the held-out
neuron_profiler_blind_v3.jsonl records (Llama / Gemma / OLMo /
StableLM — architectures never seen in training).

For each record the contender receives the same compact
activation signature used in training (built by
mindreader_prep_v3_combined) and must emit neuron_profile().
Grading executes the program and compares its dict against
the causally verified ground-truth summary:

  jaccard          — active-neuron set overlap (primary
                     fidelity; pass >= 0.85)
  zone_accuracy    — fraction of dormant-zone statuses right
  consensus_f1     — shared_consensus set F1
  unique_f1        — per-neuron unique-contribution F1
  pass             — exec ok AND jaccard >= 0.85 AND
                     zone_accuracy >= 2/3

Contenders: baseline (base model, greedy), ours_pass1
(adapter, greedy), ours_pass4 (greedy + up to 3 sampled
rollouts, best selected by the grader score — the causal
verifier analogue for profiles).

Env: ADAPTER_DIR (default MindReader-7B-v3), DATA (default
neuron_profiler_blind_v3.jsonl), LIMIT (default 0 = all).
Writes benchmark_profiles_v3.json + resumable
benchmark_profiles_v3.partial.jsonl.
"""

import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mindreader_prep_v3_combined import (  # noqa: E402
    MAX_TOKENS, PROFILER_SYSTEM, active_keys, build_user,
    compact_candidates, retarget)

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
ADAPTER = os.environ.get("ADAPTER_DIR", "MindReader-7B-v3")
DATA = os.environ.get("DATA", "neuron_profiler_blind_v3.jsonl")
LIMIT = int(os.environ.get("LIMIT", "0"))
MAX_NEW = 1400
PARTIAL = "benchmark_profiles_v3.partial.jsonl"
OUT = "benchmark_profiles_v3.json"


def render(system, user):
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def build_prompt(record, tok):
    cands = compact_candidates(record)
    act = active_keys(record)

    def ntoks(user):
        text = (render(PROFILER_SYSTEM, user)
                + "```python\n" + record["target_code"] + "```")
        return len(tok(text)["input_ids"])

    user = build_user(record, cands)
    while ntoks(user) > MAX_TOKENS:
        removable = [c for c in cands
                     if (c["l"], c["n"]) not in act]
        if not removable:
            break
        victim = min(removable, key=lambda c: abs(c["a"]))
        cands.remove(victim)
        user = build_user(record, cands)
    return render(PROFILER_SYSTEM, user)


def extract_code(gen):
    m = re.search(r"```python\n(.*?)```", gen, re.S)
    if m:
        return m.group(1)
    m = re.search(r"(def neuron_profile.*?)(?:```|$)", gen, re.S)
    return m.group(1) if m else gen


def _f1(pred, true):
    pred, true = set(pred), set(true)
    if not pred and not true:
        return 1.0
    if not pred or not true:
        return 0.0
    p = len(pred & true) / len(pred)
    r = len(pred & true) / len(true)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def grade(code, truth):
    """Returns dict with exec_ok and the metric fields."""
    res = {"exec_ok": False, "jaccard": 0.0, "zone_accuracy": 0.0,
           "consensus_f1": 0.0, "unique_f1": 0.0, "score": 0.0,
           "pass": False}
    try:
        ns = {}
        exec(code, ns)
        out = ns["neuron_profile"]()
        pred_active = set(out["active_scale"]["neurons"])
        true_active = set(truth["active_scale"]["neurons"])
        union = pred_active | true_active
        res["jaccard"] = (len(pred_active & true_active)
                          / len(union) if union else 1.0)
        pz = {z["zone"]: z["status"]
              for z in out["dormant_zones"]}
        tz = {z["zone"]: z["status"]
              for z in truth["dormant_zones"]}
        res["zone_accuracy"] = (
            sum(1 for z in tz if pz.get(z) == tz[z]) / len(tz)
            if tz else 1.0)
        res["consensus_f1"] = _f1(out.get("shared_consensus", []),
                                  truth["shared_consensus"])
        pu = out.get("unique_contributions", {})
        tu = truth["unique_contributions"]
        if tu:
            res["unique_f1"] = sum(
                _f1(pu.get(k, []), v) for k, v in tu.items()
            ) / len(tu)
        else:
            res["unique_f1"] = 1.0 if not pu else 0.0
        res["exec_ok"] = True
        res["score"] = (res["jaccard"] + 0.25 * res["zone_accuracy"]
                        + 0.25 * res["consensus_f1"])
        res["pass"] = (res["jaccard"] >= 0.85
                       and res["zone_accuracy"] >= 2 / 3)
    except Exception:  # noqa: BLE001
        pass
    return res


def main():
    import torch
    from peft import PeftModel
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    t0 = time.time()
    records = [retarget(json.loads(l))
               for l in open(DATA) if l.strip()]
    if LIMIT:
        records = records[:LIMIT]
    print(f"[DATA] {len(records)} blind profiler records",
          flush=True)

    done = {}
    if os.path.exists(PARTIAL):
        for l in open(PARTIAL):
            r = json.loads(l)
            done[(r["id"], r["phase"])] = r
    print(f"[RESUME] {len(done)} results already present",
          flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map="auto",
        torch_dtype=torch.float16)
    base.eval()

    prompts = {r["id"]: build_prompt(r, tok) for r in records}
    truth = {r["id"]: r["summary"] for r in records}

    def generate(model, prompt, sample=False, seed=0):
        ids = tok(prompt, return_tensors="pt").to("cuda")
        if sample:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            kw = dict(do_sample=True, temperature=0.7, top_p=0.95)
        else:
            kw = dict(do_sample=False)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=MAX_NEW,
                                 pad_token_id=tok.pad_token_id,
                                 **kw)
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:],
                         skip_special_tokens=True)
        return extract_code(gen)

    results = []

    def run_phase(phase, model, sampled):
        with open(PARTIAL, "a") as pf:
            for i, r in enumerate(records):
                key = (r["id"], phase)
                if key in done:
                    results.append(done[key])
                    continue
                prompt = prompts[r["id"]]
                tries = []
                g = generate(model, prompt)
                tries.append(grade(g, truth[r["id"]]))
                best = tries[0]
                if sampled and not best["pass"]:
                    for s in range(3):
                        g = generate(model, prompt, sample=True,
                                     seed=1000 + s)
                        gr = grade(g, truth[r["id"]])
                        tries.append(gr)
                        if gr["score"] > best["score"]:
                            best = gr
                        if best["pass"] and s >= 1:
                            break
                row = {"id": r["id"], "phase": phase,
                       "model": r["model"],
                       "category": r["category"],
                       "attempts": len(tries), **best}
                pf.write(json.dumps(row) + "\n")
                pf.flush()
                results.append(row)
                print(f"[{phase}] {i + 1}/{len(records)} "
                      f"{r['id']} jaccard={best['jaccard']:.3f} "
                      f"zone={best['zone_accuracy']:.2f} "
                      f"pass={best['pass']} "
                      f"attempts={len(tries)}", flush=True)

    run_phase("baseline", base, sampled=False)
    ft = PeftModel.from_pretrained(base, ADAPTER)
    ft.eval()
    run_phase("ours_pass1", ft, sampled=False)
    run_phase("ours_pass4", ft, sampled=True)

    def agg(rows):
        if not rows:
            return {}
        n = len(rows)
        return {
            "n": n,
            "exec_pct": round(100 * sum(r["exec_ok"]
                                        for r in rows) / n, 1),
            "mean_jaccard": round(sum(r["jaccard"]
                                      for r in rows) / n, 3),
            "mean_zone_accuracy": round(
                sum(r["zone_accuracy"] for r in rows) / n, 3),
            "mean_consensus_f1": round(
                sum(r["consensus_f1"] for r in rows) / n, 3),
            "mean_unique_f1": round(
                sum(r["unique_f1"] for r in rows) / n, 3),
            "pass_pct": round(100 * sum(r["pass"]
                                        for r in rows) / n, 1),
        }

    summary = {"adapter": ADAPTER, "data": DATA,
               "minutes": round((time.time() - t0) / 60, 1),
               "overall": {}, "by_category": {}}
    for phase in ("baseline", "ours_pass1", "ours_pass4"):
        rows = [r for r in results if r["phase"] == phase]
        summary["overall"][phase] = agg(rows)
        cats = {}
        for r in rows:
            cats.setdefault(r["category"], []).append(r)
        summary["by_category"][phase] = {
            c: agg(rs) for c, rs in sorted(cats.items())}
    with open(OUT, "w") as f:
        json.dump({"summary": summary, "results": results}, f,
                  indent=2)
    print(json.dumps(summary["overall"], indent=2), flush=True)
    print(f"[DONE] {(time.time() - t0) / 60:.1f} min -> {OUT}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
