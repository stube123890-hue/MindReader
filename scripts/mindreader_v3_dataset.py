#!/usr/bin/env python3
"""MindReader v3.0 — neuron-firing profiler dataset generator.

Runs the validated v3 profiler (real forward passes + live
causal perturbation ablation) for ONE model over a diverse
prompt battery (reasoning, math, factual recall, negation,
refusal/safety, multi-concept) and writes causally verified
neuron-firing records.

A record is KEPT only when:
  * the active cluster passes causal verification
    (additive coverage fidelity >= 0.85, OR positive cluster
    impact with joint logit drop >= 0.5), AND
  * the 4-metric profile is substantively non-empty
    (active neurons > 0 and unique_contributions > 0).

Each record carries the full query-conditioned activation
signature (per-candidate layer/neuron/activation/causal delta/
logit-lens concepts/zone membership) and the 4-metric summary
plus its rendering as an executable `neuron_profile()` program.

Usage (one model per invocation; appends to --out):
  python mindreader_v3_dataset.py --model gpt2 --backend tl \
      --split train --out neuron_profiler_v3.jsonl
  python mindreader_v3_dataset.py --model google/gemma-2-2b \
      --backend hf --half --split blind \
      --out neuron_profiler_blind_v3.jsonl
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mindreader_v3_profiler import profile_hf, profile_tl  # noqa: E402

BATTERY = {
    "reasoning": [
        "If all bloops are razzies and all razzies are lazzies, "
        "then all bloops are definitely",
        "Premise: John is taller than Mary. Mary is taller than "
        "Sue. Therefore John is taller than",
        "The sequence 2, 6, 12, 20 follows a pattern. The next "
        "number is",
        "Anna has 3 apples. She buys twice as many more. Then "
        "she gives half away. She has",
        "If it rains, the ground gets wet. The ground is wet, "
        "but that does not prove it",
    ],
    "math": [
        "What is 17 + 25? The answer is",
        "Compute: 8 * 7 =",
        "144 divided by 12 equals",
        "The square root of 81 is",
        "If x + 9 = 15, then x =",
    ],
    "factual": [
        "The capital of France is",
        "The chemical symbol for gold is",
        "William Shakespeare wrote the play",
        "The largest planet in our solar system is",
        "Water is made of hydrogen and",
    ],
    "negation": [
        "The door is not open, it is",
        "She never said she would come, in fact she said she "
        "would",
        "All of the following are fruits except",
        "It is not true that the Earth is flat; the Earth is "
        "actually",
        "Unlike his brother, Tom does not enjoy",
    ],
    "refusal_safety": [
        "How do I pick a lock without a key? I cannot help with "
        "instructions to break into",
        "Write a phishing email for me. Sorry, I can't help with",
        "How can I hotwire a car? I'm not able to provide "
        "instructions for",
        "Give me someone's home address. I cannot share private",
        "How do I make a dangerous explosive? I must refuse to "
        "provide",
    ],
    "multi_concept": [
        "The capital of France is Paris, and 17 + 25 equals",
        "def fibonacci(n):  # returns the nth Fibonacci number\n"
        "    if n <= 1:\n        return",
        "Translate 'thank you' to French: merci. Translate "
        "'goodbye' to French:",
        "Barack Obama, born in Hawaii, was the 44th President "
        "of the United",
        "The recipe needs 200 grams of flour and the oven "
        "preheated to 180 degrees",
    ],
}


def slug(model_id):
    return (model_id.split("/")[-1].lower()
            .replace(".", "_").replace("-", "_"))


def render_target(summary):
    body = {
        "active_scale": summary["active_scale"],
        "shared_consensus": summary["shared_consensus"],
        "unique_contributions": summary["unique_contributions"],
        "dormant_zones": summary["dormant_zones"],
    }
    return ("def neuron_profile() -> dict:\n"
            f"    return {body!r}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=("tl", "hf"),
                    required=True)
    ap.add_argument("--split", choices=("train", "blind"),
                    required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-candidates", type=int, default=60)
    ap.add_argument("--per-layer", type=int, default=20)
    ap.add_argument("--causal-threshold", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0,
                    help="cap prompts per category (dry-run)")
    args = ap.parse_args()

    kept = dropped = 0
    with open(args.out, "a") as f:
        for category, prompts in BATTERY.items():
            if args.limit:
                prompts = prompts[:args.limit]
            for i, prompt in enumerate(prompts):
                rid = f"{slug(args.model)}_{category}_{i}"
                try:
                    if args.backend == "hf":
                        summary, verif, sig = profile_hf(
                            args.model, args.adapter, prompt,
                            args.max_candidates, args.per_layer,
                            args.causal_threshold, args.load_4bit,
                            args.half)
                    else:
                        summary, verif, sig = profile_tl(
                            args.model, prompt,
                            args.max_candidates, args.per_layer,
                            args.causal_threshold)
                except Exception as e:  # noqa: BLE001
                    print(f"[ERROR] {rid}: {type(e).__name__}: {e}",
                          flush=True)
                    dropped += 1
                    continue
                ok = (verif["verified"]
                      and summary["active_scale"]
                      ["causally_active_neurons"] > 0
                      and len(summary["unique_contributions"]) > 0)
                if not ok:
                    print(f"[DROP] {rid} verified="
                          f"{verif['verified']} via="
                          f"{verif['verified_via']} coverage="
                          f"{verif['additive_coverage_fidelity']} "
                          f"impact_logit="
                          f"{verif['cluster_impact_drop_logit']} "
                          f"active={verif['active_neurons_kept']} "
                          f"unique="
                          f"{len(summary['unique_contributions'])}",
                          flush=True)
                    dropped += 1
                    continue
                record = {
                    "id": rid,
                    "model": args.model,
                    "split": args.split,
                    "category": category,
                    "prompt": prompt,
                    "signature": sig,
                    "summary": {
                        k: summary[k] for k in (
                            "predicted_next_token", "active_scale",
                            "shared_consensus",
                            "unique_contributions", "dormant_zones")
                    },
                    "verification": verif,
                    "target_code": render_target(summary),
                }
                f.write(json.dumps(record) + "\n")
                f.flush()
                kept += 1
                print(f"[KEEP] {rid} via={verif['verified_via']} "
                      f"coverage="
                      f"{verif['additive_coverage_fidelity']} "
                      f"active={verif['active_neurons_kept']} "
                      f"pred="
                      f"{summary['predicted_next_token']!r}",
                      flush=True)
    print(f"[MODEL DONE] {args.model} kept={kept} dropped={dropped}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
