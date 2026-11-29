"""MindReader v2 data prep.

Loads the 567 verified v2 circuits, formats each as a ChatML instruct
pair (system / user-JSON / assistant-code), abstracts the exact model id
to a model_family, and passes the FULL brain_signature in the user
prompt - including attention_pattern_stats when present.

Augmentation (input side only; decompiled_python stays byte-identical):
3 copies per circuit - copy 0 exact, copies 1-2 with shuffled
top_activating_examples, +-0.004 jitter on mean_activation and +-0.003
jitter on each attention_pattern_stats value. Rare classes
(step_transition, copy_suppression, factual_retrieval, name_mover,
composed) get a 4th copy.

Hard isolation assert: no blind architecture (llama, gemma, phi,
olmo, stablelm) may appear in the training rows.

Output: mindreader_train_v3.jsonl with {text, source_id, rule_class,
component_type, model_family}.
"""
import collections
import json
import random
import re

random.seed(20261128)

SYSTEM = ("You are MindReader, a mechanistic interpretability decompiler. "
          "Given a neural circuit's architecture metadata and behavioral "
          "activation signature, output a standalone, executable Python "
          "function `circuit_logic(tokens: list[str]) -> dict` that "
          "reproduces the circuit's exact algorithm.")

FAMILY_MAP = [
    ("DeepSeek", "deepseek"),
    ("gpt2", "gpt2"),
    ("Qwen", "qwen2.5"),
    ("pythia", "pythia"),
    ("gpt-neo", "gpt-neo"),
    ("facebook/opt", "opt"),
    ("bloom", "bloom"),
    ("SmolLM2", "smollm2"),
    ("Cerebras", "cerebras-gpt"),
]
RARE_CLASSES = {"step_transition", "copy_suppression",
                "factual_retrieval", "name_mover", "composed"}
BLIND_MARKERS = ("llama", "gemma", "phi-3", "phi_3", "olmo",
                 "stablelm")
ALL_CLASSES = ("step_transition", "copy_suppression",
               "number_comparison", "negation_switch",
               "factual_retrieval", "name_mover", "previous_token",
               "induction", "duplicate_token", "bracket_matching",
               "first_token_sink")


def model_family(model_id):
    for needle, fam in FAMILY_MAP:
        if needle in model_id:
            return fam
    return "other"


def rule_class(entry):
    rules = set(re.findall(r'"rule":\s*"([^"]+)"',
                           entry["decompiled_python"]))
    if entry["tier"] == "composed":
        return "composed"
    for r in ALL_CLASSES:
        if r in rules or (r == "name_mover" and
                          "name_mover_pair" in rules):
            return r
    return "unknown"


def component_type(entry):
    if entry["tier"] == "composed":
        return "composed_chain"
    if entry["tier"] in ("group", "family"):
        return "family_group"
    if ".mlp." in entry["component"]:
        return "mlp_neuron"
    return "attn_head"


def jitter_stats(stats, amt):
    if stats is None:
        return None
    return {k: round(v + random.uniform(-amt, amt), 6)
            for k, v in stats.items()}


def user_json(entry, examples, mean_act, stats):
    payload = {
        "model_family": model_family(entry["model"]),
        "component_type": component_type(entry),
        "tier": entry["tier"],
        "top_activating_examples": examples,
        "mean_activation": mean_act,
        "ablation_impact_drop": entry["brain_signature"]
                                     ["ablation_impact_drop"],
        "ablation_polarity": entry["brain_signature"]
                                  ["ablation_polarity"],
    }
    if stats is not None:
        payload["attention_pattern_stats"] = stats
    return json.dumps(payload, indent=2)


def chatml(user, assistant_code):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n```python\n{assistant_code}\n```"
            f"<|im_end|>")


def main():
    rows = [json.loads(l) for l in
            open(""
                 "mindreader_dataset_v3.jsonl") if l.strip()]
    assert len(rows) == 567, len(rows)
    for r in rows:
        low = r["model"].lower()
        assert not any(m in low for m in BLIND_MARKERS), \
            f"BLIND ARCHITECTURE IN TRAINING: {r['model']}"
    out = []
    for e in rows:
        cls = rule_class(e)
        bs = e["brain_signature"]
        examples = list(bs["top_activating_examples"])
        mean_act = bs["mean_activation"]
        stats = bs.get("attention_pattern_stats")
        copies = 4 if cls in RARE_CLASSES else 3
        for i in range(copies):
            if i == 0:
                ex, ma, st = examples, mean_act, stats
            else:
                ex = examples[:]
                random.shuffle(ex)
                ma = round(mean_act + random.uniform(-0.004, 0.004), 6)
                st = jitter_stats(stats, 0.003)
            out.append({
                "text": chatml(user_json(e, ex, ma, st),
                               e["decompiled_python"]),
                "source_id": e["id"],
                "rule_class": cls,
                "component_type": component_type(e),
                "model_family": model_family(e["model"]),
            })
    random.shuffle(out)
    with open(""
              "mindreader_train_v3.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print("total examples:", len(out))
    print("by class:", dict(collections.Counter(
        r["rule_class"] for r in out)))
    print("by component:", dict(collections.Counter(
        r["component_type"] for r in out)))
    print("by family:", dict(collections.Counter(
        r["model_family"] for r in out)))


if __name__ == "__main__":
    main()
