"""MindReader Phase 2 data prep.

Loads the 291 verified circuits, formats each as a ChatML instruct pair
(system / user-JSON / assistant-code), abstracts the exact model id to a
model_family, then applies 3x input-side augmentation (shuffled
top_activating_examples, +-0.004 jitter on mean_activation, target code
byte-identical) plus one extra copy for rare classes
(factual_retrieval, name_mover, composed).

Output: mindreader_train.jsonl with {text, source_id, rule_class,
component_type, model_family}.
"""
import json
import random
import re

random.seed(20261126)

SYSTEM = ("You are MindReader, a mechanistic interpretability decompiler. "
          "Given a neural circuit's architecture metadata and behavioral "
          "activation signature, output a standalone, executable Python "
          "function `circuit_logic(tokens: list[str]) -> dict` that "
          "reproduces the circuit's exact algorithm.")

FAMILY_MAP = [
    ("gpt2", "gpt2"),
    ("Qwen", "qwen2.5"),
    ("pythia", "pythia"),
    ("gpt-neo", "gpt-neo"),
    ("facebook/opt", "opt"),
    ("bloom", "bloom"),
    ("SmolLM2", "smollm2"),
    ("Cerebras", "cerebras-gpt"),
]
RARE_CLASSES = {"factual_retrieval", "name_mover", "composed"}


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
    if "factual_retrieval" in rules:
        return "factual_retrieval"
    if "name_mover" in rules or "name_mover_pair" in rules:
        return "name_mover"
    for r in ("previous_token", "induction", "duplicate_token",
              "bracket_matching", "first_token_sink"):
        if r in rules:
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


def user_json(entry, examples, mean_act):
    payload = {
        "model_family": model_family(entry["model"]),
        "component_type": component_type(entry),
        "tier": entry["tier"],
        "top_activating_examples": examples,
        "mean_activation": mean_act,
        "ablation_impact_drop": entry["brain_signature"]
                                     ["ablation_impact_drop"],
    }
    return json.dumps(payload, indent=2)


def chatml(user, assistant_code):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n```python\n{assistant_code}\n```"
            f"<|im_end|>")


def main():
    rows = [json.loads(l) for l in
            open("mindreader_dataset.jsonl")
            if l.strip()]
    assert len(rows) == 291, len(rows)
    out = []
    for e in rows:
        cls = rule_class(e)
        bs = e["brain_signature"]
        examples = list(bs["top_activating_examples"])
        mean_act = bs["mean_activation"]
        copies = 4 if cls in RARE_CLASSES else 3
        for i in range(copies):
            if i == 0:
                ex, ma = examples, mean_act
            else:
                ex = examples[:]
                random.shuffle(ex)
                ma = round(mean_act + random.uniform(-0.004, 0.004), 6)
            out.append({
                "text": chatml(user_json(e, ex, ma),
                               e["decompiled_python"]),
                "source_id": e["id"],
                "rule_class": cls,
                "component_type": component_type(e),
                "model_family": model_family(e["model"]),
            })
    random.shuffle(out)
    with open("mindreader_train.jsonl",
              "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    import collections
    print("total examples:", len(out))
    print("by class:", dict(collections.Counter(r["rule_class"]
                                                for r in out)))
    print("by component:", dict(collections.Counter(r["component_type"]
                                                    for r in out)))
    print("by family:", dict(collections.Counter(r["model_family"]
                                                 for r in out)))


if __name__ == "__main__":
    main()
