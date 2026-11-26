"""MindReader Phase 3: blind zero-shot benchmark.

For every circuit in the blind test set (mined from the unseen model),
builds the exact training-format prompt, generates decompiled code from
(1) the unfine-tuned base model and (2) MindReader-7B-v1 (base + LoRA),
and grades both on:
  - syntax / exec() pass
  - rule classification match (vs the ground-truth circuit's class)
  - behavioural fidelity: agreement with the ground-truth program's
    (fires, attended_token) outputs over a battery of tokenised probe
    prompts; pass at >= 0.85.

Usage: python mindreader_benchmark.py blind_test.jsonl [adapter_dir]
Writes benchmark_results.json and prints the comparison table.
"""
import json
import re
import subprocess
import sys
import time

BLIND = sys.argv[1] if len(sys.argv) > 1 else "blind_test.jsonl"
ADAPTER = sys.argv[2] if len(sys.argv) > 2 else "MindReader-7B-v1"
BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
MAX_ITEMS = 50

SYSTEM = ("You are MindReader, a mechanistic interpretability decompiler. "
          "Given a neural circuit's architecture metadata and behavioral "
          "activation signature, output a standalone, executable Python "
          "function `circuit_logic(tokens: list[str]) -> dict` that "
          "reproduces the circuit's exact algorithm.")

BATTERY_PROMPTS = [
    "List: river heart rain dog silver river",
    "List: road bird dog blue rock road",
    "the cat sat on the mat and the cat slept",
    "When John and Mary went to the store, John gave a book to",
    "When Tom and Sarah went to the park, Tom gave a gift to",
    "Alice gave Bob a pen. Alice gave Bob a",
    "[ day { river } heart",
    "{ man [ black ] queen",
    "x = (1 + [2 * {3 + 4}",
    "The capital of France is",
    "The capital of Japan is",
    "The largest planet in our solar system is",
    "The author of the play Hamlet is",
    "Hello world this is a simple test",
    "a b c a b c a b",
    "one two three one two three one",
    "The quick brown fox jumps over the lazy dog",
    "Mary had a little lamb, Mary had a",
    "( ( [ { x } ] ) )",
    "def foo(x): return [x, {x: (x)}",
    "When Alice and Bob arrived, Alice handed the keys to",
    "red blue green red blue green red",
    "The capital of Germany is",
    "Sing a song of sixpence, sing a song",
]


def rule_class_from_code(code, tier=None):
    rules = set(re.findall(r'"rule":\s*"([^"]+)"', code))
    if tier == "composed" or any("->" in r for r in rules):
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


def build_prompt(entry):
    fam = "gemma" if "gemma" in entry["model"] else "llama"
    payload = {
        "model_family": fam,
        "component_type": component_type(entry),
        "tier": entry["tier"],
        "top_activating_examples":
            entry["brain_signature"]["top_activating_examples"],
        "mean_activation": entry["brain_signature"]["mean_activation"],
        "ablation_impact_drop":
            entry["brain_signature"]["ablation_impact_drop"],
    }
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{json.dumps(payload, indent=2)}"
            f"<|im_end|>\n<|im_start|>assistant\n")


def extract_code(gen):
    m = re.search(r"```python\n(.*?)```", gen, re.S)
    if m:
        return m.group(1)
    m = re.search(r"```\n(.*?)```", gen, re.S)
    if m:
        return m.group(1)
    i = gen.find("def circuit_logic")
    if i >= 0:
        j = gen.rfind("def circuit_logic")
        return gen[max(0, gen.rfind("from collections", 0, i)):] \
            if gen.rfind("from collections", 0, i) >= 0 else gen[j:]
    return gen


def load_fn(code):
    ns = {}
    exec(code, ns)
    fn = ns.get("circuit_logic")
    return fn if callable(fn) else None


def run_battery(fn, battery):
    outs = []
    for toks in battery:
        try:
            r = fn(list(toks))
            outs.append((bool(r.get("fires")),
                         r.get("attended_token")))
        except Exception:
            outs.append(("ERROR", None))
    return outs


def grade(gen_code, gt_code, gt_class, battery):
    try:
        gen_fn = load_fn(gen_code)
    except Exception:
        gen_fn = None
    if gen_fn is None:
        return {"exec_ok": False, "rule_match": False,
                "fidelity": 0.0, "fidelity_pass": False}
    gt_fn = load_fn(gt_code)
    gen_out = run_battery(gen_fn, battery)
    gt_out = run_battery(gt_fn, battery)
    agree = sum(1 for a, b in zip(gen_out, gt_out) if a == b)
    fidelity = agree / len(battery)
    gen_class = rule_class_from_code(gen_code)
    if gen_class == "unknown":
        rules = set()
        for toks in battery:
            try:
                r = gen_fn(list(toks))
                if r.get("rule"):
                    rules.add(r["rule"])
            except Exception:
                pass
        gen_class = rule_class_from_code(
            " ".join(f'"rule": "{r}"' for r in rules))
    return {"exec_ok": True,
            "rule_match": gen_class == gt_class,
            "gen_class": gen_class,
            "fidelity": round(fidelity, 3),
            "fidelity_pass": fidelity >= 0.85}


def main():
    def _ensure(pkg):
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip",
                                   "install", "-q", pkg])
    _ensure("peft")
    _ensure("bitsandbytes")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, \
        BitsAndBytesConfig

    entries = [json.loads(l) for l in open(BLIND) if l.strip()]
    # stratified cap at MAX_ITEMS
    if len(entries) > MAX_ITEMS:
        by_class = {}
        for e in entries:
            by_class.setdefault(
                rule_class_from_code(e["decompiled_python"],
                                     e["tier"]), []).append(e)
        picked, classes = [], sorted(by_class)
        while len(picked) < MAX_ITEMS and any(by_class.values()):
            for c in classes:
                if by_class[c] and len(picked) < MAX_ITEMS:
                    picked.append(by_class[c].pop())
        entries = picked
    print(f"[BENCH] {len(entries)} blind circuits", flush=True)

    # token batteries built per blind model, with the worker's own
    # token-string normalisation (space-marker -> leading space) and
    # that model's BOS string
    from transformers import AutoTokenizer as AT
    batteries = {}

    def battery_for(model_id):
        if model_id not in batteries:
            gtk = AT.from_pretrained(model_id)
            bos = gtk.bos_token or "<bos>"
            bat = []
            for p in BATTERY_PROMPTS:
                toks = [t.replace("▁", " ").replace("Ġ", " ")
                        for t in gtk.tokenize(p)]
                bat.append([bos] + toks)
            batteries[model_id] = bat
            print(f"[BENCH] battery for {model_id}: {len(bat)} "
                  f"prompts, bos={bos!r}", flush=True)
        return batteries[model_id]

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True,
                             bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map="auto",
        torch_dtype=torch.float16)

    def generate(model, prompt):
        ids = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=768,
                                 do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True)

    results = []
    for phase, model in (("baseline", base), ("ours", None)):
        if phase == "ours":
            model = PeftModel.from_pretrained(base, ADAPTER)
            model.eval()
        for i, e in enumerate(entries):
            gt_class = rule_class_from_code(e["decompiled_python"],
                                            e["tier"])
            gen = generate(model, build_prompt(e))
            g = grade(extract_code(gen), e["decompiled_python"],
                      gt_class, battery_for(e["model"]))
            results.append({"id": e["id"], "model": e["model"],
                            "gt_class": gt_class, "phase": phase, **g})
            print(f"[{phase} {i + 1}/{len(entries)}] {e['id']} "
                  f"class={gt_class} exec={g['exec_ok']} "
                  f"rule={g['rule_match']} fid={g['fidelity']}",
                  flush=True)
        if phase == "ours":
            pass
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=1)

    # ---- comparison table by rule type --------------------------------
    import collections
    classes = ["previous_token", "induction", "name_mover",
               "bracket_matching", "factual_retrieval", "composed",
               "first_token_sink", "duplicate_token", "unknown"]
    print("\n| Rule type | n | Exec% base | Exec% ours | Rule% base "
          "| Rule% ours | Fidelity% base | Fidelity% ours |")
    print("|---|---|---|---|---|---|---|---|")
    for c in classes + ["ALL"]:
        sub = [r for r in results
               if c == "ALL" or r["gt_class"] == c]
        if not sub:
            continue
        b = [r for r in sub if r["phase"] == "baseline"]
        o = [r for r in sub if r["phase"] == "ours"]
        n = len(b)
        def pct(rs, k):
            return f"{100 * sum(1 for r in rs if r[k]) / max(n, 1):.0f}"
        print(f"| {c} | {n} | {pct(b, 'exec_ok')} | "
              f"{pct(o, 'exec_ok')} | {pct(b, 'rule_match')} | "
              f"{pct(o, 'rule_match')} | {pct(b, 'fidelity_pass')} | "
              f"{pct(o, 'fidelity_pass')} |")
    print("\n[BENCH] done", flush=True)


if __name__ == "__main__":
    main()
