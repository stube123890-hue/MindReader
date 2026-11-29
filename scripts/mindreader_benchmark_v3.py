"""MindReader v2 blind benchmark: Base vs MindReader-7B-v2 (Pass@1)
vs MindReader-7B-v2 + Causal MCTS (Pass@4).

For every circuit in the blind test set, builds the v2 training-format
prompt (model_family abstracted, full brain_signature including
attention_pattern_stats when present) and grades generations on:
  - syntax / exec() pass
  - rule classification match (vs the ground-truth circuit's class)
  - behavioural fidelity vs the ground-truth program over a 24-prompt
    battery tokenised with the blind model's own tokenizer;
    pass at >= 0.85.

Contenders:
  - baseline:   base Qwen2.5-Coder-7B-Instruct, greedy (Pass@1)
  - ours_pass1: MindReader-7B-v2 (base + LoRA), greedy (Pass@1)
  - ours_mcts:  Causal MCTS - verifier-guided search with a budget of
                4 attempts: the greedy rollout plus up to 3 sampled
                rollouts (temperature 0.7); every rollout is scored by
                the causal verifier (battery fidelity against the
                ground-truth program) and the best-scoring program is
                selected. Pass@4 = selected fidelity >= 0.85.

Suites: "orig15" (Llama-3.2-1B + gemma-2-2b, the v1 apples-to-apples
set) and "full" (all blind architectures in the file).

Usage: python mindreader_benchmark_v2.py blind_test_v2.jsonl [adapter]
Writes benchmark_results_v2.json and prints the comparison tables.
"""
import ast as py_ast
import json
import math
import re
import subprocess
import sys
import time

BLIND = sys.argv[1] if len(sys.argv) > 1 else "blind_test_v2.jsonl"
ADAPTER = sys.argv[2] if len(sys.argv) > 2 else "MindReader-7B-v2"
BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
MAX_ITEMS = 80
MCTS_BUDGET = 4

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

ALL_CLASSES = ("step_transition", "copy_suppression",
               "number_comparison", "negation_switch",
               "factual_retrieval", "name_mover", "previous_token",
               "induction", "duplicate_token", "bracket_matching",
               "first_token_sink")


def rule_class_from_code(code, tier=None):
    rules = set(re.findall(r'"rule":\s*"([^"]+)"', code))
    if tier == "composed" or any("->" in r for r in rules):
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


def model_family(model_id):
    low = model_id.lower()
    if "llama" in low:
        return "llama"
    if "gemma" in low:
        return "gemma"
    if "phi" in low:
        return "phi-3.5"
    if "olmo" in low:
        return "olmo-2"
    if "stablelm" in low:
        return "stablelm-2"
    return "other"


def build_prompt(entry):
    bs = entry["brain_signature"]
    payload = {
        "model_family": model_family(entry["model"]),
        "component_type": component_type(entry),
        "tier": entry["tier"],
        "top_activating_examples": bs["top_activating_examples"],
        "mean_activation": bs["mean_activation"],
        "ablation_impact_drop": bs["ablation_impact_drop"],
    }
    if bs.get("ablation_polarity") is not None:
        payload["ablation_polarity"] = bs["ablation_polarity"]
    if bs.get("attention_pattern_stats") is not None:
        payload["attention_pattern_stats"] = \
            bs["attention_pattern_stats"]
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


def ast_count(code):
    try:
        return sum(1 for _ in py_ast.walk(py_ast.parse(code)))
    except Exception:
        return None


def mdl_score(g):
    """v3 MDL ranking: fidelity - 0.015 * log1p(AST node count)."""
    n = g.get("ast_nodes")
    if n is None:
        return -1e9
    return g["fidelity"] - 0.015 * math.log1p(n)


def pick_mdl(graded):
    """Among fidelity-passing candidates, the MDL score wins
    (ties: rule match, then earliest). If none pass, fall back to
    the v2 causal selection (fidelity, rule, earliest)."""
    passing = [(i, g) for i, g in enumerate(graded)
               if g["fidelity_pass"]]
    if not passing:
        return pick_best(graded)
    best_i, best_key = None, None
    for i, g in passing:
        key = (mdl_score(g), 1 if g["rule_match"] else 0, -i)
        if best_key is None or key > best_key:
            best_i, best_key = i, key
    return best_i


REFACTOR_NOTE = ("\n\nWrite the most compact correct implementation: "
                 "fold repeated branches into loops or helper "
                 "functions instead of unrolling them.")


def refactor_prompt(prompt):
    return prompt.replace("<|im_end|>\n<|im_start|>assistant",
                          REFACTOR_NOTE +
                          "<|im_end|>\n<|im_start|>assistant", 1)


def grade(gen_code, gt_code, gt_class, battery):
    try:
        gen_fn = load_fn(gen_code)
    except Exception:
        gen_fn = None
    if gen_fn is None:
        return {"exec_ok": False, "rule_match": False,
                "gen_class": "unknown", "fidelity": 0.0,
                "fidelity_pass": False,
                "ast_nodes": ast_count(gen_code)}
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
            "fidelity_pass": fidelity >= 0.85,
            "ast_nodes": ast_count(gen_code)}


def pick_best(graded):
    """Causal-MCTS selection: highest verifier fidelity wins;
    ties broken by rule match, then by earliest attempt."""
    best_i, best_key = 0, None
    for i, g in enumerate(graded):
        key = (g["fidelity"], 1 if g["rule_match"] else 0, -i)
        if best_key is None or key > best_key:
            best_i, best_key = i, key
    return best_i


PARTIAL = "benchmark_results_v3.partial.jsonl"


def load_partial(path=PARTIAL):
    recs = []
    try:
        with open(path) as f:
            for line in f:
                if line.strip():
                    recs.append(json.loads(line))
    except FileNotFoundError:
        pass
    return recs


def append_partial(rec, path=PARTIAL):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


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
    assert len(entries) <= MAX_ITEMS, len(entries)
    print(f"[BENCH] {len(entries)} blind circuits", flush=True)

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
    base.eval()

    def generate(model, prompt, sample=False, seed=0):
        ids = tok(prompt, return_tensors="pt").to("cuda")
        kw = dict(max_new_tokens=768, pad_token_id=tok.pad_token_id)
        if sample:
            # transformers 5.20.2 rejects a `generator` kwarg routed
            # through the PEFT wrapper; seed the global RNG instead.
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            kw.update(do_sample=True, temperature=0.7, top_p=0.95)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**ids, **kw)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True)

    ours = PeftModel.from_pretrained(base, ADAPTER)
    ours.eval()

    results = load_partial()
    done = {(r["id"], r["phase"]) for r in results}
    if results:
        print(f"[BENCH] resuming: {len(results)} phase records "
              f"already in {PARTIAL}", flush=True)
    for i, e in enumerate(entries):
        gt_class = rule_class_from_code(e["decompiled_python"],
                                        e["tier"])
        prompt = build_prompt(e)
        battery = battery_for(e["model"])
        suite = "orig15" if model_family(e["model"]) in \
            ("llama", "gemma") else "new"
        common = {"id": e["id"], "model": e["model"],
                  "family": model_family(e["model"]),
                  "suite": suite, "gt_class": gt_class}

        if (e["id"], "baseline") in done:
            g = next(r for r in results
                     if r["id"] == e["id"] and
                     r["phase"] == "baseline")
        else:
            gen = generate(base, prompt)
            g = grade(extract_code(gen), e["decompiled_python"],
                      gt_class, battery)
            rec = {**common, "phase": "baseline", **g}
            results.append(rec)
            append_partial(rec)
            print(f"[baseline {i + 1}/{len(entries)}] {e['id']} "
                  f"class={gt_class} exec={g['exec_ok']} "
                  f"rule={g['rule_match']} fid={g['fidelity']}",
                  flush=True)

        if (e["id"], "ours_pass1") in done:
            g1 = next(r for r in results
                      if r["id"] == e["id"] and
                      r["phase"] == "ours_pass1")
        else:
            gen = generate(ours, prompt)
            g1 = grade(extract_code(gen), e["decompiled_python"],
                       gt_class, battery)
            rec = {**common, "phase": "ours_pass1", **g1}
            results.append(rec)
            append_partial(rec)
            print(f"[ours_pass1 {i + 1}/{len(entries)}] {e['id']} "
                  f"class={gt_class} exec={g1['exec_ok']} "
                  f"rule={g1['rule_match']} fid={g1['fidelity']}",
                  flush=True)

        if (e["id"], "ours_mcts") in done:
            continue
        graded = [{k: g1[k] for k in
                   ("exec_ok", "rule_match", "gen_class", "fidelity",
                    "fidelity_pass", "ast_nodes")}]
        composed = e["tier"] == "composed"
        if not g1["fidelity_pass"] or composed:
            min_tries = 2 if composed else 1
            for s in range(1, MCTS_BUDGET):
                gen = generate(ours, refactor_prompt(prompt),
                               sample=True, seed=1000 + s)
                gs = grade(extract_code(gen), e["decompiled_python"],
                           gt_class, battery)
                graded.append(gs)
                print(f"  [mcts try {s + 1}] fid={gs['fidelity']} "
                      f"rule={gs['rule_match']} "
                      f"nodes={gs['ast_nodes']}", flush=True)
                if (gs["fidelity_pass"] and gs["rule_match"]
                        and s >= min_tries):
                    break
        bi = pick_mdl(graded)
        gm = dict(graded[bi])
        gm["attempts"] = len(graded)
        gm["selected"] = bi
        gm["mdl_score"] = (round(mdl_score(gm), 4)
                           if gm.get("ast_nodes") is not None
                           else None)
        rec = {**common, "phase": "ours_mcts", **gm}
        results.append(rec)
        append_partial(rec)
        print(f"[ours_mcts {i + 1}/{len(entries)}] {e['id']} "
              f"attempts={len(graded)} selected={bi} "
              f"fid={gm['fidelity']} rule={gm['rule_match']}",
              flush=True)

    with open("benchmark_results_v3.json", "w") as f:
        json.dump(results, f, indent=1)

    import collections

    def table(rows, title):
        print(f"\n### {title}")
        print("| Contender | n | Exec% | Rule% | Fidelity% |")
        print("|---|---|---|---|---|")
        for ph in ("baseline", "ours_pass1", "ours_mcts"):
            sub = [r for r in rows if r["phase"] == ph]
            if not sub:
                continue
            n = len(sub)
            def pct(k):
                return f"{100 * sum(1 for r in sub if r[k]) / n:.0f}"
            print(f"| {ph} | {n} | {pct('exec_ok')} | "
                  f"{pct('rule_match')} | {pct('fidelity_pass')} |")

    def by_key(rows, key, title):
        print(f"\n### {title}")
        keys = sorted({r[key] for r in rows})
        print("| Group | n | Rule% base | Rule% pass1 | Rule% mcts "
              "| Fid% base | Fid% pass1 | Fid% mcts |")
        print("|---|---|---|---|---|---|---|---|")
        for k in keys:
            sub = [r for r in rows if r[key] == k]
            n = len([r for r in sub if r["phase"] == "baseline"])
            if not n:
                continue
            def pct(ph, f):
                rs = [r for r in sub if r["phase"] == ph]
                return f"{100 * sum(1 for r in rs if r[f]) / n:.0f}"
            print(f"| {k} | {n} | {pct('baseline', 'rule_match')} | "
                  f"{pct('ours_pass1', 'rule_match')} | "
                  f"{pct('ours_mcts', 'rule_match')} | "
                  f"{pct('baseline', 'fidelity_pass')} | "
                  f"{pct('ours_pass1', 'fidelity_pass')} | "
                  f"{pct('ours_mcts', 'fidelity_pass')} |")

    orig = [r for r in results if r["suite"] == "orig15"]
    table(orig, "Suite A: original 15 (Llama + Gemma) - overall")
    by_key(orig, "gt_class", "Suite A by rule type")
    table(results, "Suite B: full blind set - overall")
    by_key(results, "gt_class", "Suite B by rule type")
    by_key(results, "family", "Suite B by architecture family")
    print("\n### MDL compression on composed circuits")
    byid = {}
    for r in results:
        byid.setdefault(r["id"], {})[r["phase"]] = r
    comps = []
    for e in entries:
        if e["tier"] != "composed":
            continue
        d = byid.get(e["id"], {})
        p1, mc = d.get("ours_pass1"), d.get("ours_mcts")
        if p1 and mc and p1.get("ast_nodes") and mc.get("ast_nodes"):
            c = 100 * (1 - mc["ast_nodes"] / p1["ast_nodes"])
            comps.append(c)
            print(f"| {e['id']} | pass1 nodes={p1['ast_nodes']} "
                  f"mcts nodes={mc['ast_nodes']} | "
                  f"compression {c:.1f}% | mcts fid={mc['fidelity']} "
                  f"rule={mc['rule_match']} |")
    if comps:
        print(f"Mean AST node compression (composed): "
              f"{sum(comps) / len(comps):.1f}% over {len(comps)} "
              f"circuits")

    print("\n[BENCH] done", flush=True)


if __name__ == "__main__":
    main()
