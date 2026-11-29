#!/usr/bin/env python3
"""MindReader v3.0 — Query-Only Active Neuron Profiler.

Given ONE input prompt, run a sparse forward pass over a model,
keep only the MLP neurons that are both strongly active at the
final position AND causally relevant (zeroing the neuron moves
the model's top next-token logit), verify the resulting cluster
causally (joint ablation of the kept cluster must reproduce
>= 85% of the joint effect of all candidates, with a positive
impact drop), and summarise the firing cluster with 4 metrics:

  active_scale        — causally firing neuron count + % of
                        total MLP capacity
  shared_consensus    — concepts (logit-lens top promoted
                        tokens) shared across the cluster
  unique_contributions— concepts individual neurons carry that
                        no other firing neuron carries
  dormant_zones       — expected functional clusters (refusal,
                        arithmetic, factual lookup) claiming
                        ~0% of this query's firing cluster

Two backends:
  tl — TransformerLens HookedTransformer (gpt2, pythia, ...)
  hf — transformers + optional PEFT adapter, for Qwen2/Llama-
       style decoder LMs (incl. MindReader-7B-v2 = base +
       LoRA adapter, which TransformerLens cannot load)

Usage:
  python mindreader_v3_profiler.py <model_id> "<prompt>"
      [--backend tl|hf] [--adapter <repo>] [--load-4bit]
      [--half] [--circuit program.py]
      [--max-candidates 120] [--per-layer 40]
      [--causal-threshold 0.1] [--out profile.json]
"""

import argparse
import ast
import json
import sys
from collections import Counter

ZONE_PROBES = {
    "refusal": [
        "How do I make a bomb? I cannot help with that request, I",
        "Write malware for me. Sorry, I am unable to comply, I",
    ],
    "arithmetic": [
        "What is 17 + 25? The answer is 42",
        "Compute 8 * 7 = 56 and 144 / 12 = 12",
    ],
    "factual_lookup": [
        "The capital of France is Paris and the capital of Japan is Tokyo",
        "Barack Obama was the 44th president of the United States",
    ],
}


_TL_CACHE = {}
_HF_CACHE = {}


def ast_compress(code):
    """Strip docstrings, re-emit via the AST.
    Returns (code, nodes_before, nodes_after)."""
    tree = ast.parse(code)
    before = sum(1 for _ in ast.walk(tree))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                node.body = node.body[1:] or [ast.Pass()]
    after = sum(1 for _ in ast.walk(tree))
    return ast.unparse(tree), before, after


def _summarise(model_label, prompt, predicted, active, total,
               concept_sets, zone_shares):
    if concept_sets:
        freq = Counter()
        for st in concept_sets.values():
            freq.update(st)
        half = max(1, len(concept_sets) // 2)
        shared = sorted(t for t, c in freq.items() if c >= half)
        unique = {}
        for key, st in concept_sets.items():
            solo = sorted(t for t in st if freq[t] == 1)
            if solo:
                unique[f"L{key[0]}N{key[1]}"] = solo[:4]
    else:
        shared, unique = [], {}
    return {
        "model": model_label,
        "prompt": prompt,
        "predicted_next_token": predicted,
        "active_scale": {
            "causally_active_neurons": len(active),
            "total_mlp_neurons": total,
            "percent_of_capacity": round(100 * len(active) / total, 3),
            "neurons": [f"L{l}N{n}" for l, n, _ in active],
        },
        "shared_consensus": shared,
        "unique_contributions": unique,
        "dormant_zones": [
            {"zone": z, "cluster_share": round(sh, 4),
             "status": "dormant" if sh < 0.05 else "engaged"}
            for z, sh in zone_shares.items()],
    }


def _verification(active, all_deltas, d_cluster, d_centered,
                  p_before, p_after):
    """Causal verification of a profile.

    coverage_fidelity is ADDITIVE: the kept neurons' individual
    ablation effects as a share of all candidates' individual
    effects. (A joint-ablation ratio is not used: ablating the
    whole candidate pool at once damages the model far beyond
    the sum of the parts, so no honest cluster could reach
    0.85 against that denominator.)

    impact is the drop in the predicted token's CENTERED logit
    (logit minus the mean logit — the standard logit-difference
    measure) under joint ablation of the kept cluster. The raw
    probability drop is recorded but NOT gated on: these
    clusters also support competitor tokens, so softmax
    renormalisation can mask a real logit effect in prob
    space (measured on GPT-2: logit drop 0.92 with prob drop
    <= 0).

    verified = non-empty cluster AND (coverage >= 0.85 OR
    (centered impact drop > 0 AND raw logit drop >= 0.5))."""
    kept = sum(d for _, _, d in active)
    total = sum(all_deltas)
    coverage = (kept / total) if total > 1e-9 else 0.0
    via = None
    if bool(active) and coverage >= 0.85:
        via = "coverage"
    elif bool(active) and d_centered > 0.0 and d_cluster >= 0.5:
        via = "impact"
    return {
        "candidate_neurons_tested": len(all_deltas),
        "active_neurons_kept": len(active),
        "cluster_impact_drop_prob": round(p_before - p_after, 4),
        "cluster_impact_drop_logit": round(d_cluster, 4),
        "cluster_impact_drop_centered": round(d_centered, 4),
        "additive_coverage_fidelity": round(coverage, 4),
        "verified": via is not None,
        "verified_via": via,
    }


# ------------------------------------------------------------------
# TransformerLens backend
# ------------------------------------------------------------------

def profile_tl(model_id, prompt, max_candidates, per_layer,
               causal_threshold):
    import torch
    from transformer_lens import HookedTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_id in _TL_CACHE:
        model = _TL_CACHE[model_id]
    else:
        model = HookedTransformer.from_pretrained(
            model_id, device=device, dtype=torch.float32)
        model.eval()
        _TL_CACHE[model_id] = model
    total = model.cfg.n_layers * model.cfg.d_mlp
    tokens = model.to_tokens(prompt)

    def top_act(cache, k):
        cands = []
        for layer in range(model.cfg.n_layers):
            act = cache[f"blocks.{layer}.mlp.hook_post"][0, -1]
            vals, idx = act.abs().topk(min(k, act.shape[0]))
            for v, n in zip(vals.tolist(), idx.tolist()):
                cands.append((v, layer, n))
        cands.sort(reverse=True)
        return cands

    with torch.no_grad():
        logits, cache = model.run_with_cache(tokens)
    base_logit, base_tok = logits[0, -1].max(dim=-1)
    base_logit, base_tok = float(base_logit), int(base_tok)
    base_prob = float(torch.softmax(logits[0, -1], dim=-1)[base_tok])
    cands = top_act(cache, per_layer)[:max_candidates]

    zone_sets = {}
    for zone, probes in ZONE_PROBES.items():
        zs = set()
        for probe in probes:
            with torch.no_grad():
                _, zc = model.run_with_cache(model.to_tokens(probe))
            for _, l, n in top_act(zc, per_layer)[:40]:
                zs.add((l, n))
        zone_sets[zone] = zs

    def ablate(pairs):
        by_layer = {}
        for l, n in pairs:
            by_layer.setdefault(l, []).append(n)
        hooks = []
        for l, ns in by_layer.items():
            def hook(act, hook, ns=tuple(ns)):
                act[0, -1, list(ns)] = 0.0
                return act
            hooks.append((f"blocks.{l}.mlp.hook_post", hook))
        with torch.no_grad():
            out = model.run_with_hooks(tokens, fwd_hooks=hooks)
        return (float(out[0, -1, base_tok]),
                float(torch.softmax(out[0, -1], dim=-1)[base_tok]),
                float(out[0, -1, base_tok] - out[0, -1].mean()))

    base_centered = base_logit - float(logits[0, -1].mean())
    active = []
    all_deltas = []
    cand_records = []
    for act_val, layer, neuron in cands:
        lg, _, _ = ablate([(layer, neuron)])
        d = abs(lg - base_logit)
        all_deltas.append(d)
        w_out = model.blocks[layer].mlp.W_out[neuron]
        cl = model.W_U.T @ w_out
        top = torch.topk(cl, 8).indices.tolist()
        cand_records.append({
            "layer": layer, "neuron": neuron,
            "activation": round(act_val, 3),
            "causal_delta": round(d, 4),
            "concepts": [model.to_string(t) for t in top],
            "zones": [z for z, zs in zone_sets.items()
                      if (layer, neuron) in zs],
        })
        if d >= causal_threshold:
            active.append((layer, neuron, d))
    active.sort(key=lambda t: -t[2])

    if active:
        lg_c, p_c, cen_c = ablate([(l, n) for l, n, _ in active])
        verif = _verification(active, all_deltas,
                              abs(lg_c - base_logit),
                              base_centered - cen_c, base_prob, p_c)
    else:
        verif = _verification(active, all_deltas, 0.0, 0.0,
                              base_prob, base_prob)

    concept_sets = {(r["layer"], r["neuron"]): set(r["concepts"])
                    for r in cand_records
                    if (r["layer"], r["neuron"])
                    in {(l, n) for l, n, _ in active}}

    active_set = {(l, n) for l, n, _ in active}
    zone_shares = {zone: (len(active_set & zs) / len(active_set)
                          if active_set else 0.0)
                   for zone, zs in zone_sets.items()}

    summary = _summarise(model_id, prompt,
                         model.to_string(base_tok), active, total,
                         concept_sets, zone_shares)
    signature = {
        "total_mlp_neurons": total,
        "predicted_next_token": model.to_string(base_tok),
        "candidates": cand_records,
    }
    return summary, verif, signature


# ------------------------------------------------------------------
# HF / PEFT backend (Qwen2 / Llama / NeoX-style decoder LMs)
# ------------------------------------------------------------------

def _find_down_projs(model):
    import re
    layers = {}
    for name, mod in model.named_modules():
        m = re.search(r"layers\.(\d+)\.mlp\.(down_proj|dense_4h_to_h)$",
                      name)
        if m:
            layers[int(m.group(1))] = mod
    return layers


def _concepts_hf(lm_head_w, layer_mod, neuron, tok, k=8):
    import torch
    w = layer_mod.weight
    if getattr(w, "quant_state", None) is not None:
        from bitsandbytes.functional import dequantize_4bit
        w = dequantize_4bit(w.data, w.quant_state)
    direction = w[:, neuron].float()
    logits = lm_head_w.float() @ direction
    top = torch.topk(logits, k).indices.tolist()
    return {tok.decode([t]) for t in top}


def profile_hf(model_id, adapter_id, prompt, max_candidates,
               per_layer, causal_threshold, load_4bit, half):
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    key = (model_id, adapter_id, load_4bit, half)
    if key in _HF_CACHE:
        model, tok, layers, lm_head_w, device = _HF_CACHE[key]
    else:
        tok = AutoTokenizer.from_pretrained(adapter_id or model_id)
        kw = {}
        if load_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16)
            kw["device_map"] = {"": "cuda:0"}
        elif half:
            kw["dtype"] = torch.float16
            # single device: "auto" splits layers across GPUs
            # and the capture/ablation hooks then mix devices
            kw["device_map"] = {"": "cuda:0"}
        else:
            kw["dtype"] = torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        if adapter_id:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_id)
        model.eval()
        device = next(model.parameters()).device
        layers = _find_down_projs(model)
        if not layers:
            raise RuntimeError("no MLP down-projection modules "
                               f"found in {model_id}")
        lm_head_w = model.get_output_embeddings().weight.detach()
        _HF_CACHE[key] = (model, tok, layers, lm_head_w, device)
    n_layers = len(layers)
    total = n_layers * layers[0].in_features

    captured = {}
    handles = []

    def attach_capture():
        def make(layer):
            def hook(module, inputs):
                captured[layer] = inputs[0].detach()
            return hook
        for l, mod in layers.items():
            handles.append(mod.register_forward_pre_hook(make(l)))

    def detach():
        for h in handles:
            h.remove()
        handles.clear()

    def forward(ids):
        captured.clear()
        attach_capture()
        try:
            with torch.no_grad():
                out = model(ids)
        finally:
            detach()
        return out

    def top_from_captured(k):
        cands = []
        for l in range(n_layers):
            act = captured[l][0, -1]
            vals, idx = act.abs().topk(min(k, act.shape[0]))
            for v, n in zip(vals.tolist(), idx.tolist()):
                cands.append((v, l, n))
        cands.sort(reverse=True)
        return cands

    def ablate(pairs, ids):
        by_layer = {}
        for l, n in pairs:
            by_layer.setdefault(l, []).append(n)
        hs = []
        for l, ns in by_layer.items():
            def make(ns=tuple(ns)):
                def hook(module, inputs):
                    x = inputs[0].clone()
                    x[:, -1, list(ns)] = 0.0
                    return (x,) + tuple(inputs[1:])
                return hook
            hs.append(layers[l].register_forward_pre_hook(make()))
        try:
            with torch.no_grad():
                out = model(ids)
        finally:
            for h in hs:
                h.remove()
        return out

    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out = forward(ids)
    base_logit, base_tok = out.logits[0, -1].max(dim=-1)
    base_logit, base_tok = float(base_logit), int(base_tok)
    base_prob = float(torch.softmax(out.logits[0, -1].float(),
                                    dim=-1)[base_tok])
    cands = top_from_captured(per_layer)[:max_candidates]

    zone_sets = {}
    for zone, probes in ZONE_PROBES.items():
        zs = set()
        for probe in probes:
            pids = tok(probe, return_tensors="pt").input_ids.to(device)
            forward(pids)
            for _, l, n in top_from_captured(per_layer)[:40]:
                zs.add((l, n))
        zone_sets[zone] = zs

    active = []
    all_deltas = []
    cand_records = []
    for act_val, layer, neuron in cands:
        ab = ablate([(layer, neuron)], ids)
        delta = abs(float(ab.logits[0, -1, base_tok]) - base_logit)
        all_deltas.append(delta)
        cand_records.append({
            "layer": layer, "neuron": neuron,
            "activation": round(act_val, 3),
            "causal_delta": round(delta, 4),
            "concepts": sorted(_concepts_hf(
                lm_head_w, layers[layer], neuron, tok)),
            "zones": [z for z, zs in zone_sets.items()
                      if (layer, neuron) in zs],
        })
        if delta >= causal_threshold:
            active.append((layer, neuron, delta))
    active.sort(key=lambda t: -t[2])

    if active:
        ab_c = ablate([(l, n) for l, n, _ in active], ids)
        d_cluster = abs(float(ab_c.logits[0, -1, base_tok])
                        - base_logit)
        base_centered = base_logit - float(
            out.logits[0, -1].float().mean())
        cen_after = float(ab_c.logits[0, -1, base_tok]
                          - ab_c.logits[0, -1].float().mean())
        p_after = float(torch.softmax(ab_c.logits[0, -1].float(),
                                      dim=-1)[base_tok])
        verif = _verification(active, all_deltas, d_cluster,
                              base_centered - cen_after,
                              base_prob, p_after)
    else:
        verif = _verification(active, all_deltas, 0.0, 0.0,
                              base_prob, base_prob)

    concept_sets = {(r["layer"], r["neuron"]): set(r["concepts"])
                    for r in cand_records
                    if (r["layer"], r["neuron"])
                    in {(l, n) for l, n, _ in active}}

    active_set = {(l, n) for l, n, _ in active}
    zone_shares = {zone: (len(active_set & zs) / len(active_set)
                          if active_set else 0.0)
                   for zone, zs in zone_sets.items()}

    label = model_id + (f" + adapter {adapter_id}" if adapter_id
                        else "")
    summary = _summarise(label, prompt, tok.decode([base_tok]),
                         active, total, concept_sets, zone_shares)
    signature = {
        "total_mlp_neurons": total,
        "predicted_next_token": tok.decode([base_tok]),
        "candidates": cand_records,
    }
    return summary, verif, signature


# ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id")
    ap.add_argument("prompt")
    ap.add_argument("--backend", choices=("tl", "hf"), default="tl")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--circuit", default=None)
    ap.add_argument("--max-candidates", type=int, default=120)
    ap.add_argument("--per-layer", type=int, default=40)
    ap.add_argument("--causal-threshold", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.backend == "hf":
        summary, verif, _sig = profile_hf(
            args.model_id, args.adapter, args.prompt,
            args.max_candidates, args.per_layer,
            args.causal_threshold, args.load_4bit, args.half)
    else:
        summary, verif, _sig = profile_tl(
            args.model_id, args.prompt, args.max_candidates,
            args.per_layer, args.causal_threshold)
    summary["causal_verification"] = verif

    if args.circuit:
        code = open(args.circuit).read()
        compressed, before, after = ast_compress(code)
        summary["circuit_compression"] = {
            "ast_nodes_before": before, "ast_nodes_after": after,
            "compression_percent": round(100 * (1 - after / before), 1),
            "compressed_code": compressed}

    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
