# MindReader

Reverse-engineering open-weights neural networks into human-readable, causally verified Python code.

MindReader mines transformer circuits (attention heads, MLP neurons, and composed multi-head circuits) from open-weights models, verifies each one causally, and decompiles it into a standalone Python program that reproduces the circuit's algorithm. The verified circuits form a training dataset, and a model fine-tuned on it — **MindReader-7B-v2** — learns to decompile circuits it has never seen.

## Dataset — v2.0

**567 verified circuits across 26 models** — every entry passed causal ablation gates before admission:

- Behavioural fidelity ≥ 0.85 over ≥ 20 diverse prompts
- Ablation drop ≥ 0.10 (models < 250M params), ≥ 0.06 (250M–800M), ≥ 0.04 (> 800M); ≥ 0.25 for composed circuits ablated jointly
- Every `decompiled_python` program is self-contained and execution-tested
- Every attention circuit carries `attention_pattern_stats` (previous-token, induction-nearest, induction-first, first-token-sink scores)

| File | Contents |
|---|---|
| `data/mindreader_dataset_v2.jsonl` | Full dataset: 567 circuits (397 single, 98 composed, 43 family groups, 29 head groups) |
| `data/blind_test_v2.jsonl` | Held-out test set: 40 circuits from 4 unseen architectures (never used in training) |
| `data/benchmark_results_v2.json` | Per-item blind benchmark grading |

Models mined: GPT-2 (small/medium/large), Pythia (160M–2.8B, 410M), Qwen2.5 (0.5B, 1.5B, 3B, Math-1.5B, Coder-1.5B-Instruct, plus 0.5B/1.5B-Instruct), SmolLM2 (360M, 1.7B, plus both Instruct versions), GPT-Neo (125M, 1.3B), OPT (350M, 1.3B), BLOOM (560M, 1B1), Cerebras-GPT-590M, DeepSeek-R1-Distill-Qwen-1.5B.

Circuit classes (397 single circuits): bracket-matching (196), previous-token (68), induction (61), factual-retrieval (39, MLP neurons), name-mover (25), step-transition (4), first-token-sink (2), copy-suppression (2) — plus 98 composed chains, 43 family groups and 29 head groups on top of the singles. No number-comparison or negation-switch circuit passed the gates in v2 — the probe diagnostics show negation candidates peaked at 0.290 against the 0.30 attempt threshold, and the only two negation attempts ever failed fidelity (0.62 and 0.38 vs the 0.85 bar).

## MindReader-7B-v2

QLoRA fine-tune of `Qwen/Qwen2.5-Coder-7B-Instruct` on the v2 dataset (1,871 ChatML examples: 3x input-side augmentation with shuffled examples and ±0.004 / ±0.003 jitter, plus a 4th copy for rare classes; completion-only loss, r=16, 3 epochs). Given a circuit's architecture metadata and activation signature — including `attention_pattern_stats` — it outputs an executable `circuit_logic(tokens)` program reproducing the circuit's algorithm.

**Weights:** [MindReader-7B-v2 on Hugging Face](https://huggingface.co/stube123890/MindReader-7B-v2) (LoRA adapter); `model/` in this repo carries the adapter config and model card. The dataset is also on Hugging Face: [MindReader-10k](https://huggingface.co/datasets/stube123890/MindReader-10k).

## Blind benchmark

Baseline Qwen2.5-Coder-7B-Instruct vs MindReader-7B-v2 Pass@1 (greedy) vs MindReader-7B-v2 + Causal MCTS Pass@4 (greedy rollout + up to 3 verifier-scored rollouts, best selected), on the 40-circuit blind set across 4 unseen architectures, plus the original 15-circuit Llama/Gemma suite for a direct v1 → v2 comparison.

> | Suite | n | Exec % (base → v2 → v2+MCTS) | Rule % (base → v2 → v2+MCTS) | Fidelity % (base → v2 → v2+MCTS) |
> |---|---|---|---|---|
> | Original 15 (Llama + Gemma) | 15 | 100 → 100 → 100 | 100 → 100 → 100 | 100 → 100 → 100 |
> | Full blind set (4 architectures) | 40 | 98 → 98 → 100 | 95 → 95 → 98 | 98 → 98 → 100 |
>
> v1 reference: on the 15-circuit suite, rule identification 0% → 53% and fidelity pass 20% → 53%. In v2 the same suite saturates: `attention_pattern_stats` in the signature fix v1's systematic blind spot outright — induction and first_token_sink go from 0% to 100% for every contender, the base model included, which says the v1 failure was information missing from the prompt, not model capacity. On the full 40-circuit set the fine-tune and the base model tie at greedy; the separation comes from Causal MCTS, whose verifier-scored rollouts rescue the residual failures (an OLMo factual-retrieval neuron whose greedy program does not execute) and lift the full set to 100% exec / 100% fidelity. One rule remains unsolved for every contender: the single copy_suppression circuit is behaviourally reproduced (fidelity 1.0) but labelled induction — the mirror-image ambiguity.

Blind set by architecture: Llama-3.2-1B (8), gemma-2-2b (7), OLMo-2-0425-1B-Instruct (11), StableLM-2-Zephyr-1.6B (14). The original 15 Llama/Gemma circuits are untouched for the apples-to-apples comparison.

Known limitation: Phi-3.5-mini-instruct was attempted as a 5th blind architecture and is a documented miss — the TransformerLens bridge holds ~14.4 GB of the 14.56 GB T4 before probing starts, so the forward pass itself OOMs; no cache-side fix can save it on this hardware. A tokenizer quirk was also found and fixed along the way (Phi's space token decodes as an empty string, which first broke the probe pools).

## Pipeline

| Script | Purpose |
|---|---|
| `scripts/mindreader_v2_expansion.py` | v2 miner: probing, causal ablation, family grouping, decompilation, `attention_pattern_stats` (TransformerLens) |
| `scripts/mindreader_prep_data_v2.py` | Builds ChatML training examples from the v2 dataset |
| `scripts/mindreader_train_v2.py` | QLoRA fine-tuning |
| `scripts/mindreader_benchmark_v2.py` | Blind benchmark: generation, execution, rule and fidelity grading, Causal MCTS |

Mining and training ran on dual T4 GPUs. Held-out benchmark models are guarded in the miner: they can only be mined with an explicit benchmark flag, and their circuits go to the test set only.

## License

MIT

## v3.0 datasets (model pending)

Two additions on top of v2.0:

**ablation_polarity on every circuit.** Every circuit in `mindreader_dataset_v3.jsonl` (567) and `blind_test_v3.jsonl` (40) now carries `brain_signature.ablation_polarity` — `"excitatory"` when ablating the component drops the target behaviour, `"inhibitory"` when it raises it. This is the signal that separates copy-suppression heads from induction heads — the one systematic miss in the v2 blind benchmark. Counts: 565 excitatory / 2 inhibitory (train), 39 / 1 (blind).

**Neuron profiler records.** `neuron_profiler_v3.jsonl` (113 records, 5 training models) and `neuron_profiler_blind_v3.jsonl` (96 records, 4 held-out architectures, zero training overlap). For each prompt: the causally verified set of active MLP neurons — every reported neuron individually moves the target logit by at least 0.1 when ablated, and a cluster is kept only if it passes an additive-coverage (>= 0.85) or centered-logit impact test — plus a 4-metric profile: active scale, shared consensus concepts, per-neuron unique contributions, and dormant zones (refusal / arithmetic / factual lookup). Prompts span reasoning, math, factual recall, negation, refusal/safety and multi-concept queries (209 records in total).

**Model status, honestly.** MindReader-7B-v3 (QLoRA on the combined circuit + profiler data, 2,174 pairs) trained to step 383/408 with loss 1.341 -> 0.0267 — then the Kaggle session hit its 12-hour cap and the adapter was lost before it could be downloaded. The retrain is scheduled for when the GPU quota resets, and the blind evaluation (circuit Suite B + the profiler blind set) will be published with the model. The v3 data above is final and does not change with the retrain.
