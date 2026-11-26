# MindReader

Reverse-engineering open-weights neural networks into human-readable, causally verified Python code.

MindReader mines transformer circuits (attention heads, MLP neurons, and composed multi-head circuits) from open-weights models, verifies each one causally, and decompiles it into a standalone Python program that reproduces the circuit's algorithm. The verified circuits form a training dataset, and a model fine-tuned on it — **MindReader-7B-v1** — learns to decompile circuits it has never seen.

## Dataset

**291 verified circuits across 16 models** — every entry passed causal ablation gates before admission:

- Behavioural fidelity ≥ 0.85 over ≥ 20 diverse prompts
- Ablation drop ≥ 0.10 (models < 250M params), ≥ 0.06 (250M–800M), ≥ 0.04 (> 800M); ≥ 0.25 for composed circuits ablated jointly
- Every `decompiled_python` program is self-contained and execution-tested

| File | Contents |
|---|---|
| `data/mindreader_dataset.jsonl` | Full dataset: 291 circuits (200 single, 55 composed, 21 family groups, 15 head groups) |
| `data/mindreader_14models.jsonl` | The 14-model sweep subset: 277 circuits |
| `data/blind_test.jsonl` | Held-out test set: 15 circuits mined from `google/gemma-2-2b` and `meta-llama/Llama-3.2-1B` (never used in training) |
| `data/benchmark_results.json` | Per-item blind benchmark grading |

Models mined: GPT-2 (small/medium/large), Pythia (160M–1.4B, 410M), Qwen2.5 (0.5B, 1.5B), SmolLM2 (360M, 1.7B), GPT-Neo (125M, 1.3B), OPT (1.3B), BLOOM-560M, Cerebras-GPT-590M.

Circuit classes: previous-token, induction, name-mover, bracket-matching, first-token-sink, factual-retrieval (MLP neurons), composed chains, and same-class head families.

## MindReader-7B-v1

QLoRA fine-tune of `Qwen/Qwen2.5-Coder-7B-Instruct` on the dataset (964 ChatML examples, completion-only loss, r=16, 3 epochs, final loss 0.037). Given a circuit's architecture metadata and activation signature, it outputs an executable `circuit_logic(tokens)` program reproducing the circuit's algorithm.

**Weights:** [MindReader-7B-v1 on Hugging Face](https://huggingface.co/stube123890/MindReader-7B-v1) (LoRA adapter, 161 MB); `model/` in this repo carries the adapter config and model card. The dataset is also on Hugging Face: [MindReader-10k](https://huggingface.co/datasets/stube123890/MindReader-10k).

## Blind benchmark

Baseline Qwen2.5-Coder-7B-Instruct vs MindReader-7B-v1 on the 15 held-out circuits (greedy decoding, 24-prompt behavioural battery per model):

| Rule type | n | Exec % (base → ours) | Rule % (base → ours) | Fidelity % (base → ours) |
|---|---|---|---|---|
| previous_token | 2 | 100 → 100 | 0 → 100 | 0 → 100 |
| induction | 5 | 100 → 100 | 0 → 0 | 0 → 0 |
| name_mover | 1 | 100 → 100 | 0 → 100 | 0 → 100 |
| factual_retrieval | 3 | 100 → 100 | 0 → 100 | 100 → 100 |
| composed | 2 | 100 → 100 | 0 → 100 | 0 → 100 |
| first_token_sink | 2 | 100 → 100 | 0 → 0 | 0 → 0 |
| **All** | **15** | **100 → 100** | **0 → 53** | **20 → 53** |

Known limitation: on unseen tokenizers the fine-tuned model systematically emits previous-token programs for induction and first-token-sink signatures — the clearest target for a v2 (more induction/sink diversity across tokenizers in training). The blind set contains no bracket-matching circuits; the mining scan surfaced none on the two held-out models.

## Pipeline

| Script | Purpose |
|---|---|
| `scripts/mindreader_sweep_worker.py` | Circuit miner: probing, causal ablation, family grouping, decompilation (TransformerLens) |
| `scripts/mindreader_prep_data.py` | Builds ChatML training examples from the dataset |
| `scripts/mindreader_train.py` | QLoRA fine-tuning |
| `scripts/mindreader_benchmark.py` | Blind benchmark: generation, execution, rule and fidelity grading |

Mining and training ran on dual T4 GPUs. Held-out benchmark models are guarded in the miner: they can only be mined with an explicit benchmark flag, and their circuits go to the test set only.

## License

MIT
