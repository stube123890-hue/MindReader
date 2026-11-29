"""MindReader Phase 2: QLoRA fine-tune of Qwen2.5-Coder-7B-Instruct.

Reads mindreader_train.jsonl (ChatML text + metadata) from the working
directory, trains completion-only (labels masked outside the assistant
span), saves the LoRA adapter as MindReader-7B-v2, then runs a
generation + exec() sanity check with the adapter loaded.
"""
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time

def _ensure(pkg, import_name=None):
    try:
        __import__(import_name or pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "-q", pkg])

_ensure("peft")
_ensure("bitsandbytes")
_ensure("accelerate")

import torch
from peft import LoraConfig, PeftModel, get_peft_model, \
    prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, \
    BitsAndBytesConfig, Trainer, TrainingArguments

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
DATA = "mindreader_train_v3_combined.jsonl"
OUT = "MindReader-7B-v3"
MAX_LEN = 3584
ASSISTANT_MARK = "<|im_start|>assistant\n"

t0 = time.time()
rows = [json.loads(l) for l in open(DATA) if l.strip()]
print(f"[DATA] {len(rows)} training examples", flush=True)

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

features, dropped = [], 0
for r in rows:
    text = r["text"]
    p_len = len(tok(text.split(ASSISTANT_MARK)[0] + ASSISTANT_MARK,
                    add_special_tokens=False)["input_ids"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > MAX_LEN:
        dropped += 1
        continue
    labels = [-100] * min(p_len, len(ids)) + ids[min(p_len, len(ids)):]
    features.append({"input_ids": ids, "labels": labels})
print(f"[DATA] {len(features)} usable, {dropped} dropped (> {MAX_LEN} "
      f"tokens)", flush=True)


def collate(batch):
    maxlen = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    input_ids, labels, attn = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad] * (maxlen - n))
        labels.append(b["labels"] + [-100] * (maxlen - n))
        attn.append([1] * n + [0] * (maxlen - n))
    return {"input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn)}


def _resolve_trunk_head(model):
    """Walk _modules chains (Peft wrapper -> causal LM) and
    return (trunk, lm_head). Verified locally against
    transformers 5.x + peft: the sliced loss below reproduces
    the standard loss exactly (diff 0.0)."""
    m, seen = model, 0
    while m is not None and seen < 6:
        seen += 1
        mods = getattr(m, "__dict__", {}).get("_modules", {})
        if "lm_head" in mods and "model" in mods:
            return mods["model"], mods["lm_head"]
        m = (mods.get("model") or mods.get("base_model")
             or mods.get("module"))
    raise RuntimeError("could not resolve trunk / lm_head")


class SlicedTrainer(Trainer):
    """Trainer whose loss applies lm_head ONLY to positions
    that predict a target token. The standard loss materialises
    fp32 logits for every position (seq x 151,936 vocab) —
    that upcast is what OOM'd both previous runs. The sliced
    loss is mathematically identical (completion-only labels
    are already -100 outside the assistant span)."""

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        trunk, lm_head = _resolve_trunk_head(model)
        h = trunk(input_ids=inputs["input_ids"],
                  attention_mask=inputs["attention_mask"],
                  use_cache=False).last_hidden_state
        labels = inputs["labels"]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        # device_map="auto" splits the model: inputs/labels sit
        # on cuda:0 while the trunk output (and possibly the
        # head) live on cuda:1 — align every tensor explicitly.
        hsel = h[:, :-1][mask.to(h.device)]
        dev = lm_head.weight.device
        logits = lm_head(hsel.to(dev)).float()
        targets = shift_labels[mask].to(dev)
        loss_sum = torch.nn.functional.cross_entropy(
            logits, targets, reduction="sum")
        denom = (num_items_in_batch if num_items_in_batch
                 is not None else mask.sum())
        if torch.is_tensor(denom):
            denom = denom.to(loss_sum.device)
        # Trainer (transformers 5.x) requires the loss on the
        # inputs' device (cuda:0); the head may live on cuda:1.
        # The cross-device copy is differentiable.
        return (loss_sum / denom).to(labels.device)


bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=bnb, device_map="auto",
    torch_dtype=torch.float16)
model = prepare_model_for_kbit_training(model)
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()

import inspect

total_steps = -(-len(features) // (1 * 16)) * 3
_warmup_steps = max(1, int(0.05 * total_steps))
print(f"[TRAIN] planned optimizer steps={total_steps}, "
      f"warmup_steps={_warmup_steps}", flush=True)
import transformers
print("[TRAIN] transformers version:",
      importlib.metadata.version("transformers"), flush=True)
_kwargs = dict(
    output_dir="mr7b_ckpt",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    num_train_epochs=3,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    warmup_steps=_warmup_steps,
    fp16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="paged_adamw_8bit",
    logging_steps=10,
    save_strategy="steps", save_steps=100, save_total_limit=2,
    report_to=[],
    seed=20261126,
)
_supported = set(inspect.signature(
    TrainingArguments.__init__).parameters)
_dropped = [k for k in _kwargs if k not in _supported]
_kwargs = {k: v for k, v in _kwargs.items() if k in _supported}
if "warmup_ratio" not in _kwargs and "warmup_steps" in _kwargs:
    pass  # warmup_steps already carries the 5% warmup
elif "warmup_ratio" in _kwargs:
    _kwargs.pop("warmup_steps", None)
print(f"[TRAIN] TrainingArguments dropped unsupported kwargs: "
      f"{_dropped}", flush=True)
args = TrainingArguments(**_kwargs)
print(f"[TRAIN] per_device_batch={args.per_device_train_batch_size} "
      f"grad_accum={args.gradient_accumulation_steps} "
      f"epochs={args.num_train_epochs} "
      f"max_feature_len={max(len(f['input_ids']) for f in features)}",
      flush=True)
_trunk, _head = _resolve_trunk_head(model)
print(f"[TRAIN] sliced loss resolved: trunk="
      f"{type(_trunk).__name__} head={tuple(_head.weight.shape)}",
      flush=True)
trainer = SlicedTrainer(model=model, args=args,
                        train_dataset=features,
                        data_collator=collate)
trainer.train()
print(f"[TRAIN] done in {(time.time() - t0) / 60:.1f} min", flush=True)

model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print(f"[SAVE] adapter -> {OUT}: {os.listdir(OUT)}", flush=True)

# ---- sanity check: fresh load, generate, exec -------------------------
del model, trainer
torch.cuda.empty_cache()
base = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=bnb, device_map="auto",
    torch_dtype=torch.float16)
ft = PeftModel.from_pretrained(base, OUT)
ft.eval()
def _sanity(row, fn_name, call, max_new=900):
    sample = row["text"].split(ASSISTANT_MARK)[0] + ASSISTANT_MARK
    ids = tok(sample, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = ft.generate(**ids, max_new_tokens=max_new,
                          do_sample=False,
                          pad_token_id=tok.pad_token_id)
    gen = tok.decode(out[0][ids["input_ids"].shape[1]:],
                     skip_special_tokens=True)
    m = re.search(r"```python\n(.*?)```", gen, re.S)
    code = m.group(1) if m else gen
    print(f"[SANITY:{fn_name}] code (first 200 chars):",
          code[:200], flush=True)
    try:
        ns = {}
        exec(code, ns)
        ok = callable(ns.get(fn_name))
        res = call(ns[fn_name]) if ok else None
        print(f"[SANITY:{fn_name}] exec OK, callable={ok}, "
              f"sample output={str(res)[:200]}", flush=True)
    except Exception as e:
        print(f"[SANITY:{fn_name}] exec FAILED: "
              f"{type(e).__name__}: {e}", flush=True)


_circ = next((r for r in rows
              if r.get("rule_class") != "neuron_profile"), None)
if _circ is not None:
    _sanity(_circ, "circuit_logic",
            lambda f: f(["The", " cat", " sat"]), max_new=600)
_prof = next((r for r in rows
              if r.get("rule_class") == "neuron_profile"), None)
if _prof is not None:
    _sanity(_prof, "neuron_profile", lambda f: f())
print(f"[ALL DONE] total {(time.time() - t0) / 60:.1f} min", flush=True)
