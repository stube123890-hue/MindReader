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
DATA = "mindreader_train_v2.jsonl"
OUT = "MindReader-7B-v2"
MAX_LEN = 1536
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

total_steps = -(-len(features) // (2 * 8)) * 3
_warmup_steps = max(1, int(0.05 * total_steps))
print(f"[TRAIN] planned optimizer steps={total_steps}, "
      f"warmup_steps={_warmup_steps}", flush=True)
import transformers
print("[TRAIN] transformers version:",
      importlib.metadata.version("transformers"), flush=True)
_kwargs = dict(
    output_dir="mr7b_ckpt",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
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
    save_strategy="no",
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
trainer = Trainer(model=model, args=args, train_dataset=features,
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
sample = rows[0]["text"].split(ASSISTANT_MARK)[0] + ASSISTANT_MARK
ids = tok(sample, return_tensors="pt").to("cuda")
with torch.no_grad():
    out = ft.generate(**ids, max_new_tokens=600, do_sample=False,
                      pad_token_id=tok.pad_token_id)
gen = tok.decode(out[0][ids["input_ids"].shape[1]:],
                 skip_special_tokens=True)
m = re.search(r"```python\n(.*?)```", gen, re.S)
code = m.group(1) if m else gen
print("[SANITY] generated code (first 300 chars):", code[:300],
      flush=True)
try:
    ns = {}
    exec(code, ns)
    ok = callable(ns.get("circuit_logic"))
    res = ns["circuit_logic"](["The", " cat", " sat"]) if ok else None
    print(f"[SANITY] exec OK, circuit_logic callable={ok}, "
          f"sample output={res}", flush=True)
except Exception as e:
    print(f"[SANITY] exec FAILED: {type(e).__name__}: {e}", flush=True)
print(f"[ALL DONE] total {(time.time() - t0) / 60:.1f} min", flush=True)
