# main.py
from datasets import Dataset
from utils import *
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
import torch
import os
import ipdb
import wandb  # NEW

# -----------------------------
# Config
# -----------------------------
base_path = "/home/abedsol1/amir/"
train_path = base_path + "mcmc_power_sampling_AIME_steps2_blocks16_temp1.0_tokens32000_batch40_20251117_063336.jsonl"
eval_path  = base_path + "AIME2025_all.jsonl"
ckpnts_path = base_path + "nemotron-math-BS8"

model_id    = "nvidia/OpenMath-Nemotron-1.5B"
use_lora    = False
max_seq_len = 32_000   

# Choose attention implementation:
#   "flash_attention_2" -> requires flash-attn installed + compatible GPU
#   "sdpa"              -> PyTorch SDPA (safer fallback, still memory efficient)
ATTN_IMPL = "sdpa"

# -----------------------------
# Tokenizer (no extra special tokens)
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
print(f"Loaded tokenizer. Vocab size = {len(tokenizer)}")

# -----------------------------
# Load raw data
# -----------------------------
train_list = load_jsonl(train_path)
# eval_list  = load_jsonl(eval_path)

train_ds = Dataset.from_list(train_list)
# eval_ds  = Dataset.from_list(eval_list)

# -----------------------------
# Format into (question, answer)
# -----------------------------
# format_example (in utils.py) should return {"question": q, "answer": a}
train_text_ds = train_ds.map(
    lambda ex: format_example(ex, answer_key="mcmc_completion"),
    desc="Formatting TRAIN examples (mcmc_completion)",
)

# eval_text_ds = eval_ds.map(
#     lambda ex: format_example(tokenizer, ex, answer_key="answer"),
#     desc="Formatting EVAL examples (AIME2025 answer)",
# )

print("TRAIN columns:", train_text_ds.column_names)
# print("EVAL columns:", eval_text_ds.column_names)

# -----------------------------
# Tokenize -> input_ids, labels (mask prompt, train on answer)
# -----------------------------
from utils import tokenize_with_answer_mask

def tokenize_function(examples):
    return tokenize_with_answer_mask(
        tokenizer,
        examples["question"],
        examples["answer"],
        max_seq_len=max_seq_len,
    )

train_tok = train_text_ds.map(
    tokenize_function,
    batched=False,
    remove_columns=train_text_ds.column_names,  # drops question, answer
    desc="Tokenizing TRAIN",
)

# eval_tok = eval_text_ds.map(
#     tokenize_function,
#     batched=False,
#     remove_columns=eval_text_ds.column_names,
#     desc="Tokenizing EVAL",
# )




from utils import SupervisedDataCollator
data_collator = SupervisedDataCollator(tokenizer=tokenizer, label_pad_token_id=-100)


# -----------------------------
# Model
# -----------------------------
model = load_model(
    model_id=model_id,
    use_lora=use_lora,
    attn_implementation=ATTN_IMPL,
)

# Set pad token & disable KV cache
model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False   # recommended for training

# Full activation checkpointing (gradient checkpointing at module level)
# `use_reentrant=False` is recommended for newer PyTorch/HF.
if hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

num_gpus = torch.cuda.device_count()
print(f"Detected {num_gpus} CUDA device(s).")

# -----------------------------
# Training args
# -----------------------------
os.environ["WANDB_PROJECT"] = "nemotron-math-sft2"

training_args = TrainingArguments(
    output_dir=ckpnts_path,

    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,   # effective batch = batch * gpus * grad_accum

    num_train_epochs=100,
    learning_rate=1e-4,
    bf16=True,                       # assumes A100/H100; set to False if not
    logging_steps=1,

    save_strategy="steps",
    save_steps=20,
    save_total_limit=5000,

    warmup_ratio=0.03,
    weight_decay=0.01,
    lr_scheduler_type="cosine",

    # HF-level gradient checkpointing (pairs with the call above)
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},

    ddp_find_unused_parameters=False,

    report_to=["wandb"],
    run_name="nemotron-mcmc-sft",
)

# -----------------------------
# W&B init with ALL hyperparameters
# -----------------------------
wandb_run = wandb.init(
    project=os.environ.get("WANDB_PROJECT", "nemotron-math-sft2"),
    name=training_args.run_name,
    config={
        # High-level script config
        "base_path": base_path,
        "train_path": train_path,
        "eval_path": eval_path,
        "ckpnts_path": ckpnts_path,
        "model_id": model_id,
        "use_lora": use_lora,
        "max_seq_len": max_seq_len,
        "ATTN_IMPL": ATTN_IMPL,
        "num_gpus": num_gpus,
        # All HF TrainingArguments
        **training_args.to_dict(),
    },
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    # eval_dataset=eval_tok,
    data_collator=data_collator,
)

# -----------------------------
# Train + final eval
# -----------------------------
from transformers.trainer_utils import get_last_checkpoint

last_checkpoint = None
if os.path.isdir(ckpnts_path):
    last_checkpoint = get_last_checkpoint(ckpnts_path)
    if last_checkpoint is not None:
        print(f"Resuming from checkpoint: {last_checkpoint}")
    else:
        print("No checkpoint found, training from scratch.")
else:
    print("Output dir does not exist, training from scratch.")

trainer.train(resume_from_checkpoint=last_checkpoint)


