# utils.py
import json
import re
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Any

from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import torch


def load_jsonl(path):
    path = Path(path)
    data = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def extract_answer_text(raw: str) -> str:
    """
    Extract EVERYTHING after <|im_start|>assistant up to <|im_end|>,
    including <think>...</think> (chain-of-thought) and visible solution.
    """
    s = raw.strip()

    if "<|im_start|>assistant" in s:
        # Take everything after the FIRST assistant block
        s = s.split("<|im_start|>assistant", 1)[1]
        # Cut at the first im_end after that
        if "<|im_end|>" in s:
            s = s.split("<|im_end|>", 1)[0]

    # IMPORTANT: we NO LONGER strip <think>...</think>
    return s.strip()


def extract_user_text(raw: str) -> str:
    """
    Extract the user content between <|im_start|>user ... <|im_end|>.
    """
    s = raw.strip()

    if "<|im_start|>user" in s:
        s = s.split("<|im_start|>user", 1)[1]
        if "<|im_end|>" in s:
            s = s.split("<|im_end|>", 1)[0]

    return s.strip()


def format_example(example, answer_key: str = "mcmc_completion"):
    raw = example[answer_key]

    q = extract_user_text(raw)      # user question from mcmc_completion
    a = extract_answer_text(raw)    # assistant answer + CoT from mcmc_completion

    return {"question": q, "answer": a}


def load_model(
    model_id: str,
    use_lora: bool = True,
    attn_implementation: str = "flash_attention_2",
):
    """
    Load base model; optionally wrap with LoRA.
    Also wires through FlashAttention2 / SDPA via `attn_implementation`.

    `attn_implementation` options (HF >= ~4.38):
      - "flash_attention_2": requires flash-attn installed + SM80+ GPU
      - "sdpa": uses PyTorch SDPA kernels
      - "eager": vanilla attention (slow, more memory)
    """
    # If flash-attn isn't installed, you can fallback to sdpa by changing
    # the default in main.py or adding a small try/except here if you like.
    if use_lora:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            device_map="auto",
        )

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "up_proj", "down_proj",
            ],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_config)
        print(">> Using LoRA (bf16 base, FlashAttention/SDPA)")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            # device_map can be set to "auto" if you want HF to shard across GPUs:
            # device_map="auto",
        )
        print(">> Using full-model fine-tuning (bf16, FlashAttention/SDPA)")

    return model


def tokenize_with_answer_mask(tokenizer, question, answer, max_seq_len):
    """
    Use the model's chat template and *only* supervise the assistant's answer
    tokens (not the system/user turns, and not the assistant header stub).

    Desired full text:

      <|im_start|>system
      <|im_end|>
      <|im_start|>user
      <question><|im_end|>
      <|im_start|>assistant
      <answer><|im_end|>

    Training-time prompt matches inference-time prompt created by build_prompt():
      system + user + assistant-start stub.
    """
    q = question.strip()
    a = answer.strip()

    # 1) Prompt used at INFERENCE:
    #    system + user + assistant-start stub
    prompt_messages = [
        {"role": "system", "content": ""},
        {"role": "user",   "content": q},
    ]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,   # includes "<|im_start|>assistant"
    )

    # 2) Full messages with the actual assistant answer
    full_messages = [
        {"role": "system",    "content": ""},
        {"role": "user",      "content": q},
        {"role": "assistant", "content": a},
    ]
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    # 3) Tokenize both with the same settings
    prompt_enc = tokenizer(
        prompt_text,
        max_length=max_seq_len,
        truncation=True,
        padding=False,
    )
    full_enc = tokenizer(
        full_text,
        max_length=max_seq_len,
        truncation=True,
        padding=False,
    )

    input_ids = full_enc["input_ids"]
    prefix_len = len(prompt_enc["input_ids"])

    # Edge case: if truncation cut off the answer entirely
    if prefix_len >= len(input_ids):
        labels = [-100] * len(input_ids)
        full_enc["labels"] = labels
        return full_enc

    # 4) Build labels: mask prompt (system+user+assistant stub), supervise answer
    labels = [-100] * len(input_ids)
    for i in range(prefix_len, len(labels)):
        labels[i] = input_ids[i]

    full_enc["labels"] = labels
    return full_enc


@dataclass
class SupervisedDataCollator:
    tokenizer: Any
    label_pad_token_id: int = -100

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Extract labels and remove them from features (so tokenizer.pad ignores them)
        labels = [f["labels"] for f in features]
        for f in features:
            f.pop("labels")

        # Let the tokenizer handle padding for input_ids/attention_mask/etc.
        batch = self.tokenizer.pad(
            features,
            padding=True,          # dynamic padding to max length in batch
            return_tensors="pt",
        )

        # Now pad labels to the same length as input_ids
        max_len = batch["input_ids"].size(1)
        padded_labels = []
        for l in labels:
            l = list(l)
            pad_len = max_len - len(l)
            padded_labels.append(l + [self.label_pad_token_id] * pad_len)

        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch
