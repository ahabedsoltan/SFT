# Nemotron Math SFT — MCMC-Powered Fine-Tuning

This repository contains code for supervised fine-tuning **NVIDIA OpenMath-Nemotron-1.5B** using long-context **MCMC-sampled reasoning traces**.  
Training uses HuggingFace Transformers, optional LoRA, SDPA/FlashAttention2, and Weights & Biases logging.

---

## 📂 Repository Structure

```
.
├── main.py          # Full training script
├── utils.py         # Data loaders, formatting, tokenization, model loading
├── requirements.txt # Optional dependencies list
└── README.md
```

## 🚀 Features

- Supports **32k-token** context training
- Chat-style formatting via model's built-in chat template
- **Answer-only supervised training** (system/user tokens masked)
- Optional **LoRA adapters** for efficient fine-tuning
- Activation + gradient checkpointing for reduced memory usage
- FlashAttention2 or PyTorch SDPA selectable via config
- Automatic resume from the latest checkpoint
- Full hyperparameter logging with Weights & Biases


## 📊 Data Format

Training data is expected in `.jsonl` files.

Each example contains MCMC-sampled chat traces:

- User question inside  
  `<|im_start|>user ... <|im_end|>`
- Assistant answer + chain-of-thought inside  
  `<|im_start|>assistant ... <|im_end|>`

`utils.py` handles:
- extracting question/answer  
- formatting examples  
- tokenizing with answer masking  

---

## 🧠 Training

### Single-GPU

Run:

```python main.py```

### Multi-GPU Training (Recommended: PyTorch `torchrun`)

Run with 4 GPUs:

```torchrun --nproc_per_node=4 main.py```


### Effective batch size

effective_batch = per_device_batch_size × num_gpus × gradient_accumulation_steps

---

## ⚙️ Main Configuration Options (in `main.py`)

- **model_id** — default: `nvidia/OpenMath-Nemotron-1.5B`
- **use_lora** — enable/disable LoRA
- **max_seq_len** — default: 32,000
- **ATTN_IMPL** — `"flash_attention_2"` or `"sdpa"`
- **train_path**, **eval_path** — JSONL datasets  
- **ckpnts_path** — model checkpoints directory  
- **WANDB_PROJECT** — W&B project name  

---