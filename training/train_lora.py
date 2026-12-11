"""Locally fine-tune Qwen2.5-0.5B-Instruct with assistant-only LoRA loss.

The script expects training/style_sft.jsonl, with each line containing a
ChatML-like `messages` array (system, user, assistant). It writes a PEFT adapter.
By default it requires CUDA; CPU training can be explicitly enabled, but is very
slow and needs substantial free RAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

# Keep Hugging Face cache writes inside this project. The default user cache is
# not writable in some managed Windows environments.
ROOT = Path(__file__).resolve().parent
HF_HOME = ROOT / ".hf_home"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HOME / "hub"))

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


DEFAULT_DATA = ROOT / "style_sft.jsonl"
DEFAULT_OUTPUT = ROOT / "output" / "qwen2.5-0.5b-style-lora"
DEFAULT_MODEL = str(ROOT / "models" / "qwen2.5-0.5b-instruct")
DEFAULT_REVISION = "2b01de6d1108f9b2b5e46a726aa678a359b6c03b"


def check_resources(args: argparse.Namespace) -> None:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"CUDA device: {props.name}; VRAM: {props.total_memory / 2**30:.1f} GiB")
        if props.total_memory < 8 * 2**30 and not args.allow_low_vram:
            sys.exit("At least 8 GiB VRAM is recommended. Use --allow-low-vram to try anyway.")
    elif not args.allow_cpu:
        sys.exit("No CUDA GPU detected. CPU LoRA training is slow and memory hungry. "
                 "Run on a CUDA machine, or pass --allow-cpu only if you understand the cost.")
    else:
        try:
            import psutil
            available = psutil.virtual_memory().available / 2**30
            print(f"Available system RAM: {available:.1f} GiB")
            if available < 5.5:
                sys.exit("CPU training of the 0.5B model requires at least 5.5 GiB free RAM; free memory or use a CUDA machine.")
        except ImportError:
            print("Install psutil to check memory before CPU training.")


class LessonDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int):
        self.rows = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            messages = item.get("messages", [])
            if not messages or messages[-1].get("role") != "assistant":
                raise ValueError(f"Line {line_number}: expected assistant as final message")
            prompt_messages = messages[:-1]
            prompt_ids = tokenizer.apply_chat_template(
                prompt_messages, tokenize=True, add_generation_prompt=True
            )
            full_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
            # Labels before the assistant response are ignored; only the response
            # teaches the model, avoiding waste on reproducing the prompt.
            if len(full_ids) > max_length:
                full_ids = full_ids[:max_length]
            prompt_length = min(len(prompt_ids), len(full_ids))
            labels = [-100] * prompt_length + full_ids[prompt_length:]
            if not any(label != -100 for label in labels):
                raise ValueError(f"Line {line_number}: response was truncated; increase --max-length")
            self.rows.append({"input_ids": full_ids, "labels": labels})
        if not self.rows:
            raise ValueError(f"No training examples found in {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class CausalCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        max_len = max(len(x["input_ids"]) for x in features)
        pad = self.tokenizer.pad_token_id
        inputs, masks, labels = [], [], []
        for item in features:
            n = max_len - len(item["input_ids"])
            inputs.append(item["input_ids"] + [pad] * n)
            masks.append([1] * len(item["input_ids"]) + [0] * n)
            labels.append(item["labels"] + [-100] * n)
        return {
            "input_ids": torch.tensor(inputs, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION,
                        help="Immutable Hugging Face commit SHA for the base model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--load-in-4bit", action="store_true", help="QLoRA; requires CUDA and bitsandbytes")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--allow-low-vram", action="store_true")
    args = parser.parse_args()

    check_resources(args)
    if not args.data.exists():
        sys.exit(f"Training file not found: {args.data}")
    if args.load_in_4bit and not torch.cuda.is_available():
        sys.exit("--load-in-4bit requires CUDA.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs = {"torch_dtype": torch.bfloat16 if torch.cuda.is_available() and
                    torch.cuda.is_bf16_supported() else (torch.float16 if torch.cuda.is_available() else torch.float32)}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=model_kwargs["torch_dtype"],
        )
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, **model_kwargs)
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    dataset = LessonDataset(args.data, tokenizer, args.max_length)
    print(f"Loaded {len(dataset)} examples from {args.data}")
    training_args = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=2e-4, warmup_ratio=0.05, lr_scheduler_type="cosine",
        logging_steps=1, save_strategy="epoch", save_total_limit=2,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        optim="adamw_torch", report_to="none", remove_unused_columns=False,
        dataloader_pin_memory=torch.cuda.is_available(), seed=42, data_seed=42,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset,
                      data_collator=CausalCollator(tokenizer))
    trainer.train()
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    manifest = {
        "base_model": args.model,
        "base_model_revision": args.revision,
        "dataset_path": str(args.data.resolve()),
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "dataset_examples": len(dataset),
        "seed": 42,
        "epochs": args.epochs,
        "max_length": args.max_length,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "lora": {"rank": 16, "alpha": 32, "dropout": 0.05,
                 "target_modules": sorted(lora.target_modules)},
        "quantized_4bit": args.load_in_4bit,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "peft_version": __import__("peft").__version__,
        "accelerate_version": __import__("accelerate").__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (args.output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"LoRA adapter saved to: {args.output.resolve()}")
    print("This is an adapter, not a standalone Ollama model. Merge it with the base model before Ollama import.")


if __name__ == "__main__":
    main()
