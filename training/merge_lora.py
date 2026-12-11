"""Merge a trained PEFT LoRA adapter into its base Qwen checkpoint."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HF_HOME = ROOT / ".hf_home"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HOME / "hub"))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model")
    parser.add_argument("--revision")
    parser.add_argument("--adapter", type=Path,
                        default=Path(__file__).parent / "output" / "qwen2.5-0.5b-style-lora")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "output" / "qwen2.5-0.5b-style-merged")
    args = parser.parse_args()

    manifest_path = args.adapter / "run_manifest.json"
    manifest = {}
    if manifest_path.exists():
        manifest = __import__("json").loads(manifest_path.read_text(encoding="utf-8"))
    base_model = args.base_model or manifest.get("base_model", str(ROOT / "models" / "qwen2.5-0.5b-instruct"))
    revision = args.revision or manifest.get(
        "base_model_revision", "2b01de6d1108f9b2b5e46a726aa678a359b6c03b"
    )
    dtype = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
             else torch.float16 if torch.cuda.is_available() else torch.float32)
    base = AutoModelForCausalLM.from_pretrained(
        base_model, revision=revision, torch_dtype=dtype,
        **({"device_map": "auto"} if torch.cuda.is_available() else {})
    )
    adapted = PeftModel.from_pretrained(base, args.adapter)
    merged = adapted.merge_and_unload()
    args.output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.output, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.output)
    print(f"Merged model saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
