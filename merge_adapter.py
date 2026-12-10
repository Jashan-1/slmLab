"""Step 3: merge the LoRA adapter from Colab into the base model (bf16), ready for MLX conversion.

    hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B
    python merge_adapter.py qwen35_tools_lora models/Qwen3.5-4B-tools-sft
    mlx_lm convert --hf-path models/Qwen3.5-4B-tools-sft --mlx-path models/Qwen3.5-4B-tools-sft-mlx-8bit -q --q-bits 8
"""

import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("models/Qwen3.5-4B")

adapter, out = sys.argv[1], Path(sys.argv[2])
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16), adapter)
print("LoRA modules attached:", sum(1 for k, _ in model.named_modules() if k.endswith("lora_A")))
model.merge_and_unload().save_pretrained(out)
AutoTokenizer.from_pretrained(BASE).save_pretrained(out)
for f in BASE.glob("*.json"):  # processor/chat-template configs the merge doesn't write; never the base's weight index
    if f.name != "model.safetensors.index.json" and not (out / f.name).exists():
        shutil.copy(f, out)
print("merged into", out)
