"""Save the text half of a vision-language checkpoint (Qwen3.5) as a plain causal LM.

The trainer, the LoRA adapters and vLLM then agree on layer names, and no memory goes to the unused vision tower.

  python scripts/text_only.py Qwen/Qwen3.5-2B models/qwen3.5-2b-text
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

src, dst = sys.argv[1:3]
model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16)
try:
    model.generation_config = GenerationConfig.from_pretrained(src)
except OSError:
    pass  # the source has none; the model's defaults are saved instead
model.save_pretrained(dst)
AutoTokenizer.from_pretrained(src).save_pretrained(dst)
print("saved", type(model).__name__, "to", dst)
