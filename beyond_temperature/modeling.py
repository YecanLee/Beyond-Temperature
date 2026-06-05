"""
Model loading and generation helpers.

Consolidates the model/tokenizer loading, PEFT-adapter detection, quantization
config, and the small generation helpers that were duplicated across the
runner and experiment scripts.
"""

import copy
import logging
import os
from typing import Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftConfig, PeftModel

logger = logging.getLogger(__name__)

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_dtype(torch_dtype: str) -> torch.dtype:
    return DTYPE_MAP.get(torch_dtype, torch.bfloat16)


def build_quantization_config(load_in_4bit: bool = False, load_in_8bit: bool = False,
                              compute_dtype: str = "bfloat16", quant_type: str = "nf4",
                              use_double_quant: bool = True) -> Optional[BitsAndBytesConfig]:
    """Build a ``BitsAndBytesConfig`` for 4-/8-bit loading, or ``None`` for full precision."""
    if load_in_4bit and load_in_8bit:
        raise ValueError("Only one of load_in_4bit or load_in_8bit can be enabled.")
    if not load_in_4bit and not load_in_8bit:
        return None
    if load_in_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=resolve_dtype(compute_dtype),
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_use_double_quant=use_double_quant,
        )
    return BitsAndBytesConfig(load_in_8bit=True)


def is_peft_checkpoint(path: str) -> bool:
    """Whether ``path`` looks like a saved PEFT/LoRA adapter directory."""
    if not os.path.isdir(path):
        return False
    return any(
        os.path.isfile(os.path.join(path, f))
        for f in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
    )


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_models(original_model_name: str, hyperfitted_model_path: str,
                torch_dtype: str = "bfloat16", device: str = "cuda",
                load_in_4bit: bool = False, load_in_8bit: bool = False,
                bnb_4bit_compute_dtype: str = "bfloat16", bnb_4bit_quant_type: str = "nf4",
                bnb_4bit_use_double_quant: bool = True) -> Tuple[object, object, object]:
    """Load the original and hyperfitted models plus a shared tokenizer.

    The hyperfitted path may be a full checkpoint or a PEFT adapter directory
    (auto-detected and wrapped onto the appropriate base model).
    """
    dtype = resolve_dtype(torch_dtype)
    quantization_config = build_quantization_config(
        load_in_4bit, load_in_8bit, bnb_4bit_compute_dtype,
        bnb_4bit_quant_type, bnb_4bit_use_double_quant,
    )

    tokenizer = load_tokenizer(original_model_name)

    logger.info(f"Loading original model: {original_model_name}")
    original_model = AutoModelForCausalLM.from_pretrained(
        original_model_name, torch_dtype=dtype, device_map="auto",
        quantization_config=quantization_config, trust_remote_code=True,
    )

    logger.info(f"Loading hyperfitted model: {hyperfitted_model_path}")
    if is_peft_checkpoint(hyperfitted_model_path):
        peft_config = PeftConfig.from_pretrained(hyperfitted_model_path)
        base_name = peft_config.base_model_name_or_path or original_model_name
        logger.info(f"Detected PEFT adapter; loading base model: {base_name}")
        base = AutoModelForCausalLM.from_pretrained(
            base_name, torch_dtype=dtype, device_map="auto",
            quantization_config=quantization_config, trust_remote_code=True,
        )
        hyperfitted_model = PeftModel.from_pretrained(base, hyperfitted_model_path,
                                                      is_trainable=False)
    else:
        hyperfitted_model = AutoModelForCausalLM.from_pretrained(
            hyperfitted_model_path, torch_dtype=dtype, device_map="auto",
            quantization_config=quantization_config, trust_remote_code=True,
        )

    return original_model, hyperfitted_model, tokenizer


def build_generation_config(model, max_length: Optional[int] = None,
                            max_new_tokens: Optional[int] = None):
    """Return a copy of the model's generation config with length overrides.

    Pass exactly one of ``max_length`` (total length) or ``max_new_tokens``
    (continuation length). The other is set to ``None`` to avoid conflicts.
    """
    gc = copy.deepcopy(model.generation_config)
    gc.max_length = max_length
    gc.max_new_tokens = max_new_tokens
    return gc


def generate_greedy(model, tokenizer, prompt: str, max_new_tokens: int = 224,
                    device: str = "cuda"):
    """Greedy-decode a continuation and return only the new token ids."""
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    model.eval()
    with torch.no_grad():
        out = model.generate(
            input_ids, attention_mask=attn,
            generation_config=build_generation_config(model, max_new_tokens=max_new_tokens),
            do_sample=False, pad_token_id=tokenizer.eos_token_id,
        )
    return out[0].tolist()[input_ids.shape[1]:]
