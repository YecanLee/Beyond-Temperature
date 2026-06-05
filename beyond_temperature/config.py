"""
Canonical default hyperparameters for the Beyond-Temperature experiments.

These dataclasses document the settings used in the paper (Section 2.1) and
serve as a single source of truth for default values referenced by the CLI and
training scripts.
"""

from dataclasses import dataclass, field
from typing import List

# Primary analytical model used throughout the main text.
DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"

# Model suite used for the architectural-generalizability study (Section 2.2).
MODEL_SUITE = {
    "tinyllama": "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
    "llama3.2-3b": "meta-llama/Llama-3.2-3B",
    "gemma2-2b": "google/gemma-2-2b",
    "llama3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
}


@dataclass
class ModelConfig:
    """Configuration for model loading."""

    model_name: str = DEFAULT_MODEL
    torch_dtype: str = "bfloat16"  # or "float16" for older GPUs
    device_map: str = "auto"
    load_in_8bit: bool = False
    load_in_4bit: bool = False


@dataclass
class HyperfittingConfig:
    """Hyperfitting training protocol (paper Section 2.1)."""

    # Dataset
    dataset_name: str = "fiction-stories"
    num_samples: int = 2000
    sequence_length: int = 256

    # Training
    num_epochs: int = 260
    learning_rate: float = 1e-6
    batch_size: int = 8
    weight_decay: float = 0.0  # Paper explicitly uses no weight decay

    # Optimizer (Adam, paper settings)
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8

    # Gradient
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 50.0

    # Saving
    save_dir: str = "./checkpoints"


@dataclass
class LateStageLoRAConfig:
    """Late-Stage LoRA configuration (paper Section 5)."""

    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    # Restrict adaptation to the terminal "active zone" (e.g. last 5 layers).
    lora_target_layers: str = "last5"
    lora_bias: str = "none"


@dataclass
class GenerationConfig:
    """Text-generation defaults (greedy decoding by default)."""

    max_new_tokens: int = 224
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.0


@dataclass
class EvaluationConfig:
    """Evaluation protocol matching the paper."""

    num_eval_contexts: int = 300
    context_length: int = 32       # First 32 tokens used as context
    continuation_length: int = 224  # Generate 224 continuation tokens
    ttr_window: int = 96            # TTR computed on the last 96 tokens

    eval_datasets: List[str] = field(
        default_factory=lambda: ["wikitext", "fiction-stories", "bbc-news"]
    )
