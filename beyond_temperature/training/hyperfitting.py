"""
Hyperfitting trainer with full SFT, LoRA, and Late-Stage
LoRA support (Section 5).

The "hyper-saturation" protocol: train a small dataset (2,000 samples) for many
epochs to near-zero loss, with no weight decay. Late-Stage LoRA is obtained by
passing ``use_lora=True`` together with ``lora_target_layers="last5"``.
"""

import json
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

from ..data import (
    DATASET_CONFIGS,
    HyperfittingDataset,
    FixedSamplesDataset,
    RawTokenDataset,
    collate_fn,
    raw_collate_fn,
)
from ..modeling import build_quantization_config, resolve_dtype

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LoRA layer-targeting helpers
# ---------------------------------------------------------------------------
def _is_peft_model(model: nn.Module) -> bool:
    return isinstance(model, PeftModel) or hasattr(model, "peft_config")


def _iter_candidate_models(model: nn.Module):
    yield model
    if hasattr(model, "model"):
        yield model.model
    if hasattr(model, "base_model"):
        yield model.base_model
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        yield model.base_model.model


def _get_num_layers(model: nn.Module) -> Optional[int]:
    for candidate in _iter_candidate_models(model):
        if hasattr(candidate, "layers"):
            return len(candidate.layers)
        if hasattr(candidate, "h"):
            return len(candidate.h)
    return None


def _parse_lora_target_modules(target_modules: Optional[str]) -> List[str]:
    if not target_modules:
        return []
    if isinstance(target_modules, list):
        return [m for m in target_modules if m]
    return [m.strip() for m in target_modules.split(",") if m.strip()]


def _parse_lora_target_layers(layer_spec: Optional[str], num_layers: Optional[int]) -> Optional[List[int]]:
    if not layer_spec:
        return None
    if num_layers is None:
        logger.warning("Could not infer number of layers; ignoring lora_target_layers.")
        return None

    spec = layer_spec.strip().lower()
    if spec == "all":
        return list(range(num_layers))
    if spec.startswith("last"):
        count_str = spec[4:]
        if not count_str.isdigit():
            raise ValueError("lora_target_layers 'lastN' requires a numeric suffix, e.g. last8")
        count = int(count_str)
        if count <= 0:
            raise ValueError("lora_target_layers lastN must be positive")
        start = max(0, num_layers - count)
        return list(range(start, num_layers))

    layers: List[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_str, end_str = token.split("-", 1)
            start, end = int(start_str), int(end_str)
            if start > end:
                raise ValueError(f"Invalid layer range: {token}")
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(token))

    layers = sorted({layer for layer in layers if 0 <= layer < num_layers})
    if not layers:
        raise ValueError("lora_target_layers did not resolve to any valid layer indices")
    return layers


def _filter_lora_layers(model: nn.Module, allowed_layers: List[int]) -> None:
    """Freeze LoRA params outside ``allowed_layers`` (implements Late-Stage LoRA)."""
    allowed = set(allowed_layers)
    patterns = [
        r"model\.layers\.(\d+)\.",
        r"transformer\.h\.(\d+)\.",
        r"layers\.(\d+)\.",
        r"h\.(\d+)\.",
    ]
    filtered = 0
    for name, param in model.named_parameters():
        if "lora_" not in name:
            continue
        layer_idx = None
        for pattern in patterns:
            match = re.search(pattern, name)
            if match:
                layer_idx = int(match.group(1))
                break
        if layer_idx is not None and layer_idx not in allowed:
            param.requires_grad = False
            filtered += 1
    logger.info(f"LoRA layer filter applied; frozen {filtered} LoRA params")


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class HyperfittingTrainer:
    def __init__(self, model: nn.Module, tokenizer, train_dataset: Dataset,
                 learning_rate: float = 1e-6, batch_size: int = 8,
                 val_dataset: Optional[Dataset] = None, val_gen_dataset: Optional[Dataset] = None,
                 val_batch_size: int = 8, validation_freq: int = 250, gen_context_len: int = 32,
                 gen_max_length: Optional[int] = None, gen_ttr_window_size: int = 96,
                 num_epochs: int = 20, weight_decay: float = 0.0,
                 gradient_accumulation_steps: int = 1, max_grad_norm: float = 50.0,
                 save_dir: str = "./checkpoints", device: str = "cuda",
                 use_adam_8bit: bool = False):
        """
        Initialize the HyperfittingTrainer.

        Args:
            model: the model to train.
            tokenizer: the tokenizer.
            train_dataset: the training dataset.
            learning_rate: the learning rate.
            batch_size: the batch size.
            val_dataset: the validation dataset.
            val_gen_dataset: the generation validation dataset.
            val_batch_size: the validation batch size.
            validation_freq: the validation frequency.
            gen_context_len: the generation context length.
            gen_max_length: the generation maximum length.
            gen_ttr_window_size: the generation TTR window size.
            num_epochs: the number of epochs.
            weight_decay: the weight decay.
            gradient_accumulation_steps: the gradient accumulation steps.
            max_grad_norm: the maximum gradient norm.
            save_dir: the save directory.
            device: the device to use.
            use_adam_8bit: whether to use 8-bit Adam.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.val_gen_dataset = val_gen_dataset
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.validation_freq = validation_freq
        self.gen_context_len = gen_context_len
        self.gen_max_length = gen_max_length
        self.gen_ttr_window_size = gen_ttr_window_size
        self.num_epochs = num_epochs
        self.weight_decay = weight_decay
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.save_dir = save_dir
        self.device = device

        logger.info(f"Dataset size: {len(train_dataset)} samples")
        assert len(train_dataset) > 0, "Dataset is empty!"
        sample = train_dataset[0]
        logger.info(f"Sample input shape: {sample['input_ids'].shape}")
        logger.info(f"Sample label shape: {sample['labels'].shape}")

        self.train_dataloader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
            num_workers=4, pin_memory=True, drop_last=True,
        )
        logger.info(f"DataLoader batches: {len(self.train_dataloader)}")

        self.val_dataloader = None
        if self.val_dataset is not None and len(self.val_dataset) > 0:
            self.val_dataloader = DataLoader(
                self.val_dataset, batch_size=val_batch_size, shuffle=False, collate_fn=collate_fn,
                num_workers=4, pin_memory=True, drop_last=False,
            )
            logger.info(f"Val DataLoader batches: {len(self.val_dataloader)}")

        self.val_gen_dataloader = None
        if self.val_gen_dataset is not None and len(self.val_gen_dataset) > 0:
            self.val_gen_dataloader = DataLoader(
                self.val_gen_dataset, batch_size=val_batch_size, shuffle=False,
                collate_fn=raw_collate_fn, num_workers=4, pin_memory=True, drop_last=False,
            )
            logger.info(f"Val Gen DataLoader batches: {len(self.val_gen_dataloader)}")

        self.model.train()
        if not _is_peft_model(self.model):
            for param in self.model.parameters():
                param.requires_grad = True
        else:
            try:
                self.model.print_trainable_parameters()
            except Exception:
                logger.info("LoRA model loaded; using trainable parameters from PEFT configuration.")

        # Optimizer as in the paper (Adam, no weight decay). Optional 8-bit Adam
        # for memory-constrained full SFT (e.g. larger models on AG News).
        if use_adam_8bit:
            import bitsandbytes as bnb
            self.optimizer = bnb.optim.Adam8bit(
                model.parameters(), lr=learning_rate, betas=(0.9, 0.999),
                eps=1e-8, weight_decay=weight_decay,
            )
            logger.info("Using 8-bit Adam optimizer")
        else:
            self.optimizer = torch.optim.Adam(
                model.parameters(), lr=learning_rate, betas=(0.9, 0.999),
                eps=1e-8, weight_decay=weight_decay,
            )

        self.training_history = {
            "epoch": [], "train_loss": [], "learning_rate": [], "grad_norm": [], "validation": [],
        }
        os.makedirs(save_dir, exist_ok=True)

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, float]:
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        logits = self.model(input_ids).logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
        return loss, torch.exp(loss).item()

    def _validate_model(self) -> Tuple[float, float]:
        """
        Compute validation loss and entropy (paper Figure 2).

        Args:
            self: the HyperfittingTrainer instance.

        Returns:
            A tuple containing the validation loss and entropy.
        """
        if self.val_dataloader is None:
            logger.info("No validation dataset provided, defaulting to 0.0")
            return 0.0, 0.0

        self.model.eval()
        total_loss = total_entropy = 0.0
        num_batches = 0
        with torch.inference_mode():
            for batch in tqdm(self.val_dataloader, desc="Validation"):
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)
                logits = self.model(input_ids).logits
                total_loss += F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1)).item()
                probs = F.softmax(logits, dim=-1)
                total_entropy += (-torch.sum(probs * torch.log(probs + 1e-9), dim=-1).mean()).item()
                num_batches += 1
        return (total_loss / num_batches if num_batches else 0.0,
                total_entropy / num_batches if num_batches else 0.0)

    def _generation_validation(self) -> Tuple[float, List[Dict[str, str]]]:
        """
        Compute TTR on greedy continuations and return example generations.

        Args:
            self: the HyperfittingTrainer instance.

        Returns:
            A tuple containing the TTR and example generations.
        """
        if self.val_gen_dataloader is None:
            logger.info("No generation validation dataset provided, defaulting to 0.0")
            return 0.0, []

        self.model.eval()
        ttrs, results = [], []
        with torch.inference_mode():
            for batch in tqdm(self.val_gen_dataloader, desc="Generation Validation"):
                max_length = self.gen_max_length or batch.shape[-1]
                contexts = batch[:, :self.gen_context_len].to(self.device)
                attention_mask = torch.ones_like(contexts, dtype=torch.long)
                generated = self.model.generate(
                    input_ids=contexts, attention_mask=attention_mask,
                    max_new_tokens=max_length - contexts.shape[1], do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
                for context, gen_seq in zip(contexts, generated):
                    results.append({
                        "context": self.tokenizer.decode(context.tolist(), skip_special_tokens=True),
                        "generated_continuation": self.tokenizer.decode(
                            gen_seq[self.gen_context_len:].tolist(), skip_special_tokens=True),
                    })
                    ttr_seqs = gen_seq[self.gen_context_len:][-self.gen_ttr_window_size:]
                    total = len(ttr_seqs)
                    ttrs.append(len(set(ttr_seqs.tolist())) / total if total > 0 else 0)
        return (float(np.mean(ttrs)) if ttrs else 0.0), results

    def train(self) -> Dict:
        logger.info("=" * 60)
        logger.info("STARTING HYPERFITTING TRAINING")
        logger.info("=" * 60)
        logger.info(f"Learning rate: {self.learning_rate} | Batch size: {self.batch_size} "
                    f"| Epochs: {self.num_epochs} | Dataset size: {len(self.train_dataset)}")
        update_counter = 0
        temp_train_loss = []

        if self.val_dataloader is not None:
            logger.info("Initial validation...")
            val_loss, val_entropy = self._validate_model()
            val_ttr, val_seqs = self._generation_validation()
            self.training_history["validation"].append({
                "train_loss": None, "update_counter": update_counter, "epoch": 0.0,
                "val_loss": val_loss, "val_entropy": val_entropy, "val_ttr": val_ttr,
                "val_gen_seqs": val_seqs[:10],
            })
            logger.info(f"Initial Val Loss={val_loss:.4f}, Entropy={val_entropy:.4f}, TTR={val_ttr:.4f}")

        for epoch in range(self.num_epochs):
            self.model.train()
            total_loss = total_perplexity = 0.0
            num_batches = 0
            grad_norms = []
            progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch + 1}/{self.num_epochs}")
            self.optimizer.zero_grad()

            for step, batch in enumerate(progress_bar):
                loss, perplexity = self.compute_loss(batch)
                loss = loss / self.gradient_accumulation_steps
                loss.backward()

                if (step + 1) % self.gradient_accumulation_steps == 0:
                    total_norm = 0.0
                    for p in self.model.parameters():
                        if p.grad is not None:
                            total_norm += p.grad.data.norm(2).item() ** 2
                    grad_norms.append(total_norm ** 0.5)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    update_counter += 1

                total_loss += loss.item() * self.gradient_accumulation_steps
                total_perplexity += perplexity
                num_batches += 1
                temp_train_loss.append(loss.item() * self.gradient_accumulation_steps)

                progress_bar.set_postfix({
                    "loss": f"{loss.item() * self.gradient_accumulation_steps:.4f}",
                    "ppl": f"{perplexity:.2f}",
                    "grad": f"{grad_norms[-1] if grad_norms else 0:.4f}",
                })

                if self.val_dataloader is not None and self.validation_freq > 0:
                    if update_counter > 0 and update_counter % self.validation_freq == 0:
                        train_loss = float(np.mean(temp_train_loss)) if temp_train_loss else 0.0
                        temp_train_loss = []
                        logger.info(f"\nValidation @ update {update_counter}: TrainLoss={train_loss:.4f}")
                        val_loss, val_entropy = self._validate_model()
                        val_ttr, val_seqs = self._generation_validation()
                        self.model.train()
                        self.training_history["validation"].append({
                            "train_loss": train_loss, "update_counter": update_counter,
                            "epoch": epoch + step / max(len(self.train_dataloader), 1),
                            "val_loss": val_loss, "val_entropy": val_entropy, "val_ttr": val_ttr,
                            "val_gen_seqs": val_seqs[:10],
                        })
                        logger.info(f"Val Loss={val_loss:.4f}, Entropy={val_entropy:.4f}, TTR={val_ttr:.4f}")

            avg_loss = total_loss / num_batches
            avg_perplexity = total_perplexity / num_batches
            avg_grad_norm = sum(grad_norms) / len(grad_norms) if grad_norms else 0
            self.training_history["epoch"].append(epoch + 1)
            self.training_history["train_loss"].append(avg_loss)
            self.training_history["learning_rate"].append(self.learning_rate)
            self.training_history["grad_norm"].append(avg_grad_norm)
            logger.info(f"Epoch {epoch + 1}: Loss={avg_loss:.4f}, PPL={avg_perplexity:.2f}, "
                        f"GradNorm={avg_grad_norm:.4f}")

            if (epoch + 1) % 20 == 0:
                self.save_checkpoint(os.path.join(self.save_dir, f"epoch_{epoch + 1}"))

        self.save_checkpoint(os.path.join(self.save_dir, "final"))
        with open(os.path.join(self.save_dir, "training_history.json"), "w") as f:
            json.dump(self.training_history, f, indent=2)
        logger.info(f"Training complete. Final model saved to {os.path.join(self.save_dir, 'final')}")
        return self.training_history

    def save_checkpoint(self, path: str):
        logger.info(f"Saving checkpoint to {path}")
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


def hyperfit_model(
    model_name: str = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
    num_samples: int = 2000, num_val_samples: int = 128, num_val_gen_samples: int = 32,
    sequence_length: int = 256, num_epochs: int = 20, learning_rate: float = 1e-6,
    batch_size: int = 8, val_batch_size: int = 8, validation_freq: int = 250,
    gen_context_len: int = 32, gen_max_length: Optional[int] = None, gen_ttr_window_size: int = 96,
    save_dir: str = "./checkpoints/hyperfitted_filter", device: str = "cuda",
    torch_dtype: str = "bfloat16", gradient_checkpointing: bool = True,
    dataset_name: str = "fiction-stories", dataset_mode: str = "filter", dataset_seed: int = 42,
    dataset_shuffle: bool = True, use_adam_8bit: bool = False,
    use_lora: bool = False, lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05,
    lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    lora_target_layers: Optional[str] = None, lora_bias: str = "none",
    load_in_4bit: bool = False, load_in_8bit: bool = False,
    bnb_4bit_compute_dtype: str = "bfloat16", bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_use_double_quant: bool = True,
) -> Tuple[nn.Module, Dict]:
    """Hyperfit a model. Pass ``use_lora=True`` with ``lora_target_layers='last5'``
    for the Late-Stage LoRA strategy of Section 5."""
    dtype = resolve_dtype(torch_dtype)
    logger.info(f"Loading model: {model_name} | Dataset: {dataset_name}, Mode: {dataset_mode}")

    quantization_config = build_quantization_config(
        load_in_4bit=load_in_4bit, load_in_8bit=load_in_8bit,
        compute_dtype=bnb_4bit_compute_dtype, quant_type=bnb_4bit_quant_type,
        use_double_quant=bnb_4bit_use_double_quant,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, device_map="auto",
        quantization_config=quantization_config, trust_remote_code=True,
    )
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if use_lora:
        target_modules = _parse_lora_target_modules(lora_target_modules)
        if not target_modules:
            raise ValueError("lora_target_modules is empty while use_lora=True")
        if load_in_4bit or load_in_8bit:
            model = prepare_model_for_kbit_training(model)
        lora_config = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=target_modules, bias=lora_bias, task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        if lora_target_layers:
            allowed_layers = _parse_lora_target_layers(lora_target_layers, _get_num_layers(model))
            if allowed_layers:
                _filter_lora_layers(model, allowed_layers)

    model.train()
    logger.info(f"Model loaded. Device: {next(model.parameters()).device}")

    total_samples = num_samples + num_val_samples
    dataset = HyperfittingDataset(
        tokenizer=tokenizer, num_samples=total_samples, sequence_length=sequence_length,
        dataset_name=dataset_name, mode=dataset_mode, seed=dataset_seed, shuffle=dataset_shuffle,
    )
    train_samples = dataset.samples[:num_samples]
    val_samples = dataset.samples[num_samples:num_samples + num_val_samples]
    val_gen_samples = val_samples[:num_val_gen_samples] if num_val_gen_samples > 0 else []

    train_dataset = FixedSamplesDataset(train_samples)
    val_dataset = FixedSamplesDataset(val_samples) if val_samples else None
    val_gen_dataset = RawTokenDataset(val_gen_samples) if val_gen_samples else None

    trainer = HyperfittingTrainer(
        model=model, tokenizer=tokenizer, train_dataset=train_dataset, val_dataset=val_dataset,
        val_gen_dataset=val_gen_dataset, learning_rate=learning_rate, batch_size=batch_size,
        val_batch_size=val_batch_size, validation_freq=validation_freq,
        gen_context_len=gen_context_len, gen_max_length=gen_max_length,
        gen_ttr_window_size=gen_ttr_window_size, num_epochs=num_epochs, save_dir=save_dir,
        device=device, use_adam_8bit=use_adam_8bit,
    )
    history = trainer.train()
    return model, history


def build_arg_parser() -> "argparse.ArgumentParser":
    import argparse
    parser = argparse.ArgumentParser(description="Hyperfit a language model")
    parser.add_argument("--model_name", type=str,
                        default="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T")
    parser.add_argument("--num_samples", type=int, default=2000)
    parser.add_argument("--sequence_length", type=int, default=256)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--val_batch_size", type=int, default=8)
    parser.add_argument("--num_val_samples", type=int, default=128)
    parser.add_argument("--num_val_gen_samples", type=int, default=32)
    parser.add_argument("--validation_freq", type=int, default=250)
    parser.add_argument("--gen_context_len", type=int, default=32)
    parser.add_argument("--gen_max_length", type=int, default=None)
    parser.add_argument("--gen_ttr_window_size", type=int, default=96)
    parser.add_argument("--save_dir", type=str, default="./checkpoints/hyperfitted_filter")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", action="store_false",
                        dest="gradient_checkpointing")
    parser.add_argument("--dataset_name", type=str, default="fiction-stories",
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--dataset_mode", type=str, default="filter",
                        choices=["filter", "concatenate"])
    parser.add_argument("--dataset_seed", type=int, default=42)
    parser.add_argument("--dataset_shuffle", action="store_true", default=True)
    parser.add_argument("--no_dataset_shuffle", action="store_false", dest="dataset_shuffle")
    parser.add_argument("--use_adam_8bit", action="store_true", default=False)

    parser.add_argument("--use_lora", action="store_true", default=False)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", type=str,
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--lora_target_layers", type=str, default=None,
                        help="e.g. 'last5' for Late-Stage LoRA, or '0-3,10-12'")
    parser.add_argument("--lora_bias", type=str, default="none",
                        choices=["none", "all", "lora_only"])

    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--bnb_4bit_compute_dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--bnb_4bit_quant_type", type=str, default="nf4", choices=["nf4", "fp4"])
    parser.add_argument("--bnb_4bit_use_double_quant", action="store_true", default=True)
    parser.add_argument("--no_bnb_4bit_use_double_quant", action="store_false",
                        dest="bnb_4bit_use_double_quant")
    return parser


def main():
    args = build_arg_parser().parse_args()
    print("\n" + "=" * 60)
    print("HYPERFITTING CONFIGURATION")
    print("=" * 60)
    print(f"Model: {args.model_name} | Dataset: {args.dataset_name} ({args.dataset_mode})")
    if args.use_lora:
        print(f"LoRA: r={args.lora_r}, alpha={args.lora_alpha}, layers={args.lora_target_layers}")
    print(f"Samples: {args.num_samples}, Seq: {args.sequence_length}, Epochs: {args.num_epochs}, "
          f"LR: {args.learning_rate}, Batch: {args.batch_size}")
    print("=" * 60 + "\n")

    model, history = hyperfit_model(
        model_name=args.model_name, num_samples=args.num_samples,
        num_val_samples=args.num_val_samples, num_val_gen_samples=args.num_val_gen_samples,
        sequence_length=args.sequence_length, num_epochs=args.num_epochs,
        learning_rate=args.learning_rate, batch_size=args.batch_size,
        val_batch_size=args.val_batch_size, validation_freq=args.validation_freq,
        gen_context_len=args.gen_context_len, gen_max_length=args.gen_max_length,
        gen_ttr_window_size=args.gen_ttr_window_size, save_dir=args.save_dir,
        torch_dtype=args.torch_dtype, gradient_checkpointing=args.gradient_checkpointing,
        dataset_name=args.dataset_name, dataset_mode=args.dataset_mode,
        dataset_seed=args.dataset_seed, dataset_shuffle=args.dataset_shuffle,
        use_adam_8bit=args.use_adam_8bit, use_lora=args.use_lora, lora_r=args.lora_r,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules, lora_target_layers=args.lora_target_layers,
        lora_bias=args.lora_bias, load_in_4bit=args.load_in_4bit, load_in_8bit=args.load_in_8bit,
        bnb_4bit_compute_dtype=args.bnb_4bit_compute_dtype,
        bnb_4bit_quant_type=args.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant,
    )
    print("\n" + "=" * 60)
    print("HYPERFITTING COMPLETE")
    print("=" * 60)
    print(f"Initial loss: {history['train_loss'][0]:.4f} -> Final loss: {history['train_loss'][-1]:.4f}")


if __name__ == "__main__":
    main()
