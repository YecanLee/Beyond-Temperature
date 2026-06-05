"""
Core experiment 6: AG News low-entropy hyperfitting (paper Section 6).

Trains models with full SFT on concatenated AG News (low-entropy / formulaic
text), then checks whether the Terminal Expansion persists. This reuses the
shared :class:`HyperfittingTrainer` (with 8-bit Adam) and the Section 4
representation analysis instead of re-implementing them.

CLI:
    python -m beyond_temperature.experiments.agnews_low_entropy --model llama --gpu 0
"""

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from datasets import load_dataset

from ..data import AGNewsHyperfittingDataset
from ..metrics import compute_all_metrics
from ..modeling import generate_greedy, load_models, load_tokenizer, resolve_dtype
from ..training import HyperfittingTrainer
from .representation import Experiment4_RepresentationAnalysis, summarize_terminal_expansion

logger = logging.getLogger(__name__)

MODEL_CONFIGS = {
    "tinyllama": {"model_name": "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
                  "short_name": "tinyllama_1.1b", "batch_size": 2, "use_adam_8bit": True},
    "qwen": {"model_name": "Qwen/Qwen2.5-1.5B", "short_name": "qwen2.5_1.5b",
             "batch_size": 2, "use_adam_8bit": True},
    "llama": {"model_name": "meta-llama/Llama-3.2-3B", "short_name": "llama3.2_3b",
              "batch_size": 2, "use_adam_8bit": True},
    "gemma": {"model_name": "google/gemma-2-2b", "short_name": "gemma2_2b",
              "batch_size": 2, "use_adam_8bit": True},
}

SHARED_TRAINING_CONFIG = {
    "num_samples": 2000, "sequence_length": 256, "num_epochs": 260,
    "learning_rate": 1e-5, "weight_decay": 0.0, "max_grad_norm": 50.0, "seed": 42,
}


def _load_wikitext_eval(tokenizer, num_texts: int = 30, seq_len: int = 256):
    """
    Build held-out evaluation texts from wikitext-103 test.

    Args:
        tokenizer: the tokenizer.
        num_texts: the number of texts to load.
        seq_len: the sequence length.
    """

    try:
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test", trust_remote_code=True)
    except Exception:
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", trust_remote_code=True)
    ds = ds.shuffle(seed=42)
    eval_texts = []
    for item in ds:
        text = item.get("text", "")
        if text and len(text.strip()) > 50:
            tokens = tokenizer(text, truncation=True, max_length=seq_len, padding=False,
                               add_special_tokens=True)["input_ids"]
            if len(tokens) == seq_len:
                eval_texts.append(tokenizer.decode(tokens, skip_special_tokens=True))
            if len(eval_texts) >= num_texts:
                break
    return eval_texts


def _generation_eval(original_model, hyperfitted_model, tokenizer, prompts,
                     max_new_tokens=224, device="cuda"):
    """
    Evaluate the original and hyperfitted models on the prompts.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        prompts: the prompts to evaluate.
        max_new_tokens: the maximum new tokens to generate.
        device: the device to use.
    """

    results = {}
    for name, model in [("original", original_model), ("hyperfitted", hyperfitted_model)]:
        metrics = [compute_all_metrics(generate_greedy(model, tokenizer, p, max_new_tokens, device))
                   for p in prompts]
        results[name] = {
            "mean_ttr": float(np.mean([m["ttr"] for m in metrics])),
            "std_ttr": float(np.std([m["ttr"] for m in metrics])),
            "mean_bigram_rep": float(np.mean([m["bigram_repetition"] for m in metrics])),
            "mean_trigram_rep": float(np.mean([m["trigram_repetition"] for m in metrics])),
            "mean_length": float(np.mean([m["length"] for m in metrics])),
        }
    return results


def run_agnews_pipeline(model_key: str, output_dir: str = "./agnews_experiment",
                        device: str = "cuda:0") -> dict:
    """
    Run the AG News low-entropy hyperfitting pipeline.

    Args:
        model_key: the key of the model to run.
        output_dir: the directory to save the results.
        device: the device to use.
    """
    cfg = MODEL_CONFIGS[model_key]
    model_name = cfg["model_name"]
    short_name = cfg["short_name"]
    checkpoint_dir = Path(output_dir) / "checkpoints" / f"{short_name}_agnews_hyperfitted"
    results_dir = Path(output_dir) / "results" / f"{short_name}_agnews"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    final_path = checkpoint_dir / "final"

    tokenizer = load_tokenizer(model_name)
    dataset = AGNewsHyperfittingDataset(
        tokenizer=tokenizer, num_samples=SHARED_TRAINING_CONFIG["num_samples"],
        sequence_length=SHARED_TRAINING_CONFIG["sequence_length"], seed=SHARED_TRAINING_CONFIG["seed"])

    # ---- Train (skip if already done) ----
    if not (final_path / "config.json").exists():
        logger.info(f"Loading {model_name} for full SFT on AG News")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        trainer = HyperfittingTrainer(
            model=model, tokenizer=tokenizer, train_dataset=dataset,
            learning_rate=SHARED_TRAINING_CONFIG["learning_rate"], batch_size=cfg["batch_size"],
            num_epochs=SHARED_TRAINING_CONFIG["num_epochs"],
            weight_decay=SHARED_TRAINING_CONFIG["weight_decay"],
            max_grad_norm=SHARED_TRAINING_CONFIG["max_grad_norm"],
            save_dir=str(checkpoint_dir), device=device, use_adam_8bit=cfg["use_adam_8bit"])
        trainer.train()
        del model, trainer
        torch.cuda.empty_cache()
    else:
        logger.info(f"Model already exists at {final_path}, skipping training.")

    # ---- Evaluate: Terminal Expansion + generation ----
    original_model, hyperfitted_model, tokenizer = load_models(model_name, str(final_path))
    eval_texts = _load_wikitext_eval(tokenizer)

    rep = Experiment4_RepresentationAnalysis(original_model, hyperfitted_model, tokenizer, device)
    rep_result = rep.run(eval_texts, max_seq_length=256)
    layer_wise = rep_result.results["layer_wise_analysis"]
    terminal_expansion = summarize_terminal_expansion(layer_wise)
    rep_results = {"layer_wise_analysis": layer_wise, "terminal_expansion": terminal_expansion,
                   "num_layers": rep_result.metadata["num_layers"]}
    with open(results_dir / "representation_analysis.json", "w") as f:
        json.dump(rep_results, f, indent=2)

    prompts = [tokenizer.decode(tokenizer(t, truncation=True, max_length=256)["input_ids"][:32],
                                skip_special_tokens=True) for t in eval_texts]
    gen_results = _generation_eval(original_model, hyperfitted_model, tokenizer, prompts[:30],
                                   device=device)
    with open(results_dir / "generation_eval.json", "w") as f:
        json.dump(gen_results, f, indent=2)

    del original_model, hyperfitted_model
    torch.cuda.empty_cache()

    summary = {
        "model": model_name, "training_method": "full_sft", "dataset": "ag_news",
        "dataset_entropy": dataset.entropy, "terminal_expansion": terminal_expansion,
        "generation": {
            "original_ttr": gen_results["original"]["mean_ttr"],
            "hyperfitted_ttr": gen_results["hyperfitted"]["mean_ttr"],
            "ttr_change": gen_results["hyperfitted"]["mean_ttr"] - gen_results["original"]["mean_ttr"],
        },
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"AG News pipeline complete for {model_key}. "
                f"Terminal expansion: {terminal_expansion['has_terminal_expansion']}, "
                f"last-layer dDim={terminal_expansion['last_layer_dim_change']:+.2f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="AG News low-entropy hyperfitting (Full SFT)")
    parser.add_argument("--model", required=True, choices=["tinyllama", "qwen", "llama", "gemma", "all"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output_dir", default="./agnews_experiment")
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if args.num_epochs is not None:
        SHARED_TRAINING_CONFIG["num_epochs"] = args.num_epochs
    if args.num_samples is not None:
        SHARED_TRAINING_CONFIG["num_samples"] = args.num_samples
    if args.lr is not None:
        SHARED_TRAINING_CONFIG["learning_rate"] = args.lr

    device = f"cuda:{args.gpu}"
    torch.manual_seed(SHARED_TRAINING_CONFIG["seed"])
    np.random.seed(SHARED_TRAINING_CONFIG["seed"])

    models_to_run = ["tinyllama", "qwen", "llama", "gemma"] if args.model == "all" else [args.model]
    all_summaries = {}
    for model_key in models_to_run:
        logger.info(f"\n{'#' * 60}\n# Running: {model_key} (Full SFT on AG News)\n{'#' * 60}")
        try:
            all_summaries[model_key] = run_agnews_pipeline(model_key, args.output_dir, device)
        except Exception as e:
            logger.error(f"Failed for {model_key}: {e}")
            all_summaries[model_key] = {"error": str(e)}
        torch.cuda.empty_cache()

    if len(models_to_run) > 1:
        with open(Path(args.output_dir) / "combined_summary.json", "w") as f:
            json.dump(all_summaries, f, indent=2)


if __name__ == "__main__":
    main()
