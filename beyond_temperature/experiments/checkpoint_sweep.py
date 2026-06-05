"""
Checkpoint sweep (paper Figure 2 / Table 8: emergence of the diversity effect).

Evaluates every saved checkpoint (epoch_N/ and final/) of a hyperfitting run and
reports how generation quality (TTR, repetition) evolves with training epochs,
demonstrating the effect is robust across a wide range of stopping points.
"""

import argparse
import json
import logging
import os
import re
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

from ..data import load_eval_data
from ..metrics import compute_all_metrics
from ..modeling import generate_greedy, is_peft_checkpoint, load_tokenizer, resolve_dtype

logger = logging.getLogger(__name__)


def find_checkpoints(checkpoint_dir: str) -> List[Tuple[str, int]]:
    """
    Return ``[(path, epoch)]`` for every ``epoch_N`` and ``final`` checkpoint, sorted.

    Args:
        checkpoint_dir: the directory to search for checkpoints.
    """

    checkpoints = []
    for entry in os.listdir(checkpoint_dir):
        full_path = os.path.join(checkpoint_dir, entry)
        if not os.path.isdir(full_path):
            continue
        match = re.match(r"epoch_(\d+)", entry)
        if match and (os.path.exists(os.path.join(full_path, "config.json"))
                      or os.path.exists(os.path.join(full_path, "adapter_config.json"))):
            checkpoints.append((full_path, int(match.group(1))))

    final_path = os.path.join(checkpoint_dir, "final")
    if os.path.isdir(final_path):
        history_path = os.path.join(checkpoint_dir, "training_history.json")
        if os.path.exists(history_path):
            with open(history_path) as f:
                final_epoch = max(json.load(f).get("epoch", [0]))
        elif checkpoints:
            final_epoch = max(e for _, e in checkpoints) + 20
        else:
            final_epoch = 260
        checkpoints.append((final_path, final_epoch))

    checkpoints.sort(key=lambda x: x[1])
    return checkpoints


def evaluate_checkpoint(model_path: str, original_model_name: str, tokenizer, prompts: List[str],
                        max_new_tokens: int = 224, torch_dtype=torch.bfloat16,
                        device: str = "cuda") -> Dict:
    """
    Load one checkpoint (full or PEFT), greedy-decode, and aggregate metrics.

    Args:
        model_path: the path to the checkpoint.
        original_model_name: the name of the original model.
        tokenizer: the tokenizer.
        prompts: the prompts to evaluate.
    """
    logger.info(f"  Loading checkpoint: {model_path}")
    is_peft = is_peft_checkpoint(model_path)
    if is_peft:
        base_model = AutoModelForCausalLM.from_pretrained(
            original_model_name, torch_dtype=torch_dtype, device_map="auto", trust_remote_code=True)
        model = PeftModel.from_pretrained(base_model, model_path, is_trainable=False)
    else:
        base_model = None
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch_dtype, device_map="auto", trust_remote_code=True)
    model.eval()

    all_metrics = [compute_all_metrics(generate_greedy(model, tokenizer, p, max_new_tokens, device))
                   for p in tqdm(prompts, desc="Generating", leave=False)]

    del model
    if base_model is not None:
        del base_model
    torch.cuda.empty_cache()

    return {
        "mean_ttr": float(np.mean([m["ttr"] for m in all_metrics])),
        "std_ttr": float(np.std([m["ttr"] for m in all_metrics])),
        "mean_bigram_rep": float(np.mean([m["bigram_repetition"] for m in all_metrics])),
        "mean_trigram_rep": float(np.mean([m["trigram_repetition"] for m in all_metrics])),
        "mean_length": float(np.mean([m["length"] for m in all_metrics])),
        "num_prompts": len(prompts),
    }


def run_checkpoint_sweep(original_model: str, checkpoint_dir: str, output_dir: str = None,
                         num_prompts: int = 30, max_new_tokens: int = 224,
                         torch_dtype: str = "bfloat16", dataset_names=None) -> Dict:
    output_dir = output_dir or os.path.join(checkpoint_dir, "checkpoint_eval")
    os.makedirs(output_dir, exist_ok=True)
    dtype = resolve_dtype(torch_dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = load_tokenizer(original_model)
    _, prompts = load_eval_data(tokenizer, num_samples=num_prompts * 3, context_length=32,
                                sequence_length=256, dataset_names=dataset_names)
    prompts = prompts[:num_prompts]
    logger.info(f"Using {len(prompts)} prompts for evaluation")

    all_results = {"original": {"epoch": 0, **evaluate_checkpoint(
        original_model, original_model, tokenizer, prompts, max_new_tokens, dtype, device)}}

    checkpoints = find_checkpoints(checkpoint_dir)
    if not checkpoints:
        logger.error(f"No checkpoints found in {checkpoint_dir}")
        return all_results
    logger.info(f"Found {len(checkpoints)} checkpoints: {[f'epoch_{e}' for _, e in checkpoints]}")

    for ckpt_path, epoch in checkpoints:
        logger.info(f"=== Evaluating epoch {epoch} ===")
        all_results[f"epoch_{epoch}"] = {"epoch": epoch, "path": ckpt_path, **evaluate_checkpoint(
            ckpt_path, original_model, tokenizer, prompts, max_new_tokens, dtype, device)}

    non_orig = [k for k in all_results if k != "original"]
    best_key = max(non_orig, key=lambda k: all_results[k]["mean_ttr"])
    final_key = max(non_orig, key=lambda k: all_results[k]["epoch"])
    ttr_diff = all_results[best_key]["mean_ttr"] - all_results[final_key]["mean_ttr"]

    logger.info("CHECKPOINT EVALUATION SUMMARY")
    for key in sorted(all_results, key=lambda k: all_results[k]["epoch"]):
        r = all_results[key]
        marker = " <- BEST" if key == best_key else (" <- FINAL" if key == final_key else "")
        logger.info(f"  {key:<16} epoch={r['epoch']:>4} TTR={r['mean_ttr']:.4f} "
                    f"BiRep={r['mean_bigram_rep']:.4f}{marker}")

    output_path = os.path.join(output_dir, "checkpoint_evaluation.json")
    with open(output_path, "w") as f:
        json.dump({
            "original_model": original_model, "checkpoint_dir": checkpoint_dir,
            "best_checkpoint": best_key, "best_epoch": all_results[best_key]["epoch"],
            "final_epoch": all_results[final_key]["epoch"],
            "ttr_difference_best_vs_final": float(ttr_diff),
            "recommendation": "final" if abs(ttr_diff) < 0.02 or ttr_diff <= 0
            else f"epoch_{all_results[best_key]['epoch']}",
            "results": all_results,
        }, f, indent=2)
    logger.info(f"Results saved to: {output_path}")
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate all hyperfitting checkpoints")
    parser.add_argument("--original_model", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--num_prompts", type=int, default=30)
    parser.add_argument("--max_new_tokens", type=int, default=224)
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--dataset_names", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    ds_names = args.dataset_names.split(",") if args.dataset_names else None
    run_checkpoint_sweep(args.original_model, args.checkpoint_dir, args.output_dir,
                         args.num_prompts, args.max_new_tokens, args.torch_dtype, ds_names)


if __name__ == "__main__":
    main()
