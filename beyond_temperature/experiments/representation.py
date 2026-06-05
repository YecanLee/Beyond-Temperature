"""
Core experiment 4: Representation Analysis / Mechanistic Localization (paper Section 4, Figure 5).

Layer-wise comparison of original vs. hyperfitted hidden states (cosine
similarity, L2 distance, effective dimensionality via participation ratio) to
localize the **Terminal Expansion** in the final transformer block.

This module also hosts two related analyses (Section 4 / appendix):
- :class:`FineTuningComparison`: hyperfitting vs. normal fine-tuning layer changes.
- :func:`layer_replacement`: swap the last N layers of the base model with the
  hyperfitted ones and measure the effect on diversity.
"""

import logging
from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ..metrics import compute_all_metrics, compute_effective_dimensionality
from ..modeling import generate_greedy
from . import ExperimentResult

logger = logging.getLogger(__name__)


class Experiment4_RepresentationAnalysis:
    """
    Layer-wise representational drift between original and hyperfitted models.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        device: the device to use.
    """
    def __init__(self, original_model, hyperfitted_model, tokenizer, device: str = "cuda"):
        self.original_model = original_model
        self.hyperfitted_model = hyperfitted_model
        self.tokenizer = tokenizer
        self.device = device

    def compare_layers(self, input_ids: torch.Tensor) -> List[Dict]:
        input_ids = input_ids.to(self.device)
        self.original_model.eval()
        self.hyperfitted_model.eval()
        with torch.inference_mode():
            orig_out = self.original_model(input_ids, output_hidden_states=True)
            hyper_out = self.hyperfitted_model(input_ids, output_hidden_states=True)

        results = []
        for layer_idx, (orig_h, hyper_h) in enumerate(zip(orig_out.hidden_states, hyper_out.hidden_states)):
            orig_flat = orig_h.view(-1, orig_h.shape[-1])
            hyper_flat = hyper_h.view(-1, hyper_h.shape[-1])
            cos_sim = F.cosine_similarity(orig_flat, hyper_flat, dim=-1).mean().item()
            l2_dist = torch.norm(orig_h - hyper_h, dim=-1).mean().item()
            orig_dim = compute_effective_dimensionality(orig_h)
            hyper_dim = compute_effective_dimensionality(hyper_h)
            orig_norm = orig_h.norm(dim=-1).mean().item()
            hyper_norm = hyper_h.norm(dim=-1).mean().item()
            results.append({
                "layer": layer_idx, "cosine_similarity": cos_sim, "l2_distance": l2_dist,
                "original_effective_dim": orig_dim, "hyperfitted_effective_dim": hyper_dim,
                "dim_change": hyper_dim - orig_dim, "original_norm": orig_norm,
                "hyperfitted_norm": hyper_norm, "norm_change": hyper_norm - orig_norm,
            })
        return results

    def run(self, eval_texts: List[str], max_seq_length: int = 256) -> ExperimentResult:
        logger.info("=" * 60)
        logger.info("Experiment 4: Representation Analysis")
        logger.info("=" * 60)

        all_layer_results = []
        for text in tqdm(eval_texts, desc="Analyzing representations"):
            input_ids = self.tokenizer.encode(text, return_tensors="pt")
            if input_ids.shape[1] > max_seq_length:
                input_ids = input_ids[:, :max_seq_length]
            all_layer_results.append(self.compare_layers(input_ids))

        num_layers = len(all_layer_results[0])
        aggregated = []
        for layer_idx in range(num_layers):
            layer_data = [r[layer_idx] for r in all_layer_results]
            aggregated.append({
                "layer": layer_idx,
                "mean_cosine_sim": np.mean([d["cosine_similarity"] for d in layer_data]),
                "std_cosine_sim": np.std([d["cosine_similarity"] for d in layer_data]),
                "mean_l2_dist": np.mean([d["l2_distance"] for d in layer_data]),
                "mean_dim_change": np.mean([d["dim_change"] for d in layer_data]),
                "mean_norm_change": np.mean([d["norm_change"] for d in layer_data]),
            })

        most_changed = sorted(aggregated, key=lambda x: x["mean_l2_dist"], reverse=True)[:5]
        logger.info("Most changed layers (by L2 distance):")
        for layer_info in most_changed:
            logger.info(f"  Layer {layer_info['layer']}: L2={layer_info['mean_l2_dist']:.4f}, "
                        f"dim_change={layer_info['mean_dim_change']:.2f}")

        return ExperimentResult(
            experiment_name="representation_analysis",
            model_name="comparison",
            results={"layer_wise_analysis": aggregated, "most_changed_layers": most_changed},
            metadata={"num_eval_texts": len(eval_texts), "num_layers": num_layers,
                      "max_seq_length": max_seq_length},
        )


class FineTuningComparison:
    """
    Compare layer-wise changes from hyperfitting vs. normal fine-tuning (control).

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        normal_finetuned_model: the normal fine-tuned model.
        tokenizer: the tokenizer.
        device: the device to use.
    """
    def __init__(self, original_model, hyperfitted_model, normal_finetuned_model, tokenizer,
                 device: str = "cuda"):
        self.original_model = original_model
        self.hyperfitted_model = hyperfitted_model
        self.normal_finetuned_model = normal_finetuned_model
        self.tokenizer = tokenizer
        self.device = device

    def compute_layer_changes(self, model_a, model_b, input_ids: torch.Tensor) -> List[Dict]:
        input_ids = input_ids.to(self.device)
        model_a.eval()
        model_b.eval()
        with torch.inference_mode():
            out_a = model_a(input_ids, output_hidden_states=True)
            out_b = model_b(input_ids, output_hidden_states=True)
        results = []
        for layer_idx, (h_a, h_b) in enumerate(zip(out_a.hidden_states, out_b.hidden_states)):
            a_flat = h_a.view(-1, h_a.shape[-1])
            b_flat = h_b.view(-1, h_b.shape[-1])
            cos_sim = F.cosine_similarity(a_flat, b_flat, dim=-1).mean().item()
            l2_dist = torch.norm(h_a - h_b, dim=-1).mean().item()
            orig_norm = h_a.norm(dim=-1).mean().item()
            results.append({"layer": layer_idx, "cosine_similarity": cos_sim,
                            "l2_distance": l2_dist, "relative_change": l2_dist / (orig_norm + 1e-8)})
        return results

    def run(self, eval_texts: List[str], max_seq_length: int = 256) -> Dict:
        logger.info("=" * 60)
        logger.info("Hyperfitting vs Normal Fine-tuning (layer changes)")
        logger.info("=" * 60)

        hyper_changes_all, normal_changes_all = [], []
        for text in tqdm(eval_texts[:30], desc="Comparing layer changes"):
            input_ids = self.tokenizer.encode(text, return_tensors="pt")
            if input_ids.shape[1] > max_seq_length:
                input_ids = input_ids[:, :max_seq_length]
            hyper_changes_all.append(self.compute_layer_changes(self.original_model, self.hyperfitted_model, input_ids))
            normal_changes_all.append(self.compute_layer_changes(self.original_model, self.normal_finetuned_model, input_ids))

        num_layers = len(hyper_changes_all[0])

        def aggregate(changes_all):
            agg = []
            for layer_idx in range(num_layers):
                layer = [c[layer_idx] for c in changes_all]
                agg.append({
                    "layer": layer_idx,
                    "mean_l2_dist": np.mean([d["l2_distance"] for d in layer]),
                    "mean_relative_change": np.mean([d["relative_change"] for d in layer]),
                    "mean_cos_sim": np.mean([d["cosine_similarity"] for d in layer]),
                })
            return agg

        hyper_aggregated = aggregate(hyper_changes_all)
        normal_aggregated = aggregate(normal_changes_all)

        def explosion_ratio(aggregated):
            last = aggregated[-1]["mean_l2_dist"]
            others = np.mean([a["mean_l2_dist"] for a in aggregated[:-1]])
            return last / (others + 1e-8)

        hyper_ratio = explosion_ratio(hyper_aggregated)
        normal_ratio = explosion_ratio(normal_aggregated)
        logger.info(f"Terminal explosion ratio -- Hyperfitting: {hyper_ratio:.2f}x | "
                    f"Normal FT: {normal_ratio:.2f}x")

        return {
            "hyperfitting_layer_changes": hyper_aggregated,
            "normal_finetuning_layer_changes": normal_aggregated,
            "hyperfitting_explosion_ratio": hyper_ratio,
            "normal_finetuning_explosion_ratio": normal_ratio,
        }


def layer_replacement(original_model, hyperfitted_model, tokenizer, prompts,
                      max_new_tokens: int = 224, device: str = "cuda",
                      n_replace_options=(1, 3, 5)) -> Dict:
    """
    Replace the last N layers of the base model with the hyperfitted ones and
    measure the effect on diversity (tests the Terminal Expansion claim).

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        prompts: the prompts to use.
        max_new_tokens: the maximum new tokens to generate.
        device: the device to use.
        n_replace_options: the options for the number of layers to replace.
    """

    logger.info("=" * 60)
    logger.info("Layer Replacement Ablation")
    logger.info("=" * 60)

    def get_layers(model):
        for attr in ["model.layers", "transformer.h"]:
            obj = model
            try:
                for p in attr.split("."):
                    obj = getattr(obj, p)
                return obj
            except AttributeError:
                continue
        return None

    orig_layers = get_layers(original_model)
    hyper_layers = get_layers(hyperfitted_model)
    if orig_layers is None or hyper_layers is None:
        logger.warning("Cannot detect layer structure for this architecture. Skipping.")
        return {"error": "layer structure not detected"}

    num_layers = len(orig_layers)
    logger.info(f"Detected {num_layers} layers")

    def eval_model(model, desc):
        metrics = [compute_all_metrics(generate_greedy(model, tokenizer, p, max_new_tokens, device))
                   for p in tqdm(prompts, desc=desc)]
        return {"mean_ttr": float(np.mean([m["ttr"] for m in metrics])),
                "mean_bigram_rep": float(np.mean([m["bigram_repetition"] for m in metrics]))}

    results = {"original": eval_model(original_model, "Original"),
               "hyperfitted": eval_model(hyperfitted_model, "Hyperfitted")}

    for n_replace in n_replace_options:
        if n_replace > num_layers:
            continue
        logger.info(f"Replacing last {n_replace} layers")
        saved_states = {i: {k: v.clone() for k, v in orig_layers[i].state_dict().items()}
                        for i in range(num_layers - n_replace, num_layers)}
        for i in range(num_layers - n_replace, num_layers):
            orig_layers[i].load_state_dict(hyper_layers[i].state_dict())
        results[f"replace_last_{n_replace}"] = eval_model(original_model, f"Replace last {n_replace}")
        for i in range(num_layers - n_replace, num_layers):
            orig_layers[i].load_state_dict(saved_states[i])

    for config_name, r in results.items():
        if "mean_ttr" in r:
            logger.info(f"  {config_name}: TTR={r['mean_ttr']:.4f}, BigramRep={r['mean_bigram_rep']:.4f}")
    return results


def summarize_terminal_expansion(layer_wise_analysis: List[Dict]) -> Dict:
    """
    Derive the "Terminal Expansion" summary (Section 4) from a layer-wise analysis.

    Expects each entry to contain ``mean_l2_dist``, ``mean_dim_change``, and
    ``mean_cosine_sim`` (as produced by :meth:`Experiment4_RepresentationAnalysis.run`).
    """
    last = layer_wise_analysis[-1]
    second_last = layer_wise_analysis[-2] if len(layer_wise_analysis) > 1 else last
    other_layers_l2 = float(np.mean([a["mean_l2_dist"] for a in layer_wise_analysis[:-1]])) \
        if len(layer_wise_analysis) > 1 else last["mean_l2_dist"]
    explosion_ratio = last["mean_l2_dist"] / (other_layers_l2 + 1e-8)
    return {
        "last_layer_l2": float(last["mean_l2_dist"]),
        "second_last_layer_l2": float(second_last["mean_l2_dist"]),
        "l2_ratio_last_vs_second_last": float(last["mean_l2_dist"] / (second_last["mean_l2_dist"] + 1e-8)),
        "explosion_ratio_vs_avg": float(explosion_ratio),
        "last_layer_dim_change": float(last["mean_dim_change"]),
        "last_layer_cosine_sim": float(last["mean_cosine_sim"]),
        "has_terminal_expansion": bool(last["mean_dim_change"] > 0 and explosion_ratio > 2.0),
    }
