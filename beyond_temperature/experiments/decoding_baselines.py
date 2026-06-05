"""
Decoding baselines and diversity comparisons (paper Section 6, Tables 6-7).

Consolidates the decoding-method experiments that were split across the old
``additional_experiments.py`` and ``rebuttal_experiments.py``:

- :func:`temperature_sweep`: Pareto curve (diversity vs. perplexity) for the
  original model across temperatures, with hyperfitted greedy as the reference.
- :func:`decoding_baselines`: hyperfitted greedy vs. advanced decoding methods
  (nucleus, typical, contrastive, repetition penalty) on the original model.
- :func:`extended_metrics`: Distinct-n / Self-BLEU / n-gram repetition.
- :func:`complementarity`: every decoding method run on BOTH models.
- :class:`SemanticDiversity`: embedding-based semantic diversity of generations.

Perplexity is always scored under the ORIGINAL model so diversity gains can be
weighed against coherence.
"""

import logging
import time
from typing import Dict, List
import numpy as np
import torch
from tqdm import tqdm

from ..metrics import (
    SemanticDiversityMetrics,
    compute_all_metrics,
    compute_distinct_n,
    compute_generation_perplexity,
    compute_self_bleu,
)
from ..modeling import build_generation_config, generate_greedy

logger = logging.getLogger(__name__)


# Decoding presets shared by the comparison experiments.
COMPLEMENTARITY_METHODS = {
    "greedy": dict(do_sample=False),
    "nucleus_p0.9": dict(do_sample=True, top_p=0.9, temperature=1.0),
    "nucleus_p0.95_T0.8": dict(do_sample=True, top_p=0.95, temperature=0.8),
    "rep_penalty_1.2": dict(do_sample=False, repetition_penalty=1.2),
    "contrastive_k4_a0.6": dict(do_sample=False, top_k=4, penalty_alpha=0.6),
    "contrastive_k6_a0.6": dict(do_sample=False, top_k=6, penalty_alpha=0.6),
    "typical_p0.95": dict(do_sample=True, typical_p=0.95, temperature=1.0),
}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _generate(model, tokenizer, prompt, gen_kwargs, max_new_tokens, num_runs, device):
    """
    Run one decoding method ``num_runs`` times; return (metrics, texts, seconds).

    Args:
        model: the model to evaluate.
        tokenizer: the tokenizer.
        prompt: the prompt to evaluate.
        gen_kwargs: the generation arguments.
        max_new_tokens: the maximum new tokens to generate.
        num_runs: the number of runs to evaluate.
        device: the device to use.
    """
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    run_metrics, run_texts = [], []
    elapsed = 0.0
    model.eval()
    for _ in range(num_runs):
        try:
            with torch.inference_mode():
                t0 = time.perf_counter()
                out = model.generate(
                    input_ids, attention_mask=attn,
                    generation_config=build_generation_config(model, max_new_tokens=max_new_tokens),
                    pad_token_id=tokenizer.eos_token_id, trust_remote_code=True, **gen_kwargs,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed += time.perf_counter() - t0
            gen_tokens = out[0].tolist()[input_ids.shape[1]:]
            run_metrics.append(compute_all_metrics(gen_tokens))
            run_texts.append(tokenizer.decode(gen_tokens, skip_special_tokens=True))
        except Exception as e:
            logger.warning(f"Generation error: {e}")
    return run_metrics, run_texts, elapsed


def _summarize(metrics_list, decoded_texts, perplexities=None, elapsed=None, num_prompts=None):
    """
    Summarize the metrics.

    Args:
        metrics_list: the metrics to summarize.
        decoded_texts: the decoded texts.
        perplexities: the perplexities to summarize.
    """
    valid_ppls = [p for p in (perplexities or []) if not (np.isnan(p) or np.isinf(p))]
    summary = {
        "mean_ttr": float(np.mean([m["ttr"] for m in metrics_list])),
        "std_ttr": float(np.std([m["ttr"] for m in metrics_list])),
        "mean_bigram_rep": float(np.mean([m["bigram_repetition"] for m in metrics_list])),
        "mean_trigram_rep": float(np.mean([m["trigram_repetition"] for m in metrics_list])),
        "mean_4gram_rep": float(np.mean([m["4gram_repetition"] for m in metrics_list])),
        "distinct_1": compute_distinct_n(decoded_texts, n=1),
        "distinct_2": compute_distinct_n(decoded_texts, n=2),
        "self_bleu": compute_self_bleu(decoded_texts),
    }
    if perplexities is not None:
        summary["mean_perplexity"] = float(np.mean(valid_ppls)) if valid_ppls else float("nan")
        summary["std_perplexity"] = float(np.std(valid_ppls)) if valid_ppls else float("nan")
    if elapsed is not None and num_prompts:
        summary["wall_clock_sec"] = round(elapsed, 2)
        summary["sec_per_prompt"] = round(elapsed / num_prompts, 3)
    return summary


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def temperature_sweep(original_model, hyperfitted_model, tokenizer, prompts,
                      max_new_tokens: int = 224, device: str = "cuda",
                      temperatures=(0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5),
                      num_runs: int = 3) -> Dict:
    """
    Diversity/perplexity Pareto curve for the original model (nucleus sampling)
    across temperatures, with hyperfitted greedy as the reference point.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        prompts: the prompts to evaluate.
        max_new_tokens: the maximum new tokens to generate.
        device: the device to use.
        temperatures: the temperatures to evaluate.
        num_runs: the number of runs to evaluate.
    """
    logger.info("EXPERIMENT: Temperature Sweep (Pareto Curve)")
    results = {}

    for T in temperatures:
        metrics_list, decoded_texts, perplexities = [], [], []
        for prompt in tqdm(prompts, desc=f"T={T}"):
            gen_kwargs = dict(do_sample=True, temperature=T, top_p=0.95)
            run_metrics, run_texts, _ = _generate(original_model, tokenizer, prompt, gen_kwargs,
                                                   max_new_tokens, num_runs, device)
            if not run_metrics:
                continue
            metrics_list.append({k: float(np.mean([m[k] for m in run_metrics])) for k in run_metrics[0]})
            decoded_texts.extend(run_texts)
            perplexities.append(compute_generation_perplexity(original_model, tokenizer, prompt,
                                                              run_texts[0], device))
        results[f"original_T{T}"] = {"temperature": T, "model": "original",
                                     **_summarize(metrics_list, decoded_texts, perplexities)}

    hyper_metrics, hyper_texts, hyper_ppls = [], [], []
    for prompt in tqdm(prompts, desc="Hyperfitted greedy"):
        gen = generate_greedy(hyperfitted_model, tokenizer, prompt, max_new_tokens, device)
        hyper_metrics.append(compute_all_metrics(gen))
        text = tokenizer.decode(gen, skip_special_tokens=True)
        hyper_texts.append(text)
        hyper_ppls.append(compute_generation_perplexity(original_model, tokenizer, prompt, text, device))
    results["hyperfitted_greedy"] = {"temperature": None, "model": "hyperfitted",
                                     **_summarize(hyper_metrics, hyper_texts, hyper_ppls)}
    return results


def decoding_baselines(original_model, hyperfitted_model, tokenizer, prompts,
                       max_new_tokens: int = 224, device: str = "cuda") -> Dict:
    """
    Hyperfitted greedy vs. advanced decoding strategies on the original model.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        prompts: the prompts to evaluate.
        max_new_tokens: the maximum new tokens to generate.
        device: the device to use.
    """
    logger.info("EXPERIMENT: Decoding Baselines Comparison")
    methods = {
        "orig_greedy": dict(do_sample=False),
        "orig_nucleus_p0.9": dict(do_sample=True, top_p=0.9, temperature=1.0),
        "orig_nucleus_p0.95_T0.8": dict(do_sample=True, top_p=0.95, temperature=0.8),
        "orig_rep_penalty_1.2": dict(do_sample=False, repetition_penalty=1.2),
        "orig_rep_penalty_1.5": dict(do_sample=False, repetition_penalty=1.5),
        "orig_contrastive_k4_a0.6": dict(do_sample=False, top_k=4, penalty_alpha=0.6),
        "orig_contrastive_k6_a0.6": dict(do_sample=False, top_k=6, penalty_alpha=0.6),
        "orig_typical_p0.95": dict(do_sample=True, typical_p=0.95, temperature=1.0),
    }
    all_results = {}

    for method_name, gen_kwargs in methods.items():
        logger.info(f"Running {method_name}")
        metrics_list, decoded_texts, perplexities = [], [], []
        num_runs = 3 if gen_kwargs.get("do_sample", False) else 1
        for prompt in tqdm(prompts, desc=method_name):
            run_metrics, run_texts, _ = _generate(original_model, tokenizer, prompt, gen_kwargs,
                                                   max_new_tokens, num_runs, device)
            if not run_metrics:
                continue
            metrics_list.append({k: float(np.mean([m[k] for m in run_metrics])) for k in run_metrics[0]})
            decoded_texts.extend(run_texts)
            perplexities.append(compute_generation_perplexity(original_model, tokenizer, prompt,
                                                              run_texts[0], device))
        if metrics_list:
            all_results[method_name] = _summarize(metrics_list, decoded_texts, perplexities)

    logger.info("Running hyperfitted_greedy")
    hyper_metrics, hyper_texts, hyper_ppls = [], [], []
    for prompt in tqdm(prompts, desc="hyper_greedy"):
        gen = generate_greedy(hyperfitted_model, tokenizer, prompt, max_new_tokens, device)
        hyper_metrics.append(compute_all_metrics(gen))
        text = tokenizer.decode(gen, skip_special_tokens=True)
        hyper_texts.append(text)
        hyper_ppls.append(compute_generation_perplexity(original_model, tokenizer, prompt, text, device))
    all_results["hyperfitted_greedy"] = _summarize(hyper_metrics, hyper_texts, hyper_ppls)
    return all_results


def extended_metrics(original_model, hyperfitted_model, tokenizer, prompts,
                     max_new_tokens: int = 224, device: str = "cuda") -> Dict:
    """
    Distinct-1/2/3, Self-BLEU (3/4), and n-gram repetition for both models (greedy).

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        prompts: the prompts to evaluate.
        max_new_tokens: the maximum new tokens to generate.
        device: the device to use.
    """

    logger.info("EXPERIMENT: Extended Diversity Metrics")
    results = {}
    for model_name, model in [("original", original_model), ("hyperfitted", hyperfitted_model)]:
        all_metrics, decoded_texts = [], []
        for prompt in tqdm(prompts, desc=model_name):
            gen = generate_greedy(model, tokenizer, prompt, max_new_tokens, device)
            all_metrics.append(compute_all_metrics(gen))
            decoded_texts.append(tokenizer.decode(gen, skip_special_tokens=True))
        results[model_name] = {
            "mean_ttr": float(np.mean([m["ttr"] for m in all_metrics])),
            "std_ttr": float(np.std([m["ttr"] for m in all_metrics])),
            "mean_bigram_rep": float(np.mean([m["bigram_repetition"] for m in all_metrics])),
            "mean_trigram_rep": float(np.mean([m["trigram_repetition"] for m in all_metrics])),
            "mean_4gram_rep": float(np.mean([m["4gram_repetition"] for m in all_metrics])),
            "distinct_1": compute_distinct_n(decoded_texts, n=1),
            "distinct_2": compute_distinct_n(decoded_texts, n=2),
            "distinct_3": compute_distinct_n(decoded_texts, n=3),
            "self_bleu_4": compute_self_bleu(decoded_texts, n_gram=4),
            "self_bleu_3": compute_self_bleu(decoded_texts, n_gram=3),
            "mean_unique_tokens": float(np.mean([m["unique_tokens"] for m in all_metrics])),
        }
    return results


def complementarity(original_model, hyperfitted_model, tokenizer, prompts,
                    max_new_tokens: int = 224, device: str = "cuda",
                    methods: Dict = None) -> Dict:
    """
    Run every decoding method on BOTH models to show hyperfitting is orthogonal
    to (complementary with) the decoding strategy.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        prompts: the prompts to evaluate.
        max_new_tokens: the maximum new tokens to generate.
        device: the device to use.
        methods: the methods to evaluate.
    """
    logger.info("EXPERIMENT: Complementarity (Decoding x Model)")
    methods = methods or COMPLEMENTARITY_METHODS
    results = {}

    for method_name, gen_kwargs in methods.items():
        num_runs = 3 if gen_kwargs.get("do_sample", False) else 1
        for prefix, model in [("orig", original_model), ("hyper", hyperfitted_model)]:
            full_name = f"{prefix}_{method_name}"
            logger.info(f"Running {full_name} ({num_runs} runs/prompt)")
            metrics_list, decoded_texts, perplexities = [], [], []
            elapsed = 0.0
            for prompt in tqdm(prompts, desc=full_name):
                run_metrics, run_texts, dt = _generate(model, tokenizer, prompt, gen_kwargs,
                                                        max_new_tokens, num_runs, device)
                elapsed += dt
                if not run_metrics:
                    continue
                metrics_list.append({k: float(np.mean([m[k] for m in run_metrics])) for k in run_metrics[0]})
                decoded_texts.extend(run_texts)
                # Perplexity always scored under the original model.
                perplexities.append(compute_generation_perplexity(original_model, tokenizer, prompt,
                                                                  run_texts[0], device))
            if not metrics_list:
                results[full_name] = {"error": "all prompts failed"}
                continue
            results[full_name] = _summarize(metrics_list, decoded_texts, perplexities,
                                            elapsed=elapsed, num_prompts=len(prompts))

    logger.info("--- Improvement from Hyperfitting (delta) ---")
    for method_name in methods:
        orig = results.get(f"orig_{method_name}", {})
        hyper = results.get(f"hyper_{method_name}", {})
        if "error" not in orig and "error" not in hyper:
            logger.info(f"  {method_name:<24} dTTR={hyper['mean_ttr'] - orig['mean_ttr']:+.4f} "
                        f"dBiRep={hyper['mean_bigram_rep'] - orig['mean_bigram_rep']:+.4f}")
    return results


class SemanticDiversity:
    """
    Embedding-based semantic diversity of generations (original vs. hyperfitted).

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
        self.diversity_metrics = SemanticDiversityMetrics(device)
        self.diversity_metrics.load_embedding_model()

    def generate_texts(self, model, prompts: List[str], max_new_tokens: int = 224) -> List[str]:
        """
        Generate texts for the given model and prompts.

        Args:
            model: the model to evaluate.
            prompts: the prompts to evaluate.
            max_new_tokens: the maximum new tokens to generate.
        """
        return [self.tokenizer.decode(generate_greedy(model, self.tokenizer, p, max_new_tokens, self.device),
                                      skip_special_tokens=True)
                for p in tqdm(prompts, desc="Generating")]

    def run(self, prompts: List[str], max_new_tokens: int = 224) -> Dict:
        """
        Run the semantic diversity evaluation.

        Args:
            prompts: the prompts to evaluate.
            max_new_tokens: the maximum new tokens to generate.
        """
        logger.info("EXPERIMENT: Semantic Diversity Evaluation")
        original_texts = self.generate_texts(self.original_model, prompts, max_new_tokens)
        hyperfitted_texts = self.generate_texts(self.hyperfitted_model, prompts, max_new_tokens)

        results = {}
        for name, texts in [("original", original_texts), ("hyperfitted", hyperfitted_texts)]:
            embeddings = self.diversity_metrics.get_sentence_embeddings(texts)
            results[name] = {
                "pairwise_diversity": self.diversity_metrics.compute_pairwise_diversity(embeddings),
                "self_bleu": compute_self_bleu(texts),
                "distinct_1": compute_distinct_n(texts, n=1),
                "distinct_2": compute_distinct_n(texts, n=2),
                "sample_texts": texts[:5],
            }
        return results
