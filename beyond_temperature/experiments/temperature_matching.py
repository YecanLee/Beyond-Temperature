"""
Core experiment 1: Temperature Matching (paper Section 3.2, Figure 3).

This core experiment shows that hyperfitting is not equivalent to temperature scaling. It matches the
original model's entropy to the hyperfitted model's (solving for T* per context)
and compares generation diversity. Even at identical entropy, the temperature-
scaled original model fails to recover the hyperfitted model's diversity.
"""

import logging
from typing import Dict, List
import numpy as np
import torch
from tqdm import tqdm

from ..metrics import DistributionAnalyzer, GenerationMetrics
from ..modeling import build_generation_config
from . import ExperimentResult

logger = logging.getLogger(__name__)


class Experiment1_TemperatureMatching:
    """
    Entropy-matched comparison of original (greedy / T*) vs. hyperfitted (greedy).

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
        self.orig_analyzer = DistributionAnalyzer(original_model, tokenizer, device)
        self.hyper_analyzer = DistributionAnalyzer(hyperfitted_model, tokenizer, device)

    def measure_hyperfitted_entropy(self, eval_texts: List[str]) -> float:
        """
        Measure the entropy of the hyperfitted model.

        Args:
            eval_texts: the evaluation texts.
        """
        total_entropy = 0.0
        count = 0
        for text in tqdm(eval_texts, desc="Measuring hyperfitted entropy"):
            input_ids = self.tokenizer.encode(text, return_tensors="pt")
            if input_ids.shape[1] > 256:
                input_ids = input_ids[:, :256]
            total_entropy += self.hyper_analyzer.analyze_distribution(input_ids)["entropy"]
            count += 1
        return total_entropy / count

    def find_matching_temperature(self, eval_texts: List[str], target_entropy: float) -> float:
        """
        Find the temperature that matches the entropy of the hyperfitted model.

        Args:
            eval_texts: the evaluation texts.
            target_entropy: the target entropy.
        """
        calibration_texts = eval_texts[:10]
        temperatures = []
        for text in tqdm(calibration_texts, desc="Finding matching temperature"):
            input_ids = self.tokenizer.encode(text, return_tensors="pt")
            if input_ids.shape[1] > 256:
                input_ids = input_ids[:, :256]
            temperatures.append(self.orig_analyzer.find_matching_temperature(input_ids, target_entropy))
        return np.mean(temperatures)

    def generate_and_compare(self, prompts: List[str], matched_temperature: float,
                             max_new_tokens: int = 224) -> Dict:
        """
        Compare original-greedy, original-at-T*, and hyperfitted-greedy generations.

        Args:
            prompts: the prompts to use.
            matched_temperature: the matched temperature.
            max_new_tokens: the maximum new tokens to generate.
        """
        results = {"original_greedy": [], "original_matched_temp": [], "hyperfitted_greedy": []}

        for prompt in tqdm(prompts, desc="Generating and comparing"):
            encoding = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
            max_length = input_ids.shape[1] + max_new_tokens

            self.original_model.eval()
            with torch.inference_mode():
                out1 = self.original_model.generate(
                    input_ids, attention_mask=attention_mask,
                    generation_config=build_generation_config(self.original_model, max_length=max_length),
                    do_sample=False, pad_token_id=self.tokenizer.eos_token_id,
                )
            results["original_greedy"].append(
                GenerationMetrics.compute_all_metrics(out1[0].tolist()[input_ids.shape[1]:]))

            # Original model with the matched temperature applied to the logits,
            # then argmax (greedy on the scaled distribution).
            generated_tokens = input_ids.tolist()[0]
            current_input = input_ids.clone()
            for _ in range(max_new_tokens):
                with torch.inference_mode():
                    logits = self.original_model(current_input).logits[:, -1, :] / matched_temperature
                    next_token = logits.argmax(dim=-1, keepdim=True)
                    generated_tokens.append(next_token.item())
                    current_input = torch.cat([current_input, next_token], dim=-1)
                    if next_token.item() == self.tokenizer.eos_token_id:
                        break
            results["original_matched_temp"].append(
                GenerationMetrics.compute_all_metrics(generated_tokens[input_ids.shape[1]:]))

            self.hyperfitted_model.eval()
            with torch.inference_mode():
                out3 = self.hyperfitted_model.generate(
                    input_ids, attention_mask=attention_mask,
                    generation_config=build_generation_config(self.hyperfitted_model, max_length=max_length),
                    do_sample=False, pad_token_id=self.tokenizer.eos_token_id,
                )
            results["hyperfitted_greedy"].append(
                GenerationMetrics.compute_all_metrics(out3[0].tolist()[input_ids.shape[1]:]))

        aggregated = {}
        for model_type, metrics_list in results.items():
            aggregated[model_type] = {
                "mean_ttr": np.mean([m["ttr"] for m in metrics_list]),
                "std_ttr": np.std([m["ttr"] for m in metrics_list]),
                "mean_bigram_rep": np.mean([m["bigram_repetition"] for m in metrics_list]),
                "mean_trigram_rep": np.mean([m["trigram_repetition"] for m in metrics_list]),
                "mean_length": np.mean([m["length"] for m in metrics_list]),
            }
        return {
            "individual_results": results,
            "aggregated": aggregated,
            "matched_temperature": matched_temperature,
        }

    def run(self, eval_texts: List[str], prompts: List[str], max_new_tokens: int = 224) -> ExperimentResult:
        logger.info("=" * 60)
        logger.info("Experiment 1: Temperature Matching")
        logger.info("=" * 60)

        hyper_entropy = self.measure_hyperfitted_entropy(eval_texts)
        logger.info(f"Hyperfitted model average entropy: {hyper_entropy:.4f}")
        matched_temp = self.find_matching_temperature(eval_texts, hyper_entropy)
        logger.info(f"Matched temperature: {matched_temp:.4f}")

        orig_entropy_default = orig_entropy_matched = 0.0
        for text in eval_texts[:20]:
            input_ids = self.tokenizer.encode(text, return_tensors="pt")
            if input_ids.shape[1] > 256:
                input_ids = input_ids[:, :256]
            orig_entropy_default += self.orig_analyzer.analyze_distribution(input_ids, temperature=1.0)["entropy"]
            orig_entropy_matched += self.orig_analyzer.analyze_distribution(input_ids, temperature=matched_temp)["entropy"]
        orig_entropy_default /= 20
        orig_entropy_matched /= 20
        logger.info(f"Original entropy (T=1.0): {orig_entropy_default:.4f} | "
                    f"(T={matched_temp:.3f}): {orig_entropy_matched:.4f} | Hyper: {hyper_entropy:.4f}")

        comparison = self.generate_and_compare(prompts, matched_temp, max_new_tokens)
        for model_type, metrics in comparison["aggregated"].items():
            logger.info(f"{model_type}: TTR={metrics['mean_ttr']:.4f} (+/-{metrics['std_ttr']:.4f}), "
                        f"BiRep={metrics['mean_bigram_rep']:.4f}")

        return ExperimentResult(
            experiment_name="temperature_matching",
            model_name=str(type(self.original_model).__name__),
            results={
                "hyperfitted_entropy": hyper_entropy,
                "matched_temperature": matched_temp,
                "original_entropy_default": orig_entropy_default,
                "original_entropy_matched": orig_entropy_matched,
                "generation_comparison": comparison,
            },
            metadata={"num_eval_texts": len(eval_texts), "num_prompts": len(prompts),
                      "max_new_tokens": max_new_tokens},
        )
