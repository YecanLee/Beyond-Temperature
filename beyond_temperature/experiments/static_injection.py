"""
Core experiment 3: Static Injection Ablation (paper Section 3.5, Table 2).

Tests whether the rank reordering is a static, context-agnostic vocabulary bias.
We learn each token's mean rank improvement, inject ``alpha * delta`` into the
original model's logits, and sweep ``alpha``. The monotonic degradation falsifies
the static-bias hypothesis: the reordering must be dynamic and context-dependent.
"""

import logging
from typing import Dict, List
import numpy as np
import torch
from tqdm import tqdm

from ..metrics import GenerationMetrics
from ..modeling import build_generation_config
from . import ExperimentResult

logger = logging.getLogger(__name__)


class Experiment3_StaticInjection:
    """
    Inject a static per-token logit bias learned from the hyperfitted model.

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
        self.rank_correction = None

    def learn_rank_corrections(self, calibration_texts: List[str],
                               max_seq_length: int = 256) -> Dict[int, float]:
        """
        Learn each token's average rank improvement (original rank - hyperfitted rank).

        Args:
            calibration_texts: the calibration texts.
            max_seq_length: the maximum sequence length.
        """
        rank_improvements = {}
        for text in tqdm(calibration_texts, desc="Learning corrections"):
            input_ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)
            if input_ids.shape[1] > max_seq_length:
                input_ids = input_ids[:, :max_seq_length]

            self.original_model.eval()
            self.hyperfitted_model.eval()
            with torch.no_grad():
                orig_logits = self.original_model(input_ids).logits
                hyper_logits = self.hyperfitted_model(input_ids).logits

            orig_rankings = torch.argsort(orig_logits, dim=-1, descending=True)
            hyper_rankings = torch.argsort(hyper_logits, dim=-1, descending=True)
            seq_len = input_ids.shape[1]
            vocab_size = orig_logits.shape[-1]

            for pos in range(seq_len):
                for new_rank in range(min(100, vocab_size)):
                    token_id = hyper_rankings[0, pos, new_rank].item()
                    orig_rank_tensor = (orig_rankings[0, pos, :] == token_id).nonzero(as_tuple=True)[0]
                    if len(orig_rank_tensor) > 0:
                        improvement = orig_rank_tensor[0].item() - new_rank
                        rank_improvements.setdefault(token_id, []).append(improvement)

        self.rank_correction = {k: np.mean(v) for k, v in rank_improvements.items() if len(v) >= 5}
        logger.info(f"Learned corrections for {len(self.rank_correction)} tokens")
        return self.rank_correction

    def apply_synthetic_correction(self, logits: torch.Tensor, scale: float = 0.1) -> torch.Tensor:
        if self.rank_correction is None:
            raise ValueError("Must call learn_rank_corrections first")
        correction = torch.zeros_like(logits)
        for token_id, improvement in self.rank_correction.items():
            if token_id < logits.shape[-1]:
                correction[:, :, token_id] = improvement * scale
        return logits + correction

    def generate_with_synthetic_correction(self, prompt: str, max_new_tokens: int = 224,
                                           scale: float = 0.1) -> List[int]:
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        generated = input_ids.clone()
        self.original_model.eval()
        for _ in range(max_new_tokens):
            with torch.no_grad():
                logits = self.original_model(generated).logits[:, -1:, :]
                corrected = self.apply_synthetic_correction(logits, scale)
                next_token = corrected[:, -1, :].argmax(dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=-1)
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
        return generated[0].tolist()

    def _baseline_metrics(self, model, prompts, max_new_tokens, desc):
        metrics = []
        for prompt in tqdm(prompts, desc=desc):
            encoding = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
            max_length = input_ids.shape[1] + max_new_tokens
            with torch.no_grad():
                out = model.generate(
                    input_ids, attention_mask=attention_mask,
                    generation_config=build_generation_config(model, max_length=max_length),
                    do_sample=False, pad_token_id=self.tokenizer.eos_token_id,
                )
            metrics.append(GenerationMetrics.compute_all_metrics(out[0].tolist()[input_ids.shape[1]:]))
        return metrics

    def run(self, calibration_texts: List[str], test_prompts: List[str], max_new_tokens: int = 224,
            scales: List[float] = (0.01, 0.05, 0.1, 0.2, 0.5)) -> ExperimentResult:
        logger.info("=" * 60)
        logger.info("Experiment 3: Static Injection Ablation")
        logger.info("=" * 60)

        self.learn_rank_corrections(calibration_texts)

        results_by_scale = {}
        for scale in scales:
            logger.info(f"Testing scale={scale}")
            scale_metrics = []
            for prompt in tqdm(test_prompts, desc=f"Scale {scale}"):
                tokens = self.generate_with_synthetic_correction(prompt, max_new_tokens, scale)
                input_len = len(self.tokenizer.encode(prompt))
                scale_metrics.append(GenerationMetrics.compute_all_metrics(tokens[input_len:]))
            results_by_scale[scale] = {
                "mean_ttr": np.mean([m["ttr"] for m in scale_metrics]),
                "std_ttr": np.std([m["ttr"] for m in scale_metrics]),
                "mean_bigram_rep": np.mean([m["bigram_repetition"] for m in scale_metrics]),
                "mean_length": np.mean([m["length"] for m in scale_metrics]),
            }

        original_metrics = self._baseline_metrics(self.original_model, test_prompts, max_new_tokens, "Original model")
        hyperfitted_metrics = self._baseline_metrics(self.hyperfitted_model, test_prompts, max_new_tokens, "Hyperfitted model")

        baselines = {
            "original": {
                "mean_ttr": np.mean([m["ttr"] for m in original_metrics]),
                "std_ttr": np.std([m["ttr"] for m in original_metrics]),
                "mean_bigram_rep": np.mean([m["bigram_repetition"] for m in original_metrics]),
            },
            "hyperfitted": {
                "mean_ttr": np.mean([m["ttr"] for m in hyperfitted_metrics]),
                "std_ttr": np.std([m["ttr"] for m in hyperfitted_metrics]),
                "mean_bigram_rep": np.mean([m["bigram_repetition"] for m in hyperfitted_metrics]),
            },
        }

        logger.info(f"Original TTR={baselines['original']['mean_ttr']:.4f} | "
                    f"Hyperfitted TTR={baselines['hyperfitted']['mean_ttr']:.4f}")
        for scale, metrics in results_by_scale.items():
            logger.info(f"  Scale {scale}: TTR={metrics['mean_ttr']:.4f}")

        return ExperimentResult(
            experiment_name="static_injection",
            model_name="comparison",
            results={"baselines": baselines, "synthetic_by_scale": results_by_scale,
                     "num_corrections": len(self.rank_correction)},
            metadata={"num_calibration_texts": len(calibration_texts),
                      "num_test_prompts": len(test_prompts), "scales_tested": list(scales)},
        )


# Backwards-compatible alias (the experiment was previously called "synthetic hyperfitting").
Experiment3_SyntheticHyperfitting = Experiment3_StaticInjection
