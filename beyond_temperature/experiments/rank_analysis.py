"""
Core experiment 2: Rank Analysis (paper Sections 3.3-3.4, Table 1 + Figure 4).

Shows that hyperfitting changes **which tokens are top-ranked** (rank reordering),
not just the distribution shape: low Top-1 agreement, low Spearman correlation,
and a long tail of "promoted" tokens.

Also includes the teacher-forcing rank-shift analysis (Section 6 token-level
interpretation), which categorizes the provenance of the hyperfitted top-1.
"""

import logging
from typing import Dict, List
import numpy as np
import torch
from tqdm import tqdm

from ..metrics import RankAnalyzer
from . import ExperimentResult

logger = logging.getLogger(__name__)


class Experiment2_RankAnalysis:
    """
    Top-1 agreement, Spearman rank correlation, and promoted-token provenance.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        device: the device to use.
    """
    def __init__(self, original_model, hyperfitted_model, tokenizer, device: str = "cuda"):
        self.rank_analyzer = RankAnalyzer(original_model, hyperfitted_model, tokenizer, device)
        self.tokenizer = tokenizer
        self.device = device

    def run(self, eval_texts: List[str], max_seq_length: int = 256) -> ExperimentResult:
        logger.info("=" * 60)
        logger.info("Experiment 2: Rank Analysis")
        logger.info("=" * 60)

        all_top1_comparisons = []
        all_rank_correlations = []
        all_promoted_tokens = []

        for text in tqdm(eval_texts, desc="Analyzing ranks"):
            input_ids = self.tokenizer.encode(text, return_tensors="pt")
            if input_ids.shape[1] > max_seq_length:
                input_ids = input_ids[:, :max_seq_length]
            all_top1_comparisons.append(self.rank_analyzer.compare_top1_predictions(input_ids))
            all_rank_correlations.append(self.rank_analyzer.compute_rank_correlation(input_ids, top_k=100))
            all_promoted_tokens.extend(self.rank_analyzer.find_promoted_tokens(input_ids, threshold=50)[:20])

        aggregated_top1 = {
            "top1_agreement": np.mean([c["top1_agreement"] for c in all_top1_comparisons]),
            "hyper_top1_in_orig_top5": np.mean([c["hyper_top1_in_orig_top5"] for c in all_top1_comparisons]),
            "hyper_top1_in_orig_top10": np.mean([c["hyper_top1_in_orig_top10"] for c in all_top1_comparisons]),
            "hyper_top1_in_orig_top50": np.mean([c["hyper_top1_in_orig_top50"] for c in all_top1_comparisons]),
            "hyper_top1_in_orig_top100": np.mean([c["hyper_top1_in_orig_top100"] for c in all_top1_comparisons]),
        }
        aggregated_corr = {
            "mean_rank_correlation": np.mean([c["mean_rank_correlation"] for c in all_rank_correlations]),
            "std_rank_correlation": np.std([c["mean_rank_correlation"] for c in all_rank_correlations]),
        }
        all_promoted_tokens.sort(key=lambda x: x["rank_improvement"], reverse=True)
        top_promoted = all_promoted_tokens[:100]

        logger.info(f"Top-1 Agreement: {aggregated_top1['top1_agreement']:.4f} | "
                    f"Mean Rank Corr (top-100): {aggregated_corr['mean_rank_correlation']:.4f}")
        for i, token_info in enumerate(top_promoted[:10]):
            logger.info(f"  {i + 1}. '{token_info['token_str']}': rank {token_info['original_rank']} "
                        f"-> {token_info['hyperfitted_rank']} (+{token_info['rank_improvement']})")

        return ExperimentResult(
            experiment_name="rank_analysis",
            model_name="comparison",
            results={"top1_comparison": aggregated_top1, "rank_correlation": aggregated_corr,
                     "promoted_tokens": top_promoted},
            metadata={"num_eval_texts": len(eval_texts), "max_seq_length": max_seq_length},
        )


def teacher_forcing_rank_shift(original_model, hyperfitted_model, tokenizer, eval_texts,
                               max_seq_length: int = 256, device: str = "cuda") -> Dict:
    """
    Categorize the provenance (original rank) of the hyperfitted top-1 token under
    teacher forcing (fixed human-written contexts), as in the Section 6 interpretation.
    """
    logger.info("=" * 60)
    logger.info("Teacher-Forcing Rank Shift Analysis")
    logger.info("=" * 60)

    rank_categories = {
        "rank_1": 0, "rank_2_10": 0, "rank_11_50": 0,
        "rank_51_100": 0, "rank_101_500": 0, "rank_501_plus": 0,
    }
    total_positions = 0

    for text in tqdm(eval_texts, desc="Teacher-forcing rank analysis"):
        input_ids = tokenizer.encode(text, return_tensors="pt")
        if input_ids.shape[1] > max_seq_length:
            input_ids = input_ids[:, :max_seq_length]
        input_ids = input_ids.to(device)

        original_model.eval()
        hyperfitted_model.eval()
        with torch.inference_mode():
            orig_logits = original_model(input_ids).logits
            hyper_logits = hyperfitted_model(input_ids).logits

        orig_rankings = torch.argsort(orig_logits, dim=-1, descending=True)
        hyper_rankings = torch.argsort(hyper_logits, dim=-1, descending=True)

        for pos in range(input_ids.shape[1]):
            hyper_top1 = hyper_rankings[0, pos, 0].item()
            orig_full = orig_rankings[0, pos, :].tolist()
            rank = orig_full.index(hyper_top1) + 1 if hyper_top1 in orig_full else len(orig_full) + 1
            if rank == 1:
                rank_categories["rank_1"] += 1
            elif rank <= 10:
                rank_categories["rank_2_10"] += 1
            elif rank <= 50:
                rank_categories["rank_11_50"] += 1
            elif rank <= 100:
                rank_categories["rank_51_100"] += 1
            elif rank <= 500:
                rank_categories["rank_101_500"] += 1
            else:
                rank_categories["rank_501_plus"] += 1
            total_positions += 1

    rank_percentages = {k: v / total_positions for k, v in rank_categories.items()}
    for k, v in rank_categories.items():
        logger.info(f"  {k}: {v} ({rank_percentages[k] * 100:.1f}%)")

    return {"rank_categories": rank_categories, "rank_percentages": rank_percentages,
            "total_positions": total_positions}
