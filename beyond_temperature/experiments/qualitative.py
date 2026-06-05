"""
Core experiment 5: Qualitative Analysis of Token Promotion (paper Sections 3.4 / 6).

- :class:`TokenCategoryAnalyzer`: categorize promoted tokens (content/function
  word, punctuation, subword, ...).
- :class:`ContextualPromotionAnalyzer`: inspect the context around promotions and
  whether they avoid repetition.
- :class:`QualitativeAnalysis`: full driver combining the two.
- :func:`qualitative_examples`: a compact table of the most dramatic promotions.
"""

import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass
class TokenCategory:
    CONTENT_WORD = "content_word"
    FUNCTION_WORD = "function_word"
    PUNCTUATION = "punctuation"
    NUMBER = "number"
    SUBWORD = "subword"
    RARE_WORD = "rare_word"
    FOREIGN = "foreign"
    SPECIAL = "special"
    OTHER = "other"


FUNCTION_WORDS = {
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
    'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'shall',
    'can', 'need', 'dare', 'ought', 'used', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by',
    'from', 'as', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between',
    'under', 'again', 'further', 'then', 'once', 'and', 'but', 'or', 'nor', 'so', 'yet', 'both',
    'either', 'neither', 'not', 'only', 'own', 'same', 'than', 'too', 'very', 'just', 'also',
    'now', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'each', 'every', 'few', 'more',
    'most', 'other', 'some', 'such', 'no', 'any', 'this', 'that', 'these', 'those', 'i', 'me',
    'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours', 'yourself', 'he',
    'him', 'his', 'himself', 'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they',
    'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'whose',
}


class TokenCategoryAnalyzer:
    """
    Categorize which kinds of tokens hyperfitting promotes.

    Args:
        tokenizer: the tokenizer.
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.function_words = FUNCTION_WORDS
        self.token_frequencies = {
            i: 1.0 / (np.log(i + 2)) for i in range(self.tokenizer.vocab_size)
        }

    def categorize_token(self, token_id: int) -> str:
        """
        Categorize a token into one of the token categories.

        Args:
            token_id: the ID of the token.
        """
        try:
            token_str = self.tokenizer.decode([token_id]).strip().lower()
        except Exception:
            return TokenCategory.OTHER

        if token_id in self.tokenizer.all_special_ids:
            return TokenCategory.SPECIAL
        if re.match(r'^[^\w\s]+$', token_str) or token_str in '.,!?;:\'"()-[]{}':
            return TokenCategory.PUNCTUATION
        if re.match(r'^[\d.,]+$', token_str):
            return TokenCategory.NUMBER

        raw_token = self.tokenizer.convert_ids_to_tokens([token_id])[0]
        if raw_token and raw_token[0] in ('#', 'Ġ', '▁', 'Ċ'):
            clean_token = re.sub(r'^[#Ġ▁Ċ]+', '', raw_token).lower()
            if clean_token in self.function_words:
                return TokenCategory.FUNCTION_WORD
            return TokenCategory.SUBWORD
        if not token_str.isascii():
            return TokenCategory.FOREIGN
        if token_str in self.function_words:
            return TokenCategory.FUNCTION_WORD
        if self.token_frequencies.get(token_id, 0) < 0.001:
            return TokenCategory.RARE_WORD
        return TokenCategory.CONTENT_WORD

    def analyze_promoted_tokens(self, promoted_tokens: List[Dict]) -> Dict:
        category_counts = Counter()
        category_improvements = defaultdict(list)
        category_examples = defaultdict(list)

        for token_info in promoted_tokens:
            token_id = token_info['token_id']
            category = self.categorize_token(token_id)
            category_counts[category] += 1
            category_improvements[category].append(token_info['rank_improvement'])
            if len(category_examples[category]) < 10:
                category_examples[category].append({
                    'token': token_info.get('token_str', self.tokenizer.decode([token_id])),
                    'original_rank': token_info['original_rank'],
                    'hyperfitted_rank': token_info['hyperfitted_rank'],
                    'improvement': token_info['rank_improvement'],
                })

        total = len(promoted_tokens)
        results = {'total_promoted_tokens': total, 'category_distribution': {},
                   'category_mean_improvement': {}, 'category_examples': dict(category_examples)}
        for category, count in category_counts.items():
            results['category_distribution'][category] = {
                'count': count, 'percentage': count / total * 100 if total > 0 else 0,
            }
            improvements = category_improvements[category]
            results['category_mean_improvement'][category] = {
                'mean': np.mean(improvements) if improvements else 0,
                'std': np.std(improvements) if improvements else 0,
                'max': max(improvements) if improvements else 0,
            }
        return results


class ContextualPromotionAnalyzer:
    """Inspect the context around each promotion and entropy change.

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

    def analyze_promotion_contexts(self, input_ids: torch.Tensor, top_k_promoted: int = 10) -> List[Dict]:
        input_ids = input_ids.to(self.device)
        self.original_model.eval()
        self.hyperfitted_model.eval()
        with torch.inference_mode():
            orig_logits = self.original_model(input_ids).logits
            hyper_logits = self.hyperfitted_model(input_ids).logits

        orig_rankings = torch.argsort(orig_logits, dim=-1, descending=True)
        hyper_rankings = torch.argsort(hyper_logits, dim=-1, descending=True)
        batch_size, seq_len, vocab_size = orig_logits.shape

        analyses = []
        for b in range(batch_size):
            for pos in range(1, seq_len):
                hyper_top1 = hyper_rankings[b, pos, 0].item()
                orig_top1 = orig_rankings[b, pos, 0].item()
                if hyper_top1 == orig_top1:
                    continue
                orig_rank = (orig_rankings[b, pos] == hyper_top1).nonzero(as_tuple=True)[0]
                orig_rank = orig_rank[0].item() if len(orig_rank) > 0 else vocab_size
                if orig_rank <= 10:
                    continue
                context_ids = input_ids[b, max(0, pos - 10):pos].tolist()
                recent_tokens = input_ids[b, max(0, pos - 5):pos].tolist()
                orig_entropy = -torch.sum(F.softmax(orig_logits[b, pos], dim=-1)
                                          * F.log_softmax(orig_logits[b, pos], dim=-1)).item()
                hyper_entropy = -torch.sum(F.softmax(hyper_logits[b, pos], dim=-1)
                                           * F.log_softmax(hyper_logits[b, pos], dim=-1)).item()
                analyses.append({
                    'position': pos,
                    'context': self.tokenizer.decode(context_ids),
                    'promoted_token': self.tokenizer.decode([hyper_top1]),
                    'promoted_token_id': hyper_top1,
                    'original_choice': self.tokenizer.decode([orig_top1]),
                    'original_choice_id': orig_top1,
                    'original_rank_of_promoted': orig_rank,
                    'avoids_repetition': orig_top1 in recent_tokens and hyper_top1 not in recent_tokens,
                    'original_entropy': orig_entropy,
                    'hyperfitted_entropy': hyper_entropy,
                    'entropy_reduction': orig_entropy - hyper_entropy,
                })
        analyses.sort(key=lambda x: x['original_rank_of_promoted'], reverse=True)
        return analyses[:top_k_promoted * batch_size]


class QualitativeAnalysis:
    """Full qualitative analysis: token categories + promotion contexts.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        device: the device to use.
    """

    def __init__(self, original_model, hyperfitted_model, tokenizer, device: str = "cuda"):
        self.category_analyzer = TokenCategoryAnalyzer(tokenizer)
        self.context_analyzer = ContextualPromotionAnalyzer(original_model, hyperfitted_model,
                                                             tokenizer, device)
        self.tokenizer = tokenizer

    def run(self, eval_texts: List[str], promoted_tokens: List[Dict],
            max_seq_length: int = 256) -> Dict:
        """
        Run the qualitative analysis.

        Args:
            eval_texts: the evaluation texts.
            promoted_tokens: the promoted tokens.
            max_seq_length: the maximum sequence length.
        """
        logger.info("Qualitative Analysis of Token Promotion")
        category_results = self.category_analyzer.analyze_promoted_tokens(promoted_tokens)

        all_context_analyses = []
        for text in tqdm(eval_texts[:20], desc="Analyzing contexts"):
            input_ids = self.tokenizer.encode(text, return_tensors="pt")
            if input_ids.shape[1] > max_seq_length:
                input_ids = input_ids[:, :max_seq_length]
            all_context_analyses.extend(self.context_analyzer.analyze_promotion_contexts(input_ids))

        total = len(all_context_analyses)
        rep_avoid = sum(1 for a in all_context_analyses if a['avoids_repetition'])
        entropy_reductions = [a['entropy_reduction'] for a in all_context_analyses]
        summary = {
            'total_promotions_analyzed': total,
            'repetition_avoidance_rate': rep_avoid / total if total > 0 else 0,
            'mean_entropy_reduction': np.mean(entropy_reductions) if entropy_reductions else 0,
            'std_entropy_reduction': np.std(entropy_reductions) if entropy_reductions else 0,
        }
        return {'category_analysis': category_results,
                'context_analyses': all_context_analyses[:100], 'summary': summary}


def qualitative_examples(original_model, hyperfitted_model, tokenizer, eval_texts,
                         max_seq_length: int = 256, num_examples: int = 30,
                         device: str = "cuda") -> Dict:
    """
    Collect a compact table of the most dramatic context-dependent promotions.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        eval_texts: the evaluation texts.
        max_seq_length: the maximum sequence length.
    logger.info("EXPERIMENT: Qualitative Token Promotion Examples")
        num_examples: the number of examples to collect.
        device: the device to use.
    """

    examples = []
    for text in tqdm(eval_texts[:50], desc="Collecting promotion examples"):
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

        for pos in range(5, input_ids.shape[1]):
            orig_top1 = orig_rankings[0, pos, 0].item()
            hyper_top1 = hyper_rankings[0, pos, 0].item()
            if orig_top1 == hyper_top1:
                continue
            orig_full = orig_rankings[0, pos, :].tolist()
            orig_rank = orig_full.index(hyper_top1) + 1 if hyper_top1 in orig_full else 99999
            if orig_rank < 3:
                continue
            recent = input_ids[0, max(0, pos - 5):pos].tolist()
            examples.append({
                "context": tokenizer.decode(input_ids[0, max(0, pos - 8):pos].tolist(),
                                            skip_special_tokens=True).strip(),
                "original_choice": tokenizer.decode([orig_top1]).strip(),
                "promoted_choice": tokenizer.decode([hyper_top1]).strip(),
                "actual_next_token": tokenizer.decode([input_ids[0, pos].item()]).strip(),
                "original_rank_of_promoted": orig_rank,
                "avoids_repetition": orig_top1 in recent and hyper_top1 not in recent,
                "position": pos,
            })

    examples.sort(key=lambda x: x["original_rank_of_promoted"], reverse=True)
    examples = examples[:num_examples]
    deep_tail = [e for e in examples if e["original_rank_of_promoted"] > 10]
    local_explore = [e for e in examples if 2 <= e["original_rank_of_promoted"] <= 10]
    rep_avoid = [e for e in examples if e["avoids_repetition"]]
    logger.info(f"Collected {len(examples)} examples | deep-tail={len(deep_tail)} "
                f"local={len(local_explore)} rep-avoid={len(rep_avoid)}")

    return {
        "examples": examples,
        "summary": {
            "total": len(examples),
            "deep_tail_count": len(deep_tail),
            "local_exploration_count": len(local_explore),
            "repetition_avoidance_count": len(rep_avoid),
            "repetition_avoidance_rate": len(rep_avoid) / len(examples) if examples else 0,
        },
    }
