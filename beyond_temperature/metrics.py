"""
Metrics for the Beyond-Temperature analysis.

Consolidates every metric and analyzer that was previously duplicated across
the experiment scripts:

- Surface diversity: Type-Token Ratio, n-gram repetition, Distinct-n, Self-BLEU
- Distributional: entropy, top-k mass, effective dimensionality (participation ratio)
- Likelihood: (generation) perplexity
- Analyzers: :class:`DistributionAnalyzer`, :class:`RankAnalyzer`
- :class:`GenerationMetrics` and :class:`SemanticDiversityMetrics`
"""

import logging
from collections import Counter
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Surface-level diversity / repetition metrics
# ---------------------------------------------------------------------------
def compute_ttr(tokens: List[int], window_size: int = 96) -> float:
    """Type-Token Ratio over the last ``window_size`` tokens (higher = more diverse)."""
    if len(tokens) == 0:
        return 0.0
    if len(tokens) > window_size:
        tokens = tokens[-window_size:]
    return len(set(tokens)) / len(tokens)


def compute_ngram_repetition(tokens: List[int], n: int = 2) -> float:
    """n-gram repetition rate, ``1 - unique_ngrams / total_ngrams`` (lower = better)."""
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return 1 - (len(set(ngrams)) / len(ngrams))


def compute_distinct_n(texts: List[str], n: int = 2) -> float:
    """Distinct-n: ratio of unique n-grams to total n-grams across ``texts``."""
    all_ngrams = []
    for text in texts:
        tokens = text.lower().split()
        all_ngrams.extend(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def compute_self_bleu(texts: List[str], n_gram: int = 4) -> float:
    """Self-BLEU (lower = more diverse): mean clipped n-gram precision vs. the rest."""
    def get_ngrams(text: str, n: int) -> Counter:
        tokens = text.lower().split()
        return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

    if len(texts) < 2:
        return 0.0

    bleu_scores = []
    for i, hypothesis in enumerate(texts):
        references = [texts[j] for j in range(len(texts)) if j != i]
        hyp_ngrams = get_ngrams(hypothesis, n_gram)
        if not hyp_ngrams:
            continue
        ref_ngrams = Counter()
        for ref in references:
            ref_ngrams.update(get_ngrams(ref, n_gram))
        clipped = sum(min(count, ref_ngrams[ng]) for ng, count in hyp_ngrams.items())
        total = sum(hyp_ngrams.values())
        if total > 0:
            bleu_scores.append(clipped / total)
    return float(np.mean(bleu_scores)) if bleu_scores else 0.0


def compute_all_metrics(generated_tokens: List[int], ttr_window: int = 96) -> Dict:
    """Bundle of surface metrics for a single generated token sequence."""
    return {
        "length": len(generated_tokens),
        "ttr": compute_ttr(generated_tokens, window_size=ttr_window),
        "bigram_repetition": compute_ngram_repetition(generated_tokens, n=2),
        "trigram_repetition": compute_ngram_repetition(generated_tokens, n=3),
        "4gram_repetition": compute_ngram_repetition(generated_tokens, n=4),
        "unique_tokens": len(set(generated_tokens)),
        "unique_ratio": len(set(generated_tokens)) / len(generated_tokens) if generated_tokens else 0,
    }


# ---------------------------------------------------------------------------
# Distributional metrics
# ---------------------------------------------------------------------------
def compute_sequence_entropy(probs: torch.Tensor) -> float:
    """Mean entropy of a probability distribution tensor ``[..., vocab]`` (nats)."""
    probs = probs.clamp(min=1e-10)
    entropy = -torch.sum(probs * torch.log(probs), dim=-1)
    return entropy.mean().item()


def compute_top_k_probability(logits: torch.Tensor, k: int = 1) -> float:
    """Average cumulative probability mass of the top-``k`` tokens."""
    probs = F.softmax(logits, dim=-1)
    top_k_probs, _ = torch.topk(probs, k, dim=-1)
    return top_k_probs.sum(dim=-1).mean().item()


def compute_effective_dimensionality(hidden_states: torch.Tensor) -> float:
    """Participation ratio of the activation covariance (effective dimensionality).

    ``PR = (sum eigenvalues)^2 / sum(eigenvalues^2)``.
    """
    h = hidden_states.view(-1, hidden_states.shape[-1]).float()
    h_centered = h - h.mean(dim=0)
    cov = torch.mm(h_centered.T, h_centered) / h.shape[0]
    try:
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=1e-10)
        pr = (eigvals.sum() ** 2) / (eigvals ** 2).sum()
        return pr.item()
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Likelihood metrics
# ---------------------------------------------------------------------------
def compute_perplexity(model, input_ids: torch.Tensor, device: str = "cuda") -> float:
    """Teacher-forced perplexity on ``input_ids``."""
    model.eval()
    input_ids = input_ids.to(device)
    with torch.no_grad():
        logits = model(input_ids).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
    return torch.exp(loss).item()


def compute_generation_perplexity(model, tokenizer, prompt: str, generated_text: str,
                                  device: str = "cuda") -> float:
    """Perplexity of ``generated_text`` under ``model``, conditioned on ``prompt``.

    Only the continuation tokens contribute to the loss; the prompt is masked.
    """
    full_text = prompt + generated_text
    enc = tokenizer(full_text, return_tensors="pt", truncation=True,
                    max_length=1024, add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)

    prompt_len = tokenizer(prompt, return_tensors="pt",
                           add_special_tokens=True)["input_ids"].shape[1]
    if prompt_len >= input_ids.shape[1]:
        return float("nan")

    labels = input_ids.clone()
    labels[0, :prompt_len] = -100

    model.eval()
    with torch.no_grad():
        loss = model(input_ids, labels=labels).loss
    return float(torch.exp(loss).item())


# ---------------------------------------------------------------------------
# Analyzers
# ---------------------------------------------------------------------------
class DistributionAnalyzer:
    """Analyze the next-token prediction distribution of a single model."""

    def __init__(self, model, tokenizer, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def get_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        input_ids = input_ids.to(self.device)
        with torch.no_grad():
            return self.model(input_ids).logits

    def analyze_distribution(self, input_ids: torch.Tensor, temperature: float = 1.0) -> Dict:
        """Return entropy and top-k mass for the (temperature-scaled) distribution."""
        logits = self.get_logits(input_ids)
        scaled_logits = logits / temperature
        probs = F.softmax(scaled_logits, dim=-1)
        return {
            "entropy": compute_sequence_entropy(probs),
            "top1_prob": compute_top_k_probability(scaled_logits, k=1),
            "top3_prob": compute_top_k_probability(scaled_logits, k=3),
            "top5_prob": compute_top_k_probability(scaled_logits, k=5),
            "top10_prob": compute_top_k_probability(scaled_logits, k=10),
        }

    def find_matching_temperature(self, input_ids: torch.Tensor, target_entropy: float,
                                  tolerance: float = 0.01, max_iterations: int = 50) -> float:
        """Binary-search the temperature ``T`` such that ``H(softmax(logits/T)) ~= target``."""
        logits = self.get_logits(input_ids)
        low, high = 0.01, 5.0
        for _ in range(max_iterations):
            mid = (low + high) / 2
            probs = F.softmax(logits / mid, dim=-1)
            current_entropy = compute_sequence_entropy(probs)
            if abs(current_entropy - target_entropy) < tolerance:
                return mid
            if current_entropy > target_entropy:
                high = mid  # need a lower (sharper) temperature
            else:
                low = mid   # need a higher (flatter) temperature
        return (low + high) / 2


class RankAnalyzer:
    """Compare token rankings between an original and a hyperfitted model."""

    def __init__(self, original_model, hyperfitted_model, tokenizer, device: str = "cuda"):
        self.original_model = original_model
        self.hyperfitted_model = hyperfitted_model
        self.tokenizer = tokenizer
        self.device = device

    def get_rankings(self, model, input_ids: torch.Tensor) -> torch.Tensor:
        model.eval()
        input_ids = input_ids.to(self.device)
        with torch.no_grad():
            logits = model(input_ids).logits
            return torch.argsort(logits, dim=-1, descending=True)

    def compare_top1_predictions(self, input_ids: torch.Tensor) -> Dict:
        """Top-1 agreement and the rate at which the hyperfitted top-1 falls in the
        original model's top-k."""
        orig_rankings = self.get_rankings(self.original_model, input_ids)
        hyper_rankings = self.get_rankings(self.hyperfitted_model, input_ids)
        batch_size, seq_len, vocab_size = orig_rankings.shape

        results = {
            "top1_agreement": 0.0,
            "hyper_top1_in_orig_top5": 0.0,
            "hyper_top1_in_orig_top10": 0.0,
            "hyper_top1_in_orig_top50": 0.0,
            "hyper_top1_in_orig_top100": 0.0,
            "total_positions": 0,
        }

        for b in range(batch_size):
            for pos in range(seq_len):
                orig_top1 = orig_rankings[b, pos, 0].item()
                hyper_top1 = hyper_rankings[b, pos, 0].item()
                orig_top_k = orig_rankings[b, pos, :].tolist()

                if orig_top1 == hyper_top1:
                    results["top1_agreement"] += 1

                hyper_top1_orig_rank = (
                    orig_top_k.index(hyper_top1) if hyper_top1 in orig_top_k else vocab_size
                )
                if hyper_top1_orig_rank < 5:
                    results["hyper_top1_in_orig_top5"] += 1
                if hyper_top1_orig_rank < 10:
                    results["hyper_top1_in_orig_top10"] += 1
                if hyper_top1_orig_rank < 50:
                    results["hyper_top1_in_orig_top50"] += 1
                if hyper_top1_orig_rank < 100:
                    results["hyper_top1_in_orig_top100"] += 1
                results["total_positions"] += 1

        total = results["total_positions"]
        for key in list(results.keys()):
            if key != "total_positions":
                results[key] /= total
        return results

    def compute_rank_correlation(self, input_ids: torch.Tensor, top_k: int = 100) -> Dict:
        """Spearman rank correlation of the original top-k tokens vs. their hyperfitted ranks."""
        orig_rankings = self.get_rankings(self.original_model, input_ids)
        hyper_rankings = self.get_rankings(self.hyperfitted_model, input_ids)
        batch_size, seq_len, _ = orig_rankings.shape

        correlations = []
        for b in range(batch_size):
            for pos in range(seq_len):
                orig_top_k = orig_rankings[b, pos, :top_k].cpu().numpy()
                hyper_full = hyper_rankings[b, pos, :].cpu().numpy()
                hyper_ranks = []
                for token_id in orig_top_k:
                    idx = np.where(hyper_full == token_id)[0]
                    hyper_ranks.append(idx[0] if len(idx) > 0 else len(hyper_full))
                if len(set(hyper_ranks)) > 1:
                    corr, _ = spearmanr(list(range(top_k)), hyper_ranks)
                    if not np.isnan(corr):
                        correlations.append(corr)

        return {
            "mean_rank_correlation": np.mean(correlations) if correlations else 0.0,
            "std_rank_correlation": np.std(correlations) if correlations else 0.0,
            "num_positions": len(correlations),
        }

    def find_promoted_tokens(self, input_ids: torch.Tensor, threshold: int = 50) -> List[Dict]:
        """Tokens in the hyperfitted top-10 but outside the original top-``threshold``."""
        orig_rankings = self.get_rankings(self.original_model, input_ids)
        hyper_rankings = self.get_rankings(self.hyperfitted_model, input_ids)
        batch_size, seq_len, vocab_size = orig_rankings.shape

        promoted_tokens = []
        for b in range(batch_size):
            for pos in range(seq_len):
                hyper_top10 = set(hyper_rankings[b, pos, :10].tolist())
                orig_top_threshold = set(orig_rankings[b, pos, :threshold].tolist())
                for token_id in hyper_top10 - orig_top_threshold:
                    orig_full = orig_rankings[b, pos, :].tolist()
                    orig_rank = orig_full.index(token_id) if token_id in orig_full else vocab_size
                    hyper_full = hyper_rankings[b, pos, :].tolist()
                    hyper_rank = hyper_full.index(token_id) if token_id in hyper_full else vocab_size
                    promoted_tokens.append({
                        "token_id": token_id,
                        "token_str": self.tokenizer.decode([token_id]),
                        "original_rank": orig_rank,
                        "hyperfitted_rank": hyper_rank,
                        "rank_improvement": orig_rank - hyper_rank,
                        "position": pos,
                        "batch": b,
                    })

        promoted_tokens.sort(key=lambda x: x["rank_improvement"], reverse=True)
        return promoted_tokens


class GenerationMetrics:
    """Thin namespace wrapper around the module-level generation metrics."""

    @staticmethod
    def compute_all_metrics(generated_tokens: List[int], ttr_window: int = 96) -> Dict:
        return compute_all_metrics(generated_tokens, ttr_window=ttr_window)

    @staticmethod
    def compute_dataset_overlap(generated_tokens: List[int],
                                training_tokens: List[List[int]]) -> Dict:
        """Longest n-gram overlap between a generation and the training data."""
        training_ngrams = {}
        for n in range(3, 20):
            training_ngrams[n] = set()
            for seq in training_tokens:
                for i in range(len(seq) - n + 1):
                    training_ngrams[n].add(tuple(seq[i:i + n]))

        max_overlap = 0
        for n in range(19, 2, -1):
            for i in range(len(generated_tokens) - n + 1):
                ngram = tuple(generated_tokens[i:i + n])
                if n in training_ngrams and ngram in training_ngrams[n]:
                    max_overlap = max(max_overlap, n)
                    break
            if max_overlap >= n:
                break
        return {"max_overlap_length": max_overlap}


class SemanticDiversityMetrics:
    """Embedding-based semantic diversity (optional sentence-transformers backend)."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.embedding_model = None

    def load_embedding_model(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer(model_name, device=self.device)
            logger.info(f"Loaded embedding model: {model_name}")
        except ImportError:
            logger.warning("sentence-transformers not installed; using TF-IDF fallback.")
            self.embedding_model = None

    def get_sentence_embeddings(self, texts: List[str]) -> np.ndarray:
        if self.embedding_model is not None:
            return self.embedding_model.encode(texts, convert_to_numpy=True)
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(max_features=512)
        return vectorizer.fit_transform(texts).toarray()

    def compute_pairwise_diversity(self, embeddings: np.ndarray) -> Dict:
        from scipy.spatial.distance import cosine as cosine_distance

        n = len(embeddings)
        if n < 2:
            return {"mean_distance": 0, "std_distance": 0, "min_distance": 0, "max_distance": 0}
        distances = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = cosine_distance(embeddings[i], embeddings[j])
                if not np.isnan(dist):
                    distances.append(dist)
        return {
            "mean_distance": np.mean(distances) if distances else 0,
            "std_distance": np.std(distances) if distances else 0,
            "min_distance": np.min(distances) if distances else 0,
            "max_distance": np.max(distances) if distances else 0,
        }

    # Surface diversity helpers delegate to the module-level implementations.
    @staticmethod
    def compute_self_bleu(texts: List[str], n_gram: int = 4) -> float:
        return compute_self_bleu(texts, n_gram=n_gram)

    @staticmethod
    def compute_distinct_n(texts: List[str], n: int = 2) -> float:
        return compute_distinct_n(texts, n=n)
