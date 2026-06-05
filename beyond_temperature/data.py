"""
Datasets and evaluation-data loading for the Beyond-Temperature experiments.

Centralizes the dataset registry and every dataset/loader that was previously
re-declared across the training and experiment scripts.

Original paper:
- Training: Fiction-Stories (Forsythe, 2024), "filter" mode (keep exact-length seqs)
- Evaluation: Wikipedia (wikitext-103), Fiction-Stories, BBC News
- Cross-domain (Section 6): WritingPrompts, AG News
"""

import logging
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)


DATASET_CONFIGS = {
    "fiction-stories": {
        "path": "alasdairforsythe/text-english-code-fiction-nonfiction",
        "config": None,
        "split": "train",
        "text_field": "text",
    },
    "wikitext": {
        "path": "wikitext",
        "config": "wikitext-103-raw-v1",
        "split": "train",
        "text_field": "text",
    },
    "bbc-news": {
        "path": "SetFit/bbc-news",
        "config": None,
        "split": "train",
        "text_field": "text",
    },
    "writingprompts": {
        "path": "euclaise/writingprompts",
        "config": None,
        "split": "train",
        "text_field": "story",
    },
}


# ---------------------------------------------------------------------------
# Training datasets
# ---------------------------------------------------------------------------
class HyperfittingDataset(Dataset):
    """Builds the small hyperfitting training set from a registered dataset.

    Two processing modes:
    - ``filter`` (paper default): tokenize each text individually and keep only
      sequences that are exactly ``sequence_length`` tokens long.
    - ``concatenate``: concatenate all tokens then chunk into fixed-length spans.
    """

    def __init__(self, tokenizer, num_samples: int = 2000, sequence_length: int = 256,
                 seed: int = 42, shuffle: bool = True, dataset_name: str = "fiction-stories",
                 mode: str = "filter"):
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.mode = mode

        logger.info(f"Loading dataset with mode='{mode}'")
        np.random.seed(seed)

        config = DATASET_CONFIGS[dataset_name]
        ds_path, ds_config = config["path"], config["config"]
        ds_split, text_field = config["split"], config["text_field"]
        logger.info(f"Running on dataset: {ds_path} (config={ds_config})")

        try:
            if ds_config:
                ds = load_dataset(ds_path, ds_config, split=ds_split)
            else:
                ds = load_dataset(ds_path, split=ds_split)
        except Exception as e:
            logger.error(f"Failed to load dataset {ds_path}: {e}")
            raise

        if seed is not None and shuffle:
            try:
                ds = ds.shuffle(seed=seed)
                logger.info(f"Shuffled dataset with seed={seed}")
            except Exception as e:
                logger.warning(f"Failed to shuffle dataset (seed={seed}): {e}")
        elif seed is not None and not shuffle:
            logger.info("Dataset shuffling disabled; using original order")

        if mode == "filter":
            self.samples = self._process_filter_mode(ds, text_field, num_samples)
        elif mode == "concatenate":
            self.samples = self._process_concatenate_mode(ds, text_field, num_samples)
        else:
            raise ValueError(f"Unknown dataset mode: {mode}")

        logger.info(f"Created {len(self.samples)} samples of length {sequence_length}")

    def _process_filter_mode(self, ds, text_field: str, num_samples: int) -> list:
        logger.info("Processing with FILTER mode")
        samples = []
        for item in tqdm(ds, desc="Tokenizing and filtering sequences shorter than seq_len"):
            text = item[text_field]
            if not text or len(text.strip()) == 0:
                continue
            tokens = self.tokenizer(
                text, truncation=True, max_length=self.sequence_length,
                padding=False, add_special_tokens=True,
            )["input_ids"]
            if len(tokens) == self.sequence_length:
                samples.append(tokens)
                if len(samples) >= num_samples:
                    break
        if len(samples) < num_samples:
            logger.warning(f"Only got {len(samples)} samples after filtering.")
        return samples

    def _process_concatenate_mode(self, ds, text_field: str, num_samples: int) -> list:
        logger.info("Processing with CONCATENATE mode")
        all_tokens = []
        for item in tqdm(ds, desc="Tokenizing and concatenating"):
            text = item[text_field]
            if not text or len(text.strip()) == 0:
                continue
            all_tokens.extend(self.tokenizer.encode(text, add_special_tokens=False))
            if len(all_tokens) >= num_samples * self.sequence_length * 1.1:
                break
        logger.info(f"Total tokens collected: {len(all_tokens)}")
        if len(all_tokens) < num_samples * self.sequence_length:
            logger.warning(f"Only got {len(all_tokens)} tokens, may not create enough samples")

        samples = []
        for i in range(0, len(all_tokens) - self.sequence_length + 1, self.sequence_length):
            chunk = all_tokens[i:i + self.sequence_length]
            if len(chunk) == self.sequence_length:
                samples.append(chunk)
                if len(samples) >= num_samples:
                    break
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens = self.samples[idx]
        return {
            "input_ids": torch.tensor(tokens[:-1], dtype=torch.long),
            "labels": torch.tensor(tokens[1:], dtype=torch.long),
        }


class AGNewsHyperfittingDataset(Dataset):
    """AG News prepared for hyperfitting (Section 6, low-entropy / formulaic data).

    Concatenates news articles and chunks them into fixed-length sequences, the
    same way Fiction-Stories is processed, but with low-entropy text.
    """

    def __init__(self, tokenizer, num_samples: int = 2000, sequence_length: int = 256,
                 seed: int = 42):
        super().__init__()
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.sequence_length = sequence_length

        logger.info("Loading AG News dataset...")
        dataset = load_dataset("fancyzhx/ag_news", split="train")
        logger.info(f"AG News loaded: {len(dataset)} articles")
        dataset = dataset.shuffle(seed=seed)

        logger.info("Tokenizing and chunking AG News articles...")
        full_text = "\n\n".join(item["text"] for item in dataset)
        full_tokens = tokenizer.encode(full_text, add_special_tokens=False)
        logger.info(f"Total tokens in AG News: {len(full_tokens):,}")

        self._compute_entropy(full_tokens)

        self.samples = []
        for i in range(0, len(full_tokens) - sequence_length, sequence_length):
            chunk = full_tokens[i:i + sequence_length]
            if len(chunk) == sequence_length:
                self.samples.append(chunk)
            if len(self.samples) >= num_samples:
                break

        if len(self.samples) < num_samples:
            logger.warning(
                f"Only got {len(self.samples)} samples from AG News (requested {num_samples})."
            )
        logger.info(f"Created {len(self.samples)} training samples of length {sequence_length}")

    def _compute_entropy(self, tokens: list):
        token_counts = {}
        for t in tokens:
            token_counts[t] = token_counts.get(t, 0) + 1
        total = len(tokens)
        probs = np.array([c / total for c in token_counts.values()])
        self.entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
        self.vocab_used = len(token_counts)
        logger.info(f"AG News token-level entropy: {self.entropy:.2f} bits")
        logger.info(f"AG News unique tokens used: {self.vocab_used:,}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens = self.samples[idx]
        return {
            "input_ids": torch.tensor(tokens[:-1], dtype=torch.long),
            "labels": torch.tensor(tokens[1:], dtype=torch.long),
        }


class FixedSamplesDataset(Dataset):
    """Wrap a fixed list of tokenized sequences for teacher-forced training."""

    def __init__(self, samples: List[List[int]]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens = self.samples[idx]
        return {
            "input_ids": torch.tensor(tokens[:-1], dtype=torch.long),
            "labels": torch.tensor(tokens[1:], dtype=torch.long),
        }


class RawTokenDataset(Dataset):
    """Wrap a fixed list of tokenized sequences for generation validation (no labels)."""

    def __init__(self, samples: List[List[int]]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return torch.tensor(self.samples[idx], dtype=torch.long)


def collate_fn(batch):
    input_ids = torch.stack([item["input_ids"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    return {"input_ids": input_ids, "labels": labels}


def raw_collate_fn(batch):
    return torch.stack(batch)


# ---------------------------------------------------------------------------
# Evaluation data
# ---------------------------------------------------------------------------
def load_eval_data(tokenizer, num_samples: int = 300, context_length: int = 32,
                   sequence_length: int = 256, seed: int = 42, dataset_names=None,
                   skip_n: int = 0):
    """Load paper-matched evaluation data.

    Returns ``(eval_texts, prompts)`` where each eval text is exactly
    ``sequence_length`` tokens and each prompt is its first ``context_length``
    tokens. Set ``skip_n`` to skip the first N qualifying sequences per dataset
    (used to avoid train/eval overlap).
    """
    if tokenizer is None:
        raise ValueError("tokenizer is required for evaluation data construction")
    if context_length >= sequence_length:
        raise ValueError("context_length must be smaller than sequence_length")

    np.random.seed(seed)
    if dataset_names is None:
        dataset_names = ["wikitext", "fiction-stories", "bbc-news"]

    per_dataset = num_samples // len(dataset_names)
    total_target = per_dataset * len(dataset_names)
    if total_target != num_samples:
        logger.warning(
            f"num_samples not divisible by number of datasets; using {total_target} total "
            f"samples ({per_dataset} each)."
        )

    eval_sequences = []
    for dataset_name in dataset_names:
        if dataset_name not in DATASET_CONFIGS:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. Available: {list(DATASET_CONFIGS.keys())}"
            )
        config = DATASET_CONFIGS[dataset_name]
        logger.info(f"Loading dataset for evaluation: {config['path']} (config={config['config']})")
        if config["config"]:
            ds = load_dataset(config["path"], config["config"], split=config["split"],
                              trust_remote_code=True)
        else:
            ds = load_dataset(config["path"], split=config["split"], trust_remote_code=True)
        ds = ds.shuffle(seed=seed)

        skipped = 0
        collected = 0
        for item in tqdm(ds, desc=f"Collecting eval samples from {dataset_name}"):
            text = item.get(config["text_field"], None)
            if text is None or len(text.strip()) == 0:
                continue
            tokens = tokenizer(text, truncation=True, max_length=sequence_length,
                               padding=False, add_special_tokens=True)["input_ids"]
            if len(tokens) == sequence_length:
                if skipped < skip_n:
                    skipped += 1
                    continue
                eval_sequences.append(tokens)
                collected += 1
                if collected >= per_dataset:
                    break
        if collected < per_dataset:
            logger.warning(f"Only collected {collected}/{per_dataset} samples for {dataset_name}.")

    eval_texts = [tokenizer.decode(t, skip_special_tokens=True) for t in eval_sequences]
    prompts = [tokenizer.decode(t[:context_length], skip_special_tokens=True) for t in eval_sequences]
    logger.info(f"Loaded {len(eval_texts)} evaluation texts and {len(prompts)} prompts "
                f"(skipped first {skip_n} per dataset)")
    return eval_texts, prompts
