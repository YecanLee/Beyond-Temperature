"""
MAUVE corpora generation and scoring (Section 6, Tables 6-7).

Merges the two previous standalone scripts:
- generic cross-domain scoring of pre-generated ``mauve_samples`` corpora, and
- the AG News end-to-end pipeline (concatenated-chunk references + scoring).

CLI:
    # Score pre-generated corpora across domains
    python -m beyond_temperature.mauve_utils score-domains --results_root ./results

    # AG News end-to-end (build refs, generate, score)
    python -m beyond_temperature.mauve_utils agnews \
        --original_model meta-llama/Llama-3.2-3B \
        --hyperfitted_model ./checkpoints/llama3.2_3b_agnews/final \
        --output_dir ./results/llama3.2_3b_agnews
"""

import argparse
import json
import logging
import os

import torch
from datasets import load_dataset
from tqdm import tqdm

from .modeling import load_models

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared IO
# ---------------------------------------------------------------------------
def load_texts(path: str, key: str = "continuation"):
    texts = []
    with open(path) as f:
        for line in f:
            texts.append(json.loads(line)[key])
    return texts


# ---------------------------------------------------------------------------
# Cross-domain scoring of pre-generated corpora (Table 6/7)
# ---------------------------------------------------------------------------
def compute_for_domain(sample_dir: str, domain_label: str) -> dict:
    """Score every ``mauve_*.jsonl`` corpus in ``sample_dir`` against its reference."""
    import mauve as mauve_lib

    ref_path = os.path.join(sample_dir, "mauve_reference.jsonl")
    if not os.path.exists(ref_path):
        logger.warning(f"[SKIP] No reference file in {sample_dir}")
        return {}

    ref_texts = load_texts(ref_path)
    logger.info(f"Domain: {domain_label} | reference samples: {len(ref_texts)}")

    results = {}
    files = sorted(f for f in os.listdir(sample_dir)
                   if f.startswith("mauve_") and f != "mauve_reference.jsonl")
    for fname in files:
        cond_name = fname.replace("mauve_", "").replace(".jsonl", "")
        gen_texts = load_texts(os.path.join(sample_dir, fname))
        out = mauve_lib.compute_mauve(
            p_text=ref_texts, q_text=gen_texts,
            device_id=0, max_text_length=512, verbose=False, batch_size=8,
        )
        results[cond_name] = out.mauve
        logger.info(f"  {cond_name}: MAUVE = {out.mauve:.4f}")
    return results


def score_domains(results_root: str, domains) -> dict:
    """Score multiple domains and write a combined ``mauve_scores.json``."""
    all_results = {}
    for dirname, label in domains:
        sample_dir = os.path.join(results_root, dirname, "mauve_samples")
        if os.path.isdir(sample_dir):
            all_results[dirname] = compute_for_domain(sample_dir, label)

    out_path = os.path.join(results_root, "mauve_scores.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Saved combined MAUVE scores to {out_path}")
    return all_results


# ---------------------------------------------------------------------------
# AG News references (concatenate + chunk, matching training)
# ---------------------------------------------------------------------------
def build_agnews_references(tokenizer, num_samples=500, sequence_length=256,
                            context_length=32, seed=42, split="test"):
    """Build MAUVE references from AG News the same way training data is built."""
    logger.info(f"Loading AG News split='{split}' ...")
    ds = load_dataset("fancyzhx/ag_news", split=split).shuffle(seed=seed)
    full_text = "\n\n".join(item["text"] for item in ds)
    full_tokens = tokenizer.encode(full_text, add_special_tokens=False)
    logger.info(f"Total tokens in AG News {split}: {len(full_tokens):,}")

    chunks = []
    for i in range(0, len(full_tokens) - sequence_length, sequence_length):
        chunk = full_tokens[i:i + sequence_length]
        if len(chunk) == sequence_length:
            chunks.append(chunk)
        if len(chunks) >= num_samples:
            break
    logger.info(f"Built {len(chunks)} reference chunks of {sequence_length} tokens")

    eval_texts = [tokenizer.decode(c, skip_special_tokens=True) for c in chunks]
    prompts = [tokenizer.decode(c[:context_length], skip_special_tokens=True) for c in chunks]
    continuations = [tokenizer.decode(c[context_length:], skip_special_tokens=True) for c in chunks]
    return eval_texts, prompts, continuations


# ---------------------------------------------------------------------------
# Batched generation for MAUVE corpora
# ---------------------------------------------------------------------------
def generate_batch(model, tokenizer, prompts_batch, max_new_tokens=224, device="cuda",
                   **gen_kwargs):
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts_batch, return_tensors="pt", padding=True, add_special_tokens=True)
    tokenizer.padding_side = orig_side

    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    model.eval()
    with torch.no_grad():
        outs = model.generate(input_ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                              pad_token_id=tokenizer.eos_token_id, **gen_kwargs)
    return [tokenizer.decode(outs[i][input_ids.shape[1]:], skip_special_tokens=True)
            for i in range(len(prompts_batch))]


def generate_all(model, tokenizer, prompts, max_new_tokens=224, device="cuda",
                 batch_size=16, desc="generating", **gen_kwargs):
    all_texts = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=desc, leave=False):
        all_texts.extend(generate_batch(model, tokenizer, prompts[i:i + batch_size],
                                        max_new_tokens, device, **gen_kwargs))
    return all_texts


def generate_mauve_corpus(original_model, hyperfitted_model, tokenizer, prompts, continuations,
                          output_dir, decoding_methods=None, max_new_tokens=224, device="cuda",
                          batch_size=16):
    """Generate MAUVE corpora for original/hyperfitted models and save the reference."""
    decoding_methods = decoding_methods or {"greedy": dict(do_sample=False)}
    mauve_dir = os.path.join(output_dir, "mauve_samples")
    os.makedirs(mauve_dir, exist_ok=True)

    ref_path = os.path.join(mauve_dir, "mauve_reference.jsonl")
    if not os.path.exists(ref_path):
        with open(ref_path, "w") as f:
            for prompt, cont in zip(prompts, continuations):
                f.write(json.dumps({"prompt": prompt, "text": prompt + cont,
                                    "continuation": cont}, ensure_ascii=False) + "\n")
        logger.info(f"Saved {len(prompts)} references to {ref_path}")
    else:
        logger.info(f"[skip] {ref_path} already exists")

    models = {"orig": original_model, "hyper": hyperfitted_model}
    for model_tag in ("orig", "hyper"):
        for method_name, gen_kwargs in decoding_methods.items():
            key = f"{model_tag}_{method_name}"
            out_path = os.path.join(mauve_dir, f"mauve_{key}.jsonl")
            if os.path.exists(out_path):
                logger.info(f"[skip] {out_path} already exists")
                continue
            logger.info(f"Generating {len(prompts)} MAUVE samples: {key}")
            gen = generate_all(models[model_tag], tokenizer, prompts, max_new_tokens, device,
                               batch_size=batch_size, desc=f"MAUVE {key}", **gen_kwargs)
            with open(out_path, "w") as f:
                for prompt, cont in zip(prompts, gen):
                    f.write(json.dumps({"prompt": prompt, "text": prompt + cont,
                                        "continuation": cont}, ensure_ascii=False) + "\n")
            logger.info(f"Saved {len(prompts)} samples to {out_path}")


def compute_mauve_scores(output_dir: str) -> dict:
    """Compute MAUVE for every generated corpus in ``output_dir/mauve_samples``."""
    import mauve as mauve_lib

    mauve_dir = os.path.join(output_dir, "mauve_samples")
    ref_texts = load_texts(os.path.join(mauve_dir, "mauve_reference.jsonl"))
    logger.info(f"Reference texts: {len(ref_texts)}")

    results = {}
    files = sorted(f for f in os.listdir(mauve_dir)
                   if f.startswith("mauve_") and f != "mauve_reference.jsonl")
    for fname in files:
        cond = fname.replace("mauve_", "").replace(".jsonl", "")
        gen_texts = load_texts(os.path.join(mauve_dir, fname))
        out = mauve_lib.compute_mauve(p_text=ref_texts, q_text=gen_texts, device_id=0,
                                     max_text_length=512, verbose=False, batch_size=8)
        results[cond] = out.mauve
        logger.info(f"  {cond}: MAUVE = {out.mauve:.4f}")

    scores_path = os.path.join(output_dir, "mauve_scores_agnews.json")
    with open(scores_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved scores to {scores_path}")
    return results


def run_agnews_mauve(original_model_name, hyperfitted_model_path, output_dir,
                     torch_dtype="bfloat16", num_samples=500, max_new_tokens=224,
                     batch_size=16, context_length=32, sequence_length=256, seed=42,
                     skip_generation=False):
    """
    End-to-end AG News MAUVE: build references, generate corpora, score.

    Args:
        original_model_name: the name of the original model.
        hyperfitted_model_path: the path to the hyperfitted model.
        output_dir: the directory to save the results.
        torch_dtype: the data type to use.
        num_samples: the number of samples to generate.
        max_new_tokens: the maximum new tokens to generate.
        batch_size: the batch size to use.
        context_length: the context length to use.
        sequence_length: the sequence length to use.
        seed: the seed to use.
        skip_generation: whether to skip generation.
    """

    os.makedirs(output_dir, exist_ok=True)
    if not skip_generation:
        original_model, hyperfitted_model, tokenizer = load_models(
            original_model_name, hyperfitted_model_path, torch_dtype=torch_dtype)
        _, prompts, continuations = build_agnews_references(
            tokenizer, num_samples=num_samples, sequence_length=sequence_length,
            context_length=context_length, seed=seed, split="test")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generate_mauve_corpus(original_model, hyperfitted_model, tokenizer, prompts,
                              continuations, output_dir, max_new_tokens=max_new_tokens,
                              device=device, batch_size=batch_size)
        del original_model, hyperfitted_model
        torch.cuda.empty_cache()
    return compute_mauve_scores(output_dir)


def main():
    parser = argparse.ArgumentParser(description="MAUVE corpora generation and scoring")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dom = sub.add_parser("score-domains", help="Score pre-generated corpora across domains")
    p_dom.add_argument("--results_root", default="./results")
    p_dom.add_argument("--domains", nargs="*", default=None,
                       help="Pairs of dir:label; defaults to FS and WP for the Qwen runs")

    p_ag = sub.add_parser("agnews", help="AG News end-to-end MAUVE pipeline")
    p_ag.add_argument("--original_model", required=True)
    p_ag.add_argument("--hyperfitted_model", required=True)
    p_ag.add_argument("--output_dir", required=True)
    p_ag.add_argument("--torch_dtype", default="bfloat16")
    p_ag.add_argument("--num_samples", type=int, default=500)
    p_ag.add_argument("--max_new_tokens", type=int, default=224)
    p_ag.add_argument("--batch_size", type=int, default=16)
    p_ag.add_argument("--context_length", type=int, default=32)
    p_ag.add_argument("--sequence_length", type=int, default=256)
    p_ag.add_argument("--seed", type=int, default=42)
    p_ag.add_argument("--skip_generation", action="store_true")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if args.command == "score-domains":
        if args.domains:
            domains = [tuple(d.split(":", 1)) for d in args.domains]
        else:
            domains = [("qwen2.5_1.5b", "Fiction-Stories (FS)"),
                       ("qwen2.5_1.5b_writingprompts", "WritingPrompts (WP)")]
        score_domains(args.results_root, domains)
    elif args.command == "agnews":
        run_agnews_mauve(
            args.original_model, args.hyperfitted_model, args.output_dir,
            torch_dtype=args.torch_dtype, num_samples=args.num_samples,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
            context_length=args.context_length, sequence_length=args.sequence_length,
            seed=args.seed, skip_generation=args.skip_generation,
        )


if __name__ == "__main__":
    main()
