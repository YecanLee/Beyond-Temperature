"""
Cross-domain generation for Section 6 (Tables 6-7).

Generates side-by-side readable samples and MAUVE-ready corpora for the original
vs. hyperfitted models across multiple decoding methods and domains (Fiction-
Stories, WritingPrompts). Score the resulting corpora with
``beyond_temperature.mauve_utils``.
"""

import argparse
import json
import logging
import os

import torch

from ..data import load_eval_data
from ..mauve_utils import generate_all
from ..modeling import load_models

logger = logging.getLogger(__name__)


ALL_METHODS = {
    "greedy": dict(do_sample=False),
    "nucleus_p0.95": dict(do_sample=True, top_p=0.95, temperature=1.0),
    "typical_p0.95": dict(do_sample=True, typical_p=0.95, temperature=1.0),
    "contrastive_k4_a0.6": dict(do_sample=False, top_k=4, penalty_alpha=0.6),
    "rep_penalty_1.2": dict(do_sample=False, repetition_penalty=1.2),
    "nucleus_p0.9": dict(do_sample=True, top_p=0.9, temperature=1.0),
    "nucleus_p0.95_T0.8": dict(do_sample=True, top_p=0.95, temperature=0.8),
    "rep_penalty_1.5": dict(do_sample=False, repetition_penalty=1.5),
    "contrastive_k6_a0.6": dict(do_sample=False, top_k=6, penalty_alpha=0.6),
}

DECODING_LABELS = {
    "greedy": "greedy", "nucleus_p0.95": "nucleus p=0.95", "typical_p0.95": "typical p=0.95",
    "contrastive_k4_a0.6": "contrastive k=4 a=0.6", "rep_penalty_1.2": "rep penalty 1.2",
    "nucleus_p0.9": "nucleus p=0.9", "nucleus_p0.95_T0.8": "nucleus p=0.95 T=0.8",
    "rep_penalty_1.5": "rep penalty 1.5", "contrastive_k6_a0.6": "contrastive k=6 a=0.6",
}

# Primary methods: generated for both models (5 x 2 design).
PRIMARY_METHODS = ["greedy", "nucleus_p0.95", "typical_p0.95", "contrastive_k4_a0.6", "rep_penalty_1.2"]

# Supplementary: specific (model, method) pairs only.
SUPPLEMENTARY_CONDITIONS = [
    ("orig", "nucleus_p0.9"), ("orig", "nucleus_p0.95_T0.8"), ("orig", "rep_penalty_1.5"),
    ("orig", "contrastive_k6_a0.6"), ("hyper", "nucleus_p0.9"),
]


def all_mauve_conditions():
    conditions = []
    for method in PRIMARY_METHODS:
        conditions.append(("orig", method))
        conditions.append(("hyper", method))
    conditions.extend(SUPPLEMENTARY_CONDITIONS)
    return conditions


def generate_readable_samples(original_model, hyperfitted_model, tokenizer, prompts,
                              reference_texts, output_dir, num_samples=50, max_new_tokens=224,
                              device="cuda", batch_size=16):
    """
    Write side-by-side readable text files for the primary decoding methods.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        prompts: the prompts to evaluate.
        reference_texts: the reference texts.
    """
    num_samples = min(num_samples, len(prompts))
    sample_prompts = prompts[:num_samples]
    samples_dir = os.path.join(output_dir, "readable_samples")
    os.makedirs(samples_dir, exist_ok=True)

    side_by_side_path = os.path.join(samples_dir, "side_by_side.txt")
    if os.path.exists(side_by_side_path):
        logger.info(f"[skip] Readable samples already exist at {samples_dir}/")
        return {}

    models = {"orig": original_model, "hyper": hyperfitted_model}
    all_generations = {}
    for method_name in PRIMARY_METHODS:
        gen_kwargs = ALL_METHODS[method_name]
        for model_tag in ("orig", "hyper"):
            key = f"{model_tag}_{method_name}"
            logger.info(f"Generating {num_samples} readable samples: {key}")
            all_generations[key] = generate_all(models[model_tag], tokenizer, sample_prompts,
                                                max_new_tokens, device, batch_size=batch_size,
                                                desc=key, **gen_kwargs)

    with open(side_by_side_path, "w") as f:
        for i in range(num_samples):
            f.write("=" * 90 + f"\nSAMPLE {i + 1}/{num_samples}\n" + "=" * 90 + "\n\n")
            f.write(f"PROMPT:\n{sample_prompts[i]}\n\n")
            if i < len(reference_texts):
                f.write(f"--- REFERENCE (ground truth) ---\n"
                        f"{reference_texts[i][len(sample_prompts[i]):]}\n\n")
            for method_name in PRIMARY_METHODS:
                label = DECODING_LABELS[method_name]
                f.write(f"--- ORIGINAL ({label}) ---\n{all_generations[f'orig_{method_name}'][i]}\n\n")
                f.write(f"--- HYPERFITTED ({label}) ---\n{all_generations[f'hyper_{method_name}'][i]}\n\n")
            f.write("\n")

    for method_name in PRIMARY_METHODS:
        safe_name = method_name.replace(".", "")
        for model_tag in ("orig", "hyper"):
            key = f"{model_tag}_{method_name}"
            with open(os.path.join(samples_dir, f"{model_tag}_{safe_name}.txt"), "w") as f:
                for i in range(num_samples):
                    f.write(f"[{i + 1}] PROMPT: {sample_prompts[i]}\n    OUTPUT: {all_generations[key][i]}\n\n")

    logger.info(f"Readable samples saved to {samples_dir}/")
    return all_generations


def generate_mauve_corpus(original_model, hyperfitted_model, tokenizer, prompts, reference_texts,
                          output_dir, num_samples=500, max_new_tokens=224, device="cuda",
                          batch_size=16):
    """
    Generate MAUVE corpora (primary 5x2 + supplementary) and the reference file.

    Args:
        original_model: the original model.
        hyperfitted_model: the hyperfitted model.
        tokenizer: the tokenizer.
        prompts: the prompts to evaluate.
        reference_texts: the reference texts.
        output_dir: the directory to save the results.
        num_samples: the number of samples to generate.
        max_new_tokens: the maximum new tokens to generate.
        device: the device to use.
        batch_size: the batch size to use.
    """
    num_samples = min(num_samples, len(prompts))
    sample_prompts = prompts[:num_samples]
    sample_refs = reference_texts[:num_samples]

    mauve_dir = os.path.join(output_dir, "mauve_samples")
    os.makedirs(mauve_dir, exist_ok=True)
    ref_path = os.path.join(mauve_dir, "mauve_reference.jsonl")
    if not os.path.exists(ref_path):
        with open(ref_path, "w") as f:
            for i in range(num_samples):
                continuation = sample_refs[i][len(sample_prompts[i]):]
                f.write(json.dumps({"prompt": sample_prompts[i], "text": sample_refs[i],
                                    "continuation": continuation}, ensure_ascii=False) + "\n")
        logger.info(f"Saved {num_samples} reference texts to {ref_path}")
    else:
        logger.info(f"[skip] {ref_path} already exists")

    models = {"orig": original_model, "hyper": hyperfitted_model}
    for model_tag, method_name in all_mauve_conditions():
        key = f"{model_tag}_{method_name}"
        out_path = os.path.join(mauve_dir, f"mauve_{key}.jsonl")
        if os.path.exists(out_path):
            logger.info(f"[skip] {out_path} already exists")
            continue
        logger.info(f"Generating {num_samples} MAUVE samples: {key}")
        continuations = generate_all(models[model_tag], tokenizer, sample_prompts, max_new_tokens,
                                     device, batch_size=batch_size, desc=f"MAUVE {key}",
                                     **ALL_METHODS[method_name])
        with open(out_path, "w") as f:
            for prompt, continuation in zip(sample_prompts, continuations):
                f.write(json.dumps({"prompt": prompt, "text": prompt + continuation,
                                    "continuation": continuation}, ensure_ascii=False) + "\n")
        logger.info(f"Saved {num_samples} samples to {out_path}")
    logger.info(f"MAUVE corpus ready at {mauve_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Generate readable samples and MAUVE corpora")
    parser.add_argument("--original_model", required=True)
    parser.add_argument("--hyperfitted_model", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--dataset_names", default=None)
    parser.add_argument("--num_readable", type=int, default=50)
    parser.add_argument("--num_mauve", type=int, default=500)
    parser.add_argument("--max_new_tokens", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--skip_readable", action="store_true")
    parser.add_argument("--skip_mauve", action="store_true")
    parser.add_argument("--skip_n", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    os.makedirs(args.output_dir, exist_ok=True)
    original_model, hyperfitted_model, tokenizer = load_models(
        args.original_model, args.hyperfitted_model, args.torch_dtype)

    total_needed = max(0 if args.skip_readable else args.num_readable,
                       0 if args.skip_mauve else args.num_mauve)
    ds_names = args.dataset_names.split(",") if args.dataset_names else None
    eval_texts, prompts = load_eval_data(tokenizer, num_samples=max(total_needed + 50, 600),
                                         sequence_length=256, context_length=32,
                                         dataset_names=ds_names, skip_n=args.skip_n)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.skip_readable:
        generate_readable_samples(original_model, hyperfitted_model, tokenizer, prompts, eval_texts,
                                  args.output_dir, num_samples=args.num_readable,
                                  max_new_tokens=args.max_new_tokens, device=device,
                                  batch_size=args.batch_size)
    if not args.skip_mauve:
        generate_mauve_corpus(original_model, hyperfitted_model, tokenizer, prompts, eval_texts,
                              args.output_dir, num_samples=args.num_mauve,
                              max_new_tokens=args.max_new_tokens, device=device,
                              batch_size=args.batch_size)
    logger.info("All generation tasks complete.")


if __name__ == "__main__":
    main()
