"""
Unified command-line entrypoint for Beyond-Temperature.

Subcommands:
    train       Hyperfit a model (full SFT / LoRA / Late-Stage LoRA).
    mechanism   Run the Section 3-4 mechanism experiments (Exp 1-4).
    section6    Run Section 6 validation (decoding baselines, sweeps, complementarity, ...).
    viz         Render figures from saved result JSONs.

Heavier, self-contained pipelines have their own module CLIs:
    python -m beyond_temperature.experiments.cross_domain      (MAUVE corpora)
    python -m beyond_temperature.experiments.agnews_low_entropy
    python -m beyond_temperature.experiments.checkpoint_sweep
    python -m beyond_temperature.mauve_utils
"""

import argparse
import json
import logging
import os

logger = logging.getLogger(__name__)


def _save_json(data, path):
    def convert(obj):
        import numpy as np
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(convert(data), f, indent=2)
    logger.info(f"Saved: {path}")


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
def cmd_train(args):
    from .training import hyperfit_model
    hyperfit_model(
        model_name=args.model, num_samples=args.num_samples, sequence_length=args.sequence_length,
        num_epochs=args.num_epochs, learning_rate=args.learning_rate, batch_size=args.batch_size,
        save_dir=args.save_dir, torch_dtype=args.torch_dtype, dataset_name=args.dataset_name,
        dataset_mode=args.dataset_mode, use_lora=args.use_lora, lora_target_layers=args.lora_target_layers,
        use_adam_8bit=args.use_adam_8bit,
    )


# ---------------------------------------------------------------------------
# mechanism (Sections 3-4)
# ---------------------------------------------------------------------------
def cmd_mechanism(args):
    from .data import load_eval_data
    from .modeling import load_models
    from .experiments import save_results
    from .experiments.temperature_matching import Experiment1_TemperatureMatching
    from .experiments.rank_analysis import Experiment2_RankAnalysis
    from .experiments.static_injection import Experiment3_StaticInjection
    from .experiments.representation import Experiment4_RepresentationAnalysis

    original_model, hyperfitted_model, tokenizer = load_models(
        args.original_model, args.hyperfitted_model, args.torch_dtype)
    eval_texts, prompts = load_eval_data(tokenizer, num_samples=args.num_eval_samples,
                                         context_length=32, sequence_length=args.sequence_length)
    which = args.experiments
    run_all = "all" in which

    if run_all or "temperature_matching" in which:
        exp = Experiment1_TemperatureMatching(original_model, hyperfitted_model, tokenizer)
        save_results(exp.run(eval_texts[:50], prompts[:30], args.max_new_tokens), args.output_dir)
    if run_all or "rank_analysis" in which:
        exp = Experiment2_RankAnalysis(original_model, hyperfitted_model, tokenizer)
        save_results(exp.run(eval_texts[:30], max_seq_length=args.sequence_length), args.output_dir)
    if run_all or "static_injection" in which:
        exp = Experiment3_StaticInjection(original_model, hyperfitted_model, tokenizer)
        save_results(exp.run(eval_texts[:30], prompts[:20], args.max_new_tokens), args.output_dir)
    if run_all or "representation" in which:
        exp = Experiment4_RepresentationAnalysis(original_model, hyperfitted_model, tokenizer)
        save_results(exp.run(eval_texts[:20], max_seq_length=args.sequence_length), args.output_dir)


# ---------------------------------------------------------------------------
# section6
# ---------------------------------------------------------------------------
def cmd_section6(args):
    from .data import load_eval_data
    from .modeling import load_models
    from .experiments import decoding_baselines as db
    from .experiments.rank_analysis import teacher_forcing_rank_shift
    from .experiments.qualitative import qualitative_examples
    from .experiments.representation import layer_replacement

    original_model, hyperfitted_model, tokenizer = load_models(
        args.original_model, args.hyperfitted_model, args.torch_dtype)
    eval_texts, prompts = load_eval_data(tokenizer, num_samples=args.num_prompts * 3,
                                         context_length=32, sequence_length=256)
    prompts = prompts[:args.num_prompts]
    device = "cuda"
    os.makedirs(args.output_dir, exist_ok=True)

    which = args.experiments
    run_all = "all" in which
    dispatch = {
        "temperature_sweep": lambda: db.temperature_sweep(original_model, hyperfitted_model, tokenizer, prompts, args.max_new_tokens, device),
        "decoding_baselines": lambda: db.decoding_baselines(original_model, hyperfitted_model, tokenizer, prompts, args.max_new_tokens, device),
        "extended_metrics": lambda: db.extended_metrics(original_model, hyperfitted_model, tokenizer, prompts, args.max_new_tokens, device),
        "complementarity": lambda: db.complementarity(original_model, hyperfitted_model, tokenizer, prompts, args.max_new_tokens, device),
        "teacher_forcing": lambda: teacher_forcing_rank_shift(original_model, hyperfitted_model, tokenizer, eval_texts[:30], device=device),
        "qualitative_examples": lambda: qualitative_examples(original_model, hyperfitted_model, tokenizer, eval_texts, device=device),
        "layer_replacement": lambda: layer_replacement(original_model, hyperfitted_model, tokenizer, prompts[:20], args.max_new_tokens, device),
    }
    for name, fn in dispatch.items():
        if run_all or name in which:
            _save_json(fn(), os.path.join(args.output_dir, f"{name}.json"))


# ---------------------------------------------------------------------------
# viz
# ---------------------------------------------------------------------------
def cmd_viz(args):
    from .viz.visualize import (load_results, plot_temperature_matching, plot_rank_analysis,
                                plot_static_injection, plot_representation)
    output_dir = args.output_dir or os.path.join(args.results_dir, "figures")
    os.makedirs(output_dir, exist_ok=True)
    results = load_results(args.results_dir)
    plot_temperature_matching(results, output_dir)
    plot_rank_analysis(results, output_dir)
    plot_static_injection(results, output_dir)
    plot_representation(results, output_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="beyond_temperature",
                                     description="Beyond Temperature: hyperfitting experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Hyperfit a model (full SFT / LoRA / Late-Stage LoRA)")
    p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T")
    p.add_argument("--save_dir", default="./checkpoints/hyperfitted")
    p.add_argument("--num_samples", type=int, default=2000)
    p.add_argument("--sequence_length", type=int, default=256)
    p.add_argument("--num_epochs", type=int, default=260)
    p.add_argument("--learning_rate", type=float, default=1e-6)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--torch_dtype", default="bfloat16")
    p.add_argument("--dataset_name", default="fiction-stories")
    p.add_argument("--dataset_mode", default="filter", choices=["filter", "concatenate"])
    p.add_argument("--use_lora", action="store_true", default=False)
    p.add_argument("--lora_target_layers", default=None, help="e.g. 'last5' for Late-Stage LoRA")
    p.add_argument("--use_adam_8bit", action="store_true", default=False)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("mechanism", help="Run Section 3-4 mechanism experiments")
    p.add_argument("--original_model", required=True)
    p.add_argument("--hyperfitted_model", required=True)
    p.add_argument("--output_dir", default="./results")
    p.add_argument("--torch_dtype", default="bfloat16")
    p.add_argument("--num_eval_samples", type=int, default=300)
    p.add_argument("--sequence_length", type=int, default=256)
    p.add_argument("--max_new_tokens", type=int, default=224)
    p.add_argument("--experiments", nargs="*",
                   default=["all"],
                   choices=["all", "temperature_matching", "rank_analysis", "static_injection", "representation"])
    p.set_defaults(func=cmd_mechanism)

    p = sub.add_parser("section6", help="Run Section 6 validation experiments")
    p.add_argument("--original_model", required=True)
    p.add_argument("--hyperfitted_model", required=True)
    p.add_argument("--output_dir", default="./results/section6")
    p.add_argument("--torch_dtype", default="bfloat16")
    p.add_argument("--num_prompts", type=int, default=30)
    p.add_argument("--max_new_tokens", type=int, default=224)
    p.add_argument("--experiments", nargs="*", default=["all"],
                   choices=["all", "temperature_sweep", "decoding_baselines", "extended_metrics",
                            "complementarity", "teacher_forcing", "qualitative_examples", "layer_replacement"])
    p.set_defaults(func=cmd_section6)

    p = sub.add_parser("viz", help="Render figures from result JSONs")
    p.add_argument("--results_dir", required=True)
    p.add_argument("--output_dir", default=None)
    p.set_defaults(func=cmd_viz)

    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
