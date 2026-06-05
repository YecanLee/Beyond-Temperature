"""
Reads ``*_results.json`` files and produces the temperature-matching, rank-analysis, static-injection, and
layer-wise representation figures.
"""

import argparse
import json
import logging
import os
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13,
    "legend.fontsize": 10, "figure.figsize": (8, 5), "figure.dpi": 150,
})


def load_results(results_dir: str) -> Dict:
    results = {}
    for filename in os.listdir(results_dir):
        if filename.endswith("_results.json"):
            with open(os.path.join(results_dir, filename)) as f:
                data = json.load(f)
            exp_name = data.get("experiment_name", filename.replace("_results.json", ""))
            results[exp_name] = data
    return results


def _save(fig_path: str):
    plt.savefig(fig_path, bbox_inches="tight", dpi=300)
    plt.savefig(fig_path.replace(".pdf", ".png"), bbox_inches="tight", dpi=300)
    logger.info(f"Saved: {fig_path}")
    plt.close()


def plot_temperature_matching(results: Dict, output_dir: str):
    exp = results.get("temperature_matching", {})
    comparison = exp.get("results", {}).get("generation_comparison", {}).get("aggregated", {})
    if not comparison:
        logger.warning("No temperature_matching results found")
        return
    exp_results = exp["results"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    models = ["Original\n(greedy)", f"Original\n(T={exp_results['matched_temperature']:.2f})",
              "Hyperfitted\n(greedy)"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    ttrs = [comparison["original_greedy"]["mean_ttr"], comparison["original_matched_temp"]["mean_ttr"],
            comparison["hyperfitted_greedy"]["mean_ttr"]]
    stds = [comparison["original_greedy"]["std_ttr"], comparison["original_matched_temp"]["std_ttr"],
            comparison["hyperfitted_greedy"]["std_ttr"]]
    bars = axes[0].bar(models, ttrs, yerr=stds, capsize=5, color=colors, alpha=0.8)
    axes[0].set_ylabel("Type-Token Ratio (TTR)")
    axes[0].set_title("Generation Quality\n(Higher TTR = Less Repetition)")
    axes[0].set_ylim(0, 1)
    for bar, ttr in zip(bars, ttrs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f"{ttr:.3f}", ha="center", va="bottom")

    entropies = [exp_results["original_entropy_default"], exp_results["original_entropy_matched"],
                 exp_results["hyperfitted_entropy"]]
    bars2 = axes[1].bar(models, entropies, color=colors, alpha=0.8)
    axes[1].set_ylabel("Prediction Entropy")
    axes[1].set_title("Distribution Entropy\n(Matched between Original+T and Hyperfitted)")
    for bar, ent in zip(bars2, entropies):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                     f"{ent:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    _save(os.path.join(output_dir, "figure_temperature_comparison.pdf"))


def plot_rank_analysis(results: Dict, output_dir: str):
    exp = results.get("rank_analysis", {})
    exp_results = exp.get("results", {})
    top1_comp = exp_results.get("top1_comparison", {})
    if not top1_comp:
        logger.warning("No rank_analysis results found")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    k_values = [1, 5, 10, 50, 100]
    rates = [top1_comp.get("top1_agreement", 0), top1_comp.get("hyper_top1_in_orig_top5", 0),
             top1_comp.get("hyper_top1_in_orig_top10", 0), top1_comp.get("hyper_top1_in_orig_top50", 0),
             top1_comp.get("hyper_top1_in_orig_top100", 0)]
    axes[0].bar([str(k) for k in k_values], rates, color="steelblue", alpha=0.8)
    axes[0].set_xlabel("Original Model Top-K")
    axes[0].set_ylabel("Rate")
    axes[0].set_title("Hyperfitted Top-1 in Original Top-K")
    axes[0].set_ylim(0, 1)
    for i, rate in enumerate(rates):
        axes[0].text(i, rate + 0.02, f"{rate:.3f}", ha="center", va="bottom")

    promoted = exp_results.get("promoted_tokens", [])[:15]
    if promoted:
        tokens = [p["token_str"][:10] for p in promoted]
        improvements = [p["rank_improvement"] for p in promoted]
        y_pos = np.arange(len(tokens))
        axes[1].barh(y_pos, improvements, color="forestgreen", alpha=0.8)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(tokens)
        axes[1].set_xlabel("Rank Improvement")
        axes[1].set_title("Most Promoted Tokens")
        axes[1].invert_yaxis()
    plt.tight_layout()
    _save(os.path.join(output_dir, "figure_rank_analysis.pdf"))


def plot_static_injection(results: Dict, output_dir: str):
    # Accept either the new ("static_injection") or legacy ("synthetic_hyperfitting") key.
    exp = results.get("static_injection") or results.get("synthetic_hyperfitting") or {}
    exp_results = exp.get("results", {})
    baselines = exp_results.get("baselines", {})
    synthetic = exp_results.get("synthetic_by_scale", {})
    if not synthetic:
        logger.warning("No static_injection results found")
        return
    _, ax = plt.subplots(figsize=(10, 6))
    scales = sorted(float(s) for s in synthetic.keys())
    ttrs = [synthetic[str(s) if str(s) in synthetic else s]["mean_ttr"] for s in scales]
    ax.plot(scales, ttrs, "o-", color="purple", linewidth=2, markersize=8, label="Static Injection")
    orig_ttr = baselines.get("original", {}).get("mean_ttr", 0)
    hyper_ttr = baselines.get("hyperfitted", {}).get("mean_ttr", 0)
    ax.axhline(y=orig_ttr, color="blue", linestyle="--", linewidth=2, label=f"Original ({orig_ttr:.3f})")
    ax.axhline(y=hyper_ttr, color="green", linestyle="--", linewidth=2, label=f"Hyperfitted ({hyper_ttr:.3f})")
    ax.set_xlabel("Injection Scale (alpha)")
    ax.set_ylabel("Type-Token Ratio (TTR)")
    ax.set_title("Static Injection: Can a Fixed Logit Bias Replicate Hyperfitting?")
    ax.set_xscale("log")
    ax.legend()
    plt.tight_layout()
    _save(os.path.join(output_dir, "figure_static_injection.pdf"))


def plot_representation(results: Dict, output_dir: str):
    exp = results.get("representation_analysis", {})
    layer_analysis = exp.get("results", {}).get("layer_wise_analysis", [])
    if not layer_analysis:
        logger.warning("No representation_analysis results found")
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    layers = [l["layer"] for l in layer_analysis]
    axes[0, 0].plot(layers, [l["mean_cosine_sim"] for l in layer_analysis], "o-", color="steelblue", linewidth=2)
    axes[0, 0].set(xlabel="Layer", ylabel="Cosine Similarity", title="Hidden State Similarity", ylim=(0, 1))
    axes[0, 1].plot(layers, [l["mean_l2_dist"] for l in layer_analysis], "o-", color="coral", linewidth=2)
    axes[0, 1].set(xlabel="Layer", ylabel="L2 Distance", title="Hidden State Distance (Terminal Expansion)")
    axes[1, 0].bar(layers, [l["mean_dim_change"] for l in layer_analysis], color="forestgreen", alpha=0.8)
    axes[1, 0].set(xlabel="Layer", ylabel="Effective Dim Change", title="Change in Effective Dimensionality")
    axes[1, 0].axhline(y=0, color="black", linewidth=0.5)
    axes[1, 1].bar(layers, [l["mean_norm_change"] for l in layer_analysis], color="purple", alpha=0.8)
    axes[1, 1].set(xlabel="Layer", ylabel="Norm Change", title="Change in Hidden State Norm")
    axes[1, 1].axhline(y=0, color="black", linewidth=0.5)
    plt.tight_layout()
    _save(os.path.join(output_dir, "figure_layer_analysis.pdf"))


def main():
    parser = argparse.ArgumentParser(description="Generate figures from experiment results")
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    output_dir = args.output_dir or os.path.join(args.results_dir, "figures")
    os.makedirs(output_dir, exist_ok=True)
    results = load_results(args.results_dir)
    logger.info(f"Loaded results for: {list(results.keys())}")

    plot_temperature_matching(results, output_dir)
    plot_rank_analysis(results, output_dir)
    plot_static_injection(results, output_dir)
    plot_representation(results, output_dir)
    logger.info(f"All figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
