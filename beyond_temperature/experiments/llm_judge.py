"""
LLM-as-Judge pairwise evaluation framework (paper Section 5, Table 5).

Generates randomized A/B continuation pairs from two models (e.g. Late-Stage
LoRA vs. Full LoRA) and exports them for pairwise judging (the paper uses
DeepSeek-V3.2; the judge prompt lives in the paper appendix, you may change it to your preferred LLM). 
The actual judging calls are left to the user's preferred LLM API.
"""

import json
import logging
import os
from typing import Dict, List
import numpy as np
from tqdm import tqdm

from ..modeling import generate_greedy

logger = logging.getLogger(__name__)

_QUESTIONS = [
    {"aspect": "fluency", "question": "Which text is more fluent and grammatically correct?"},
    {"aspect": "coherence", "question": "Which text is more coherent and logically consistent?"},
    {"aspect": "diversity", "question": "Which text is more interesting and uses more diverse vocabulary?"},
    {"aspect": "repetition", "question": "Which text has LESS repetition?"},
    {"aspect": "overall", "question": "Overall, which text do you prefer?"},
]


class PairwiseEvalFramework:
    """Generate randomized A/B pairs from two models for LLM-as-Judge evaluation."""

    def __init__(self, model_a, model_b, tokenizer, device: str = "cuda",
                 label_a: str = "model_a", label_b: str = "model_b"):
        self.model_a = model_a
        self.model_b = model_b
        self.tokenizer = tokenizer
        self.device = device
        self.label_a = label_a
        self.label_b = label_b

    def generate_evaluation_pairs(self, prompts: List[str], max_new_tokens: int = 224) -> List[Dict]:
        pairs = []
        for i, prompt in enumerate(tqdm(prompts, desc="Generating evaluation pairs")):
            text_a_gen = self.tokenizer.decode(
                generate_greedy(self.model_a, self.tokenizer, prompt, max_new_tokens, self.device),
                skip_special_tokens=True)
            text_b_gen = self.tokenizer.decode(
                generate_greedy(self.model_b, self.tokenizer, prompt, max_new_tokens, self.device),
                skip_special_tokens=True)

            # Randomize display order to avoid position bias.
            if np.random.random() > 0.5:
                text_a, text_b, lab_a, lab_b = text_a_gen, text_b_gen, self.label_a, self.label_b
            else:
                text_a, text_b, lab_a, lab_b = text_b_gen, text_a_gen, self.label_b, self.label_a

            pairs.append({
                "id": i, "prompt": prompt, "text_a": text_a, "text_b": text_b,
                "label_a": lab_a, "label_b": lab_b,
                "questions": [{**q, "options": ["A", "B", "Tie"]} for q in _QUESTIONS],
            })
        return pairs

    def export_for_annotation(self, pairs: List[Dict], output_path: str):
        with open(output_path, "w") as f:
            json.dump(pairs, f, indent=2)
        txt_path = output_path.replace(".json", ".txt")
        with open(txt_path, "w") as f:
            f.write("PAIRWISE EVALUATION STUDY\n" + "=" * 80 + "\n\n")
            for pair in pairs:
                f.write(f"--- Pair {pair['id'] + 1} ---\n\nPROMPT: {pair['prompt']}\n\n")
                f.write(f"TEXT A:\n{pair['text_a']}\n\nTEXT B:\n{pair['text_b']}\n\n")
                for q in pair["questions"]:
                    f.write(f"Q ({q['aspect']}): {q['question']}\n   Options: "
                            f"{', '.join(q['options'])}\n   Your answer: _____\n\n")
                f.write("-" * 80 + "\n\n")
        logger.info(f"Exported {len(pairs)} pairs to {output_path} and {txt_path}")

    def run(self, prompts: List[str], output_dir: str, max_new_tokens: int = 224) -> Dict:
        logger.info("LLM-as-Judge Pairwise Evaluation Framework")
        os.makedirs(output_dir, exist_ok=True)
        pairs = self.generate_evaluation_pairs(prompts, max_new_tokens)
        output_path = os.path.join(output_dir, "pairwise_eval_pairs.json")
        self.export_for_annotation(pairs, output_path)
        logger.info(f"Generated {len(pairs)} evaluation pairs at {output_path}")
        return {"num_pairs": len(pairs), "output_path": output_path,
                "sample_pair": pairs[0] if pairs else None}


# Backwards-compatible alias.
ExperimentE_HumanEvalFramework = PairwiseEvalFramework
