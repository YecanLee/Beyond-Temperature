"""
Define the shared experiment container and the helper function to save the results.
"""

import os
import json
import logging
from dataclasses import dataclass
from typing import Dict
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class ExperimentResult:
    """
    Base container for the results of a single experiment.

    Args:
        experiment_name: registered name of the experiment.
        model_name: registered name of the model.
        results: dictionary containing the results of the experiment.
        metadata: dictionary containing the metadata of the experiment.
    """
    experiment_name: str
    model_name: str
    results: Dict
    metadata: Dict


def _convert_to_serializable(obj):
    """
    Recursively convert numpy types into JSON-serializable Python types.

    Args:
        obj: the object to convert.

    Returns:
        the converted object.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _convert_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_to_serializable(item) for item in obj]
    return obj


def save_results(result: ExperimentResult, output_dir: str) -> str:
    """
    Serialize an :class:`ExperimentResult` to ``<output_dir>/<name>_results.json``.

    Args:
        result: the experiment result to save.
        output_dir: the directory to save the results.

    Returns:
        the path to the saved results.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{result.experiment_name}_results.json")

    output = {
        "experiment_name": result.experiment_name,
        "model_name": result.model_name,
        "metadata": result.metadata,
        "results": _convert_to_serializable(result.results),
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Results saved to {output_path}")
    return output_path
