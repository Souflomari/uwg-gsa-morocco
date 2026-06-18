"""Sobol sensitivity analysis sampler and analyzer wrapper around SALib."""

import json
import numpy as np
from pathlib import Path

from SALib.sample.sobol import sample as sobol_sample
from SALib.analyze.sobol import analyze as sobol_analyze


def build_sobol_problem(top_params, full_params_path=None):
    """Build a reduced SALib problem dict for the top-k parameters.

    Args:
        top_params: List of parameter names selected from Morris screening.
        full_params_path: Path to params_bounds.json.

    Returns:
        SALib problem dict with only the selected parameters.
    """
    if full_params_path is None:
        full_params_path = (
            Path(__file__).parent.parent / "config" / "params_bounds.json"
        )
    with open(full_params_path) as f:
        cfg = json.load(f)

    name_to_bounds = dict(zip(cfg["names"], cfg["bounds"]))

    names = [p for p in top_params if p in name_to_bounds]
    bounds = [name_to_bounds[p] for p in names]

    return {
        "num_vars": len(names),
        "names": names,
        "bounds": bounds,
    }


def enforce_constraints(X, names):
    """Enforce blddensity + treecover + grasscover <= 1.0 on sample matrix."""
    has_dens = "blddensity" in names
    has_tree = "treecover" in names
    has_grass = "grasscover" in names

    if not (has_dens or has_tree or has_grass):
        return X

    X = X.copy()
    idx_dens = names.index("blddensity") if has_dens else None
    idx_tree = names.index("treecover") if has_tree else None
    idx_grass = names.index("grasscover") if has_grass else None

    for i in range(len(X)):
        total = 0
        if idx_dens is not None:
            total += X[i, idx_dens]
        if idx_tree is not None:
            total += X[i, idx_tree]
        if idx_grass is not None:
            total += X[i, idx_grass]

        if total > 1.0:
            excess = total - 1.0
            if idx_grass is not None:
                reduction = min(excess, X[i, idx_grass])
                X[i, idx_grass] -= reduction
                excess -= reduction
            if excess > 0 and idx_tree is not None:
                reduction = min(excess, X[i, idx_tree])
                X[i, idx_tree] -= reduction
    return X


def generate_samples(problem, N=1024, calc_second_order=True, seed=42):
    """Generate Sobol sample matrix.

    Args:
        problem: SALib problem dict (reduced to top-k params).
        N: Base sample size. Total = N * (2k + 2) with 2nd order.
        calc_second_order: Whether to compute 2nd-order indices.
        seed: Random seed.

    Returns:
        ndarray of shape (N*(2k+2), k) if calc_second_order else (N*(k+2), k).
    """
    X = sobol_sample(
        problem, N,
        calc_second_order=calc_second_order,
        seed=seed
    )
    X = enforce_constraints(X, problem["names"])
    return X


def analyze(problem, Y_dict, N=1024, calc_second_order=True):
    """Run Sobol analysis on multiple output metrics.

    Args:
        problem: SALib problem dict.
        Y_dict: Dict mapping metric_name -> 1D array of outputs.
        N: Base sample size (must match generate_samples).
        calc_second_order: Must match generate_samples.

    Returns:
        Dict mapping metric_name -> {S1, S1_conf, ST, ST_conf, [S2, S2_conf]}.
    """
    results = {}
    for metric_name, Y in Y_dict.items():
        Si = sobol_analyze(
            problem, Y,
            calc_second_order=calc_second_order,
            num_resamples=1000,
            seed=42
        )
        entry = {
            "S1": Si["S1"].tolist(),
            "S1_conf": Si["S1_conf"].tolist(),
            "ST": Si["ST"].tolist(),
            "ST_conf": Si["ST_conf"].tolist(),
            "names": problem["names"],
        }
        if calc_second_order:
            entry["S2"] = Si["S2"].tolist()
            entry["S2_conf"] = Si["S2_conf"].tolist()
        results[metric_name] = entry
    return results
