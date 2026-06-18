"""Morris screening sampler and analyzer wrapper around SALib."""

import json
import numpy as np
from pathlib import Path

from SALib.sample.morris import sample as morris_sample
from SALib.analyze.morris import analyze as morris_analyze


def load_problem(params_path=None):
    """Load the SALib problem dict from params_bounds.json."""
    if params_path is None:
        params_path = Path(__file__).parent.parent / "config" / "params_bounds.json"
    with open(params_path) as f:
        cfg = json.load(f)
    return {
        "num_vars": cfg["num_vars"],
        "names": cfg["names"],
        "bounds": cfg["bounds"],
    }


def enforce_constraints(X, names):
    """Enforce blddensity + treecover + grasscover <= 1.0 on sample matrix.

    Reduces grasscover first, then treecover.
    """
    idx_dens = names.index("blddensity")
    idx_tree = names.index("treecover")
    idx_grass = names.index("grasscover")

    X = X.copy()
    for i in range(len(X)):
        total = X[i, idx_dens] + X[i, idx_tree] + X[i, idx_grass]
        if total > 1.0:
            excess = total - 1.0
            # Reduce grasscover first
            reduction = min(excess, X[i, idx_grass])
            X[i, idx_grass] -= reduction
            excess -= reduction
            # Then treecover
            if excess > 0:
                reduction = min(excess, X[i, idx_tree])
                X[i, idx_tree] -= reduction
    return X


def generate_samples(problem, r=20, num_levels=4, seed=42):
    """Generate Morris sample matrix.

    Args:
        problem: SALib problem dict.
        r: Number of trajectories (default 20).
        num_levels: Number of grid levels (default 4).
        seed: Random seed for reproducibility.

    Returns:
        ndarray of shape (r * (k+1), k) where k = num_vars.
    """
    X = morris_sample(problem, N=r, num_levels=num_levels, seed=seed)
    X = enforce_constraints(X, problem["names"])
    return X


def analyze(problem, X, Y_dict, num_levels=4):
    """Run Morris analysis on multiple output metrics.

    Args:
        problem: SALib problem dict.
        X: Sample matrix from generate_samples().
        Y_dict: Dict mapping metric_name -> 1D array of outputs.
        num_levels: Must match generate_samples().

    Returns:
        Dict mapping metric_name -> {mu_star, sigma, mu_star_conf, names}.
    """
    results = {}
    for metric_name, Y in Y_dict.items():
        Si = morris_analyze(
            problem, X, Y,
            num_levels=num_levels,
            num_resamples=1000,
            seed=42
        )
        names = Si["names"]
        if hasattr(names, "tolist"):
            names = names.tolist()
        results[metric_name] = {
            "mu_star": Si["mu_star"].tolist(),
            "sigma": Si["sigma"].tolist(),
            "mu_star_conf": Si["mu_star_conf"].tolist(),
            "names": list(names),
        }
    return results


def rank_parameters(morris_results, metric="UTCI_stress_hours", top_n=10):
    """Rank parameters by mu_star for a given metric.

    Returns:
        List of (param_name, mu_star, sigma) tuples sorted by mu_star desc.
    """
    res = morris_results[metric]
    ranked = sorted(
        zip(res["names"], res["mu_star"], res["sigma"]),
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked[:top_n]
