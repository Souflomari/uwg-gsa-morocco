#!/usr/bin/env python3
"""Post-processing and visualization for Morris/Sobol GSA results.

Usage:
    python analysis.py --phase morris
    python analysis.py --phase sobol
    python analysis.py --summary
"""

import argparse
import csv
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.morris_sampler import load_problem, analyze as morris_analyze
from src.sobol_sampler import build_sobol_problem, analyze as sobol_analyze
from src.parallel_batch import METRIC_COLS, PARAM_NAMES


PARAM_GROUPS = {
    "bldheight": "Geometry", "blddensity": "Geometry", "vertohor": "Geometry",
    "treecover": "Vegetation", "grasscover": "Vegetation", "treelat": "Vegetation",
    "vegroof": "Vegetation", "vegalbedo": "Vegetation",
    "sensAnthropHeat": "Traffic",
    "albwall": "Materials", "albroof": "Materials", "albroad": "Materials",
    "shgc": "Building energy", "fracheatcanyon": "Building energy",
    "uvalue_wall": "Building energy",
}

GROUP_COLORS = {
    "Geometry": "#E63946",
    "Vegetation": "#2A9D8F",
    "Traffic": "#E9C46A",
    "Materials": "#264653",
    "Building energy": "#F4A261",
}


def analyze_morris_combination(combo_dir):
    """Analyze a single Morris combination directory."""
    results_csv = combo_dir / "results.csv"
    samples_npy = combo_dir / "samples.npy"

    if not results_csv.exists() or not samples_npy.exists():
        return None

    df = pd.read_csv(results_csv)
    X = np.load(samples_npy)

    if len(df) < len(X):
        print(f"  WARNING: {combo_dir.name}: {len(df)}/{len(X)} runs completed")

    problem = load_problem()

    # Build Y dict for each metric, matching sample order
    Y_dict = {}
    for metric in METRIC_COLS:
        if metric in df.columns and df[metric].notna().any():
            # Map run_id to metric value
            id_to_val = dict(zip(df["run_id"], df[metric]))
            Y = np.array([id_to_val.get(i, np.nan) for i in range(len(X))],
                         dtype=np.float64)
            # Only analyze if enough non-NaN values
            mask = ~np.isnan(Y)
            if mask.sum() >= len(X) * 0.8:
                # Replace NaN with mean for SALib compatibility
                Y[np.isnan(Y)] = np.nanmean(Y)
                Y_dict[metric] = Y

    if not Y_dict:
        return None

    return morris_analyze(problem, X, Y_dict)


def run_morris_analysis():
    """Analyze all Morris combinations and generate figures."""
    morris_dir = PROJECT_ROOT / "results" / "morris"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_rankings = []

    combo_dirs = sorted([d for d in morris_dir.iterdir()
                         if d.is_dir() and (d / "results.csv").exists()])

    if not combo_dirs:
        print("No Morris results found.")
        return

    print(f"Analyzing {len(combo_dirs)} Morris combinations...\n")

    for combo_dir in combo_dirs:
        combo_name = combo_dir.name
        print(f"  {combo_name}...")

        result = analyze_morris_combination(combo_dir)
        if result is None:
            print(f"    Skipped (insufficient data)")
            continue

        # Save per-combination analysis
        with open(combo_dir / "morris_analysis.json", "w") as f:
            json.dump(result, f, indent=2)

        # Collect rankings
        for metric, si in result.items():
            for i, name in enumerate(si["names"]):
                all_rankings.append({
                    "combination": combo_name,
                    "metric": metric,
                    "param_name": name,
                    "mu_star": si["mu_star"][i],
                    "sigma": si["sigma"][i],
                    "mu_star_conf": si["mu_star_conf"][i],
                })

    if not all_rankings:
        print("No valid analysis results.")
        return

    # Save rankings CSV
    rankings_df = pd.DataFrame(all_rankings)
    rankings_df["rank"] = rankings_df.groupby(
        ["combination", "metric"]
    )["mu_star"].rank(ascending=False).astype(int)
    rankings_df.to_csv(morris_dir / "morris_rankings.csv", index=False)
    print(f"\nSaved rankings: {morris_dir / 'morris_rankings.csv'}")

    # Determine top 10 parameters across all combinations (by UTCI)
    utci_ranks = rankings_df[rankings_df["metric"] == "UTCI_stress_hours"]
    if len(utci_ranks) == 0:
        utci_ranks = rankings_df[
            rankings_df["metric"] == rankings_df["metric"].iloc[0]
        ]

    mean_mu_star = utci_ranks.groupby("param_name")["mu_star"].mean()
    top_params = mean_mu_star.sort_values(ascending=False).head(10).index.tolist()

    with open(morris_dir / "top_parameters.json", "w") as f:
        json.dump({
            "top_params": top_params,
            "mean_mu_star": mean_mu_star.sort_values(ascending=False).to_dict(),
            "metric_used": "UTCI_stress_hours",
        }, f, indent=2)
    print(f"Top 10 parameters: {top_params}")

    # Generate figures
    _plot_morris_scatter(rankings_df, fig_dir)
    _plot_morris_heatmap(rankings_df, fig_dir)


def _plot_morris_scatter(rankings_df, fig_dir):
    """Morris mu*/sigma scatter plot per metric."""
    metrics = rankings_df["metric"].unique()

    for metric in metrics:
        mdf = rankings_df[rankings_df["metric"] == metric]

        # Aggregate across combinations
        agg = mdf.groupby("param_name").agg(
            mu_star=("mu_star", "mean"),
            sigma=("sigma", "mean"),
            mu_star_conf=("mu_star_conf", "mean"),
        ).reset_index()

        fig, ax = plt.subplots(figsize=(10, 8))

        for _, row in agg.iterrows():
            group = PARAM_GROUPS.get(row["param_name"], "Other")
            color = GROUP_COLORS.get(group, "#999999")
            ax.scatter(row["mu_star"], row["sigma"], c=color, s=100,
                       edgecolors="black", linewidth=0.5, zorder=5)
            ax.annotate(
                row["param_name"], (row["mu_star"], row["sigma"]),
                textcoords="offset points", xytext=(5, 5),
                fontsize=8, fontweight="bold",
            )

        # SEM/2 line (sigma = mu_star)
        max_val = max(agg["mu_star"].max(), agg["sigma"].max()) * 1.1
        ax.plot([0, max_val], [0, max_val], "k--", alpha=0.3,
                label=r"$\sigma = \mu^*$ (non-linear/interaction)")

        # Legend for groups
        for group, color in GROUP_COLORS.items():
            ax.scatter([], [], c=color, s=80, edgecolors="black",
                       linewidth=0.5, label=group)

        ax.set_xlabel(r"$\mu^*$ (mean absolute elementary effect)", fontsize=12)
        ax.set_ylabel(r"$\sigma$ (std of elementary effects)", fontsize=12)
        ax.set_title(f"Morris Screening — {metric}\n"
                     f"(averaged across {len(mdf['combination'].unique())} "
                     f"combinations)", fontsize=13)
        ax.legend(loc="upper left", fontsize=9)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fname = fig_dir / f"morris_scatter_{metric}.png"
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {fname}")


def _plot_morris_heatmap(rankings_df, fig_dir):
    """Heatmap of parameter mu* rank across combinations."""
    for metric in rankings_df["metric"].unique():
        mdf = rankings_df[rankings_df["metric"] == metric]

        pivot = mdf.pivot_table(
            index="param_name", columns="combination",
            values="mu_star", aggfunc="mean"
        )

        # Sort by mean mu_star across combinations
        pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

        fig, ax = plt.subplots(figsize=(max(12, len(pivot.columns) * 0.8), 8))
        im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")

        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=9)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=90, fontsize=7)

        plt.colorbar(im, ax=ax, label=r"$\mu^*$")
        ax.set_title(f"Morris $\\mu^*$ Heatmap — {metric}", fontsize=13)

        plt.tight_layout()
        fname = fig_dir / f"morris_heatmap_{metric}.png"
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {fname}")


def analyze_sobol_combination(combo_dir, top_params):
    """Analyze a single Sobol combination directory."""
    results_csv = combo_dir / "results.csv"
    samples_npy = combo_dir / "samples.npy"

    if not results_csv.exists() or not samples_npy.exists():
        return None

    df = pd.read_csv(results_csv)
    X = np.load(samples_npy)

    problem = build_sobol_problem(top_params)

    Y_dict = {}
    for metric in METRIC_COLS:
        if metric in df.columns and df[metric].notna().any():
            id_to_val = dict(zip(df["run_id"], df[metric]))
            Y = np.array([id_to_val.get(i, np.nan) for i in range(len(X))],
                         dtype=np.float64)
            mask = ~np.isnan(Y)
            if mask.sum() >= len(X) * 0.8:
                Y[np.isnan(Y)] = np.nanmean(Y)
                Y_dict[metric] = Y

    if not Y_dict:
        return None

    # Infer N from sample shape: N = len(X) / (2k+2)
    k = problem["num_vars"]
    N = len(X) // (2 * k + 2)

    return sobol_analyze(problem, Y_dict, N=N, calc_second_order=True)


def run_sobol_analysis():
    """Analyze all Sobol combinations and generate figures."""
    sobol_dir = PROJECT_ROOT / "results" / "sobol"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load top parameters
    top_file = PROJECT_ROOT / "results" / "morris" / "top_parameters.json"
    if not top_file.exists():
        print("ERROR: top_parameters.json not found. Run Morris analysis first.")
        return

    with open(top_file) as f:
        top_params = json.load(f)["top_params"]

    combo_dirs = sorted([d for d in sobol_dir.iterdir()
                         if d.is_dir() and (d / "results.csv").exists()])

    if not combo_dirs:
        print("No Sobol results found.")
        return

    print(f"Analyzing {len(combo_dirs)} Sobol combinations...\n")

    all_indices = []

    for combo_dir in combo_dirs:
        combo_name = combo_dir.name
        print(f"  {combo_name}...")

        result = analyze_sobol_combination(combo_dir, top_params)
        if result is None:
            print(f"    Skipped (insufficient data)")
            continue

        with open(combo_dir / "sobol_analysis.json", "w") as f:
            json.dump(result, f, indent=2)

        for metric, si in result.items():
            for i, name in enumerate(si["names"]):
                all_indices.append({
                    "combination": combo_name,
                    "metric": metric,
                    "param_name": name,
                    "S1": si["S1"][i],
                    "S1_conf": si["S1_conf"][i],
                    "ST": si["ST"][i],
                    "ST_conf": si["ST_conf"][i],
                })

    if not all_indices:
        print("No valid Sobol results.")
        return

    indices_df = pd.DataFrame(all_indices)
    indices_df.to_csv(sobol_dir / "sobol_indices.csv", index=False)
    print(f"\nSaved indices: {sobol_dir / 'sobol_indices.csv'}")

    _plot_sobol_tornado(indices_df, fig_dir)


def _plot_sobol_tornado(indices_df, fig_dir):
    """Sobol S1/ST tornado bar chart per metric."""
    metrics = indices_df["metric"].unique()

    for metric in metrics:
        mdf = indices_df[indices_df["metric"] == metric]

        agg = mdf.groupby("param_name").agg(
            S1=("S1", "mean"),
            S1_conf=("S1_conf", "mean"),
            ST=("ST", "mean"),
            ST_conf=("ST_conf", "mean"),
        ).reset_index()

        agg = agg.sort_values("ST", ascending=True)

        fig, ax = plt.subplots(figsize=(10, max(6, len(agg) * 0.5)))

        y = np.arange(len(agg))
        bar_height = 0.35

        colors_st = [GROUP_COLORS.get(PARAM_GROUPS.get(n, ""), "#999")
                     for n in agg["param_name"]]
        colors_s1 = [c + "99" for c in colors_st]  # won't work for hex,
        # use alpha instead

        ax.barh(y + bar_height / 2, agg["ST"], bar_height,
                xerr=agg["ST_conf"], label="$S_T$ (total-order)",
                color=[GROUP_COLORS.get(PARAM_GROUPS.get(n, ""), "#999")
                       for n in agg["param_name"]],
                edgecolor="black", linewidth=0.5, alpha=0.9)

        ax.barh(y - bar_height / 2, agg["S1"], bar_height,
                xerr=agg["S1_conf"], label="$S_1$ (first-order)",
                color=[GROUP_COLORS.get(PARAM_GROUPS.get(n, ""), "#999")
                       for n in agg["param_name"]],
                edgecolor="black", linewidth=0.5, alpha=0.5)

        ax.set_yticks(y)
        ax.set_yticklabels(agg["param_name"], fontsize=10)
        ax.set_xlabel("Sobol Index", fontsize=12)
        ax.set_title(f"Sobol Sensitivity Indices — {metric}\n"
                     f"(averaged across {len(mdf['combination'].unique())} "
                     f"combinations)", fontsize=13)
        ax.legend(loc="lower right", fontsize=10)
        ax.axvline(x=0, color="black", linewidth=0.5)
        ax.grid(True, axis="x", alpha=0.3)

        plt.tight_layout()
        fname = fig_dir / f"sobol_tornado_{metric}.png"
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {fname}")


def run_summary():
    """Cross-phase summary comparing Morris screening to Sobol indices."""
    morris_csv = PROJECT_ROOT / "results" / "morris" / "morris_rankings.csv"
    sobol_csv = PROJECT_ROOT / "results" / "sobol" / "sobol_indices.csv"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if morris_csv.exists():
        mdf = pd.read_csv(morris_csv)
        print(f"Morris rankings: {len(mdf)} entries")

        # Summary table
        for metric in mdf["metric"].unique():
            subset = mdf[mdf["metric"] == metric]
            summary = subset.groupby("param_name")["mu_star"].agg(
                ["mean", "std", "min", "max"]
            ).sort_values("mean", ascending=False)
            print(f"\n--- Morris {metric} ---")
            print(summary.round(3).to_string())

    if sobol_csv.exists():
        sdf = pd.read_csv(sobol_csv)
        print(f"\nSobol indices: {len(sdf)} entries")

        for metric in sdf["metric"].unique():
            subset = sdf[sdf["metric"] == metric]
            summary = subset.groupby("param_name")[["S1", "ST"]].agg(
                ["mean", "std"]
            ).sort_values(("ST", "mean"), ascending=False)
            print(f"\n--- Sobol {metric} ---")
            print(summary.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(
        description="GSA Post-processing and Visualization"
    )
    parser.add_argument("--phase", choices=["morris", "sobol"],
                        help="Analyze specific phase")
    parser.add_argument("--summary", action="store_true",
                        help="Print cross-phase summary")

    args = parser.parse_args()

    if args.phase == "morris":
        run_morris_analysis()
    elif args.phase == "sobol":
        run_sobol_analysis()
    elif args.summary:
        run_summary()
    else:
        print("Running all available analyses...")
        run_morris_analysis()
        run_sobol_analysis()
        run_summary()


if __name__ == "__main__":
    main()
