#!/usr/bin/env python3
"""Master CLI for UWG Global Sensitivity Analysis pipeline.

Usage:
    python batch_runner.py --phase morris --city Casablanca --dry-run
    python batch_runner.py --phase morris --full
    python batch_runner.py --phase sobol --city Marrakech --archetype Dense_medina_LCZ3 --scenario ssp585_2070
    python batch_runner.py --phase sobol --auto-select --top-n 10
"""

import argparse
import json
import sys
import os
import numpy as np
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.morris_sampler import load_problem, generate_samples as morris_samples
from src.sobol_sampler import build_sobol_problem, generate_samples as sobol_samples
from src.parallel_batch import run_batch, PARAM_NAMES


def load_configs():
    """Load all config files."""
    config_dir = PROJECT_ROOT / "config"

    with open(config_dir / "params_bounds.json") as f:
        params = json.load(f)
    with open(config_dir / "archetypes.json") as f:
        archetypes = json.load(f)
    with open(config_dir / "gcm_selection.json") as f:
        gcm = json.load(f)

    return params, archetypes, gcm


def resolve_epw_path(city_info, scenario):
    """Resolve EPW path for a given city and scenario."""
    epw_dir = PROJECT_ROOT / "config" / "cities_epws"
    city_name = None
    for cname, cinfo in gcm_config["cities"].items():
        if cinfo == city_info:
            city_name = cname
            break
    return epw_dir / f"{city_name}_{scenario}.epw"


def get_combinations(args, gcm_config, archetypes):
    """Build list of (city, archetype, scenario) combinations to run."""
    cities = list(gcm_config["cities"].keys())
    arch_names = list(archetypes.keys())
    scenarios = ["baseline", "ssp245_2050", "ssp585_2070"]

    if args.city:
        cities = [c for c in cities if c.lower() == args.city.lower()]
        if not cities:
            print(f"ERROR: City '{args.city}' not found. "
                  f"Available: {list(gcm_config['cities'].keys())}")
            sys.exit(1)

    if args.archetype:
        arch_names = [a for a in arch_names if a.lower() == args.archetype.lower()]
        if not arch_names:
            print(f"ERROR: Archetype '{args.archetype}' not found. "
                  f"Available: {list(archetypes.keys())}")
            sys.exit(1)

    if args.scenario:
        scenarios = [s for s in scenarios if s == args.scenario]
        if not scenarios:
            print("ERROR: Scenario must be: baseline, ssp245_2050, ssp585_2070")
            sys.exit(1)

    combos = []
    for city in cities:
        for arch in arch_names:
            for scen in scenarios:
                combos.append((city, arch, scen))

    return combos


def run_morris_phase(args, combos, params_config, archetypes, gcm_config):
    """Execute Morris screening phase."""
    problem = load_problem()

    # Dry-run uses r=3 → 48 runs instead of 320
    r = 3 if args.dry_run else 20
    num_levels = 4

    total_combos = len(combos)
    print(f"\n{'='*60}")
    print(f"MORRIS SCREENING PHASE")
    print(f"Trajectories: r={r}, Params: k={problem['num_vars']}")
    print(f"Runs per combination: {r * (problem['num_vars'] + 1)}")
    print(f"Combinations: {total_combos}")
    print(f"Total runs: {r * (problem['num_vars'] + 1) * total_combos}")
    print(f"Cores: {args.cores}")
    if args.dry_run:
        print("*** DRY RUN MODE ***")
    print(f"{'='*60}\n")

    for i, (city, arch, scen) in enumerate(combos, 1):
        city_info = gcm_config["cities"][city]
        epw_dir = PROJECT_ROOT / "config" / "cities_epws"
        epw_path = epw_dir / f"{city}_{scen}.epw"

        if not epw_path.exists():
            print(f"  SKIP: EPW not found: {epw_path}")
            continue

        # Rural EPW is same as input for delta-T computation
        rural_epw_path = epw_path

        combo_key = f"{city}_{arch}_{scen}"
        results_dir = PROJECT_ROOT / "results" / "morris" / combo_key

        print(f"[{i}/{total_combos}] {combo_key}")

        # Generate samples with deterministic seed per combination
        seed = hash(combo_key) % (2**31)
        X = morris_samples(problem, r=r, num_levels=num_levels, seed=seed)

        # Save sample matrix
        results_dir.mkdir(parents=True, exist_ok=True)
        np.save(results_dir / "samples.npy", X)

        summary = run_batch(
            samples=X,
            param_names=problem["names"],
            city=city,
            archetype_name=arch,
            scenario=scen,
            epw_path=epw_path,
            rural_epw_path=rural_epw_path,
            archetype_config=archetypes[arch],
            zone=city_info["zone"],
            lat=city_info["lat"],
            lon=city_info["lon"],
            results_dir=results_dir,
            n_cores=args.cores,
        )

        print(f"  Result: {summary}\n")

    # Merge all Morris results into one CSV
    _merge_results("morris")


def run_sobol_phase(args, combos, params_config, archetypes, gcm_config):
    """Execute Sobol analysis phase on selected combinations."""
    # Load top parameters from Morris analysis or use provided list
    top_params_file = PROJECT_ROOT / "results" / "morris" / "top_parameters.json"

    if args.top_params:
        top_params = args.top_params.split(",")
    elif top_params_file.exists():
        with open(top_params_file) as f:
            top_params = json.load(f)["top_params"]
    else:
        print("ERROR: No top parameters specified. Run Morris phase first, "
              "then analysis.py to generate top_parameters.json, "
              "or use --top-params param1,param2,...")
        sys.exit(1)

    top_n = min(len(top_params), args.top_n)
    top_params = top_params[:top_n]

    problem = build_sobol_problem(top_params)

    N = 16 if args.dry_run else 1024
    calc_second_order = True

    if calc_second_order:
        n_samples = N * (2 * problem["num_vars"] + 2)
    else:
        n_samples = N * (problem["num_vars"] + 2)

    total_combos = len(combos)
    print(f"\n{'='*60}")
    print(f"SOBOL ANALYSIS PHASE")
    print(f"Base N={N}, Params: k={problem['num_vars']}")
    print(f"Runs per combination: {n_samples}")
    print(f"Combinations: {total_combos}")
    print(f"Total runs: {n_samples * total_combos}")
    print(f"Top parameters: {top_params}")
    print(f"Cores: {args.cores}")
    if args.dry_run:
        print("*** DRY RUN MODE ***")
    print(f"{'='*60}\n")

    for i, (city, arch, scen) in enumerate(combos, 1):
        city_info = gcm_config["cities"][city]
        epw_dir = PROJECT_ROOT / "config" / "cities_epws"
        epw_path = epw_dir / f"{city}_{scen}.epw"

        if not epw_path.exists():
            print(f"  SKIP: EPW not found: {epw_path}")
            continue

        rural_epw_path = epw_path

        combo_key = f"{city}_{arch}_{scen}"
        results_dir = PROJECT_ROOT / "results" / "sobol" / combo_key

        print(f"[{i}/{total_combos}] {combo_key}")

        seed = hash(combo_key) % (2**31)
        X = sobol_samples(problem, N=N, calc_second_order=calc_second_order,
                          seed=seed)

        results_dir.mkdir(parents=True, exist_ok=True)
        np.save(results_dir / "samples.npy", X)

        # For Sobol, we need the full 15 params but only vary the top-k.
        # Fill non-varied params with archetype nominal values.
        nominal = archetypes[arch]["nominal"]
        full_samples = np.zeros((len(X), len(PARAM_NAMES)))
        for j, pn in enumerate(PARAM_NAMES):
            if pn in problem["names"]:
                col_idx = problem["names"].index(pn)
                full_samples[:, j] = X[:, col_idx]
            else:
                full_samples[:, j] = nominal[pn]

        summary = run_batch(
            samples=full_samples,
            param_names=PARAM_NAMES,
            city=city,
            archetype_name=arch,
            scenario=scen,
            epw_path=epw_path,
            rural_epw_path=rural_epw_path,
            archetype_config=archetypes[arch],
            zone=city_info["zone"],
            lat=city_info["lat"],
            lon=city_info["lon"],
            results_dir=results_dir,
            n_cores=args.cores,
        )

        print(f"  Result: {summary}\n")

    _merge_results("sobol")


def _merge_results(phase):
    """Merge all per-combination CSVs into one master results file."""
    import csv
    from src.parallel_batch import RESULT_COLUMNS

    phase_dir = PROJECT_ROOT / "results" / phase
    output = PROJECT_ROOT / "results" / f"{phase}_results.csv"

    all_rows = []
    for combo_dir in sorted(phase_dir.iterdir()):
        csv_path = combo_dir / "results.csv"
        if csv_path.exists():
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    all_rows.append(row)

    if all_rows:
        with open(output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nMerged {len(all_rows)} rows -> {output}")
    else:
        print(f"\nNo results to merge for {phase} phase.")


# Global config reference for resolve_epw_path
gcm_config = None


def main():
    global gcm_config

    parser = argparse.ArgumentParser(
        description="UWG Global Sensitivity Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Morris dry-run for one city (48 runs)
  python batch_runner.py --phase morris --city Casablanca --dry-run

  # Full Morris screening (19,200 runs)
  python batch_runner.py --phase morris --full

  # Sobol for specific combination
  python batch_runner.py --phase sobol --city Fes --archetype Dense_medina_LCZ3 --scenario baseline

  # Sobol with explicit top parameters
  python batch_runner.py --phase sobol --city Marrakech --top-params bldheight,blddensity,vertohor,albroad,sensAnthropHeat
        """,
    )
    parser.add_argument("--phase", required=True, choices=["morris", "sobol"],
                        help="GSA phase: morris (screening) or sobol (indices)")
    parser.add_argument("--city", help="Single city (default: all 5)")
    parser.add_argument("--archetype", help="Single archetype (default: all 4)")
    parser.add_argument("--scenario", help="Single scenario (default: all 3)")
    parser.add_argument("--full", action="store_true",
                        help="Run all 60 combinations")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validation mode: ~50 runs per combination")
    parser.add_argument("--cores", type=int, default=6,
                        help="Number of CPU cores (default: 6)")
    parser.add_argument("--top-params",
                        help="Comma-separated top params for Sobol phase")
    parser.add_argument("--top-n", type=int, default=10,
                        help="Number of top params for Sobol (default: 10)")

    args = parser.parse_args()

    if not args.full and not args.city and not args.dry_run:
        parser.error("Specify --city, --full, or --dry-run")

    params_config, archetypes, gcm_config = load_configs()
    combos = get_combinations(args, gcm_config, archetypes)

    if not combos:
        print("No valid combinations found.")
        sys.exit(1)

    print(f"Pipeline root: {PROJECT_ROOT}")
    print(f"Combinations to run: {len(combos)}")

    if args.phase == "morris":
        run_morris_phase(args, combos, params_config, archetypes, gcm_config)
    elif args.phase == "sobol":
        run_sobol_phase(args, combos, params_config, archetypes, gcm_config)


if __name__ == "__main__":
    main()
