#!/usr/bin/env python3
"""Weekend unattended orchestrator for UWG GSA pipeline.

Single-command execution:
    python run_weekend.py

Performs:
    1. Pre-flight environment checks
    2. Full Morris screening (60 combos, r=20)
    3. Morris analysis + figures + top-10 parameter selection
    4. Budget-aware Sobol analysis on auto-selected high-priority combinations
    5. Sobol analysis + tornado figures
    6. LaTeX article auto-generation (incorporates both phases)
    7. Completion summary

Time-budgeted: stops starting new Morris combos with `morris_reserve` hours
remaining; allocates remaining time to Sobol with `analysis_reserve` hours
reserved for analysis + article generation.
"""

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

LOG_PATH = PROJECT_ROOT / "results" / "weekend_run.log"


def log(msg, also_stdout=True):
    """Write to log file and optionally stdout."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if also_stdout:
        print(line, flush=True)


def preflight_check(skip_smoke_test=False):
    """Verify environment before long-running execution."""
    log("=" * 70)
    log("PRE-FLIGHT CHECKS")
    log("=" * 70)

    # 1. Required packages
    log("[1/5] Checking Python packages...")
    for pkg in ["uwg", "SALib", "ladybug.epw", "ladybug_comfort.utci",
                "numpy", "pandas", "matplotlib"]:
        try:
            __import__(pkg)
            log(f"  OK  {pkg}")
        except ImportError as e:
            log(f"  FAIL {pkg}: {e}")
            log("Install missing packages: pip install -r requirements.txt")
            return False

    # 2. EPW files
    log("[2/5] Checking EPW files...")
    epw_dir = PROJECT_ROOT / "config" / "cities_epws"
    cities = ["Casablanca", "Tangier", "Fes", "Marrakech", "Agadir"]
    scenarios = ["baseline", "ssp245_2050", "ssp585_2070"]
    missing = []
    for city in cities:
        for scen in scenarios:
            path = epw_dir / f"{city}_{scen}.epw"
            if not path.exists():
                missing.append(str(path))
    if missing:
        log(f"  FAIL Missing {len(missing)} EPW files:")
        for m in missing[:5]:
            log(f"    {m}")
        return False
    log(f"  OK  All 15 EPW files present")

    # 3. Config files
    log("[3/5] Checking config files...")
    for cfg in ["archetypes.json", "params_bounds.json", "gcm_selection.json"]:
        path = PROJECT_ROOT / "config" / cfg
        if not path.exists():
            log(f"  FAIL Missing {cfg}")
            return False
        try:
            with open(path) as f:
                json.load(f)
            log(f"  OK  {cfg}")
        except json.JSONDecodeError as e:
            log(f"  FAIL Invalid JSON in {cfg}: {e}")
            return False

    # 4. Results dir writable
    log("[4/5] Checking results directory...")
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    test_file = results_dir / ".write_test"
    try:
        test_file.write_text("test")
        test_file.unlink()
        log("  OK  results/ writable")
    except Exception as e:
        log(f"  FAIL results/ not writable: {e}")
        return False

    # 5. Smoke test (single UWG run)
    if skip_smoke_test:
        log("[5/5] Smoke test skipped (--skip-pretest)")
    else:
        log("[5/5] Smoke test (single UWG run, ~2 min)...")
        try:
            from src.uwg_runner import run_single, cleanup_temp
            from src.utci_analyzer import compute_all_metrics

            with open(PROJECT_ROOT / "config" / "archetypes.json") as f:
                archetypes = json.load(f)
            arch = archetypes["Dense_medina_LCZ3"]
            params = dict(arch["nominal"])
            epw = str(PROJECT_ROOT / "config" / "cities_epws" /
                      "Casablanca_baseline.epw")

            t0 = time.time()
            result = run_single(
                run_id=-1, param_values=params,
                epw_path=epw, archetype_config=arch, zone="3C",
            )
            if result["status"] != "ok":
                log(f"  FAIL Smoke test error: {result.get('error_msg')}")
                return False

            metrics = compute_all_metrics(
                result["urban_epw_path"], epw, lat=33.57, lon=-7.67
            )
            cleanup_temp(result)
            elapsed = time.time() - t0

            log(f"  OK  Smoke test passed in {elapsed:.0f}s")
            log(f"      UTCI={metrics['UTCI_stress_hours']}h, "
                f"dT_mean={metrics['dT_mean']}C")
        except Exception as e:
            log(f"  FAIL Smoke test exception: {e}")
            log(traceback.format_exc())
            return False

    log("")
    log("All pre-flight checks PASSED")
    log("=" * 70)
    return True


def list_combinations():
    """Return deterministic list of (city, archetype, scenario) tuples."""
    combos = []
    cities = ["Casablanca", "Tangier", "Fes", "Marrakech", "Agadir"]
    archs = ["Dense_medina_LCZ3", "Modern_residential_LCZ6",
             "Commercial_LCZ2", "Suburban_villa_LCZ8"]
    scens = ["baseline", "ssp245_2050", "ssp585_2070"]
    for city in cities:
        for arch in archs:
            for scen in scens:
                combos.append((city, arch, scen))
    return combos


def run_morris_phase(morris_r, n_cores, budget_sec, t_start,
                     reserve_hours=8):
    """Run Morris screening across all combinations with time budget.

    Returns number of combinations fully completed.
    """
    from src.morris_sampler import load_problem, generate_samples as morris_samples
    from src.parallel_batch import run_batch
    import numpy as np

    log("")
    log("=" * 70)
    log(f"MORRIS SCREENING PHASE")
    log(f"  r={morris_r}, k=15 -> {morris_r * 16} runs/combination")
    log(f"  Cores: {n_cores}")
    log(f"  Budget: {budget_sec/3600:.1f}h total, reserving "
        f"{reserve_hours}h for analysis+article")
    log("=" * 70)

    problem = load_problem()

    with open(PROJECT_ROOT / "config" / "archetypes.json") as f:
        archetypes = json.load(f)
    with open(PROJECT_ROOT / "config" / "gcm_selection.json") as f:
        gcm = json.load(f)

    combos = list_combinations()
    completed = 0
    skipped = 0

    for i, (city, arch, scen) in enumerate(combos, 1):
        elapsed = time.time() - t_start
        remaining = budget_sec - elapsed

        if remaining < reserve_hours * 3600:
            skipped = len(combos) - i + 1
            log("")
            log(f"TIME BUDGET REACHED after {i-1}/{len(combos)} combinations")
            log(f"  Elapsed: {elapsed/3600:.1f}h, remaining: "
                f"{remaining/3600:.1f}h")
            log(f"  Skipping {skipped} remaining combos to reserve time")
            break

        combo_key = f"{city}_{arch}_{scen}"
        epw_path = PROJECT_ROOT / "config" / "cities_epws" / f"{city}_{scen}.epw"

        if not epw_path.exists():
            log(f"[{i}/{len(combos)}] SKIP {combo_key}: EPW not found")
            continue

        city_info = gcm["cities"][city]
        log("")
        log(f"[{i}/{len(combos)}] {combo_key} "
            f"(elapsed {elapsed/3600:.1f}h, remaining {remaining/3600:.1f}h)")

        # Generate samples (deterministic seed per combo)
        seed = hash(combo_key) % (2**31)
        X = morris_samples(problem, r=morris_r, num_levels=4, seed=seed)

        results_dir = PROJECT_ROOT / "results" / "morris" / combo_key
        results_dir.mkdir(parents=True, exist_ok=True)
        np.save(results_dir / "samples.npy", X)

        try:
            summary = run_batch(
                samples=X,
                param_names=problem["names"],
                city=city,
                archetype_name=arch,
                scenario=scen,
                epw_path=epw_path,
                rural_epw_path=epw_path,
                archetype_config=archetypes[arch],
                zone=city_info["zone"],
                lat=city_info["lat"],
                lon=city_info["lon"],
                results_dir=results_dir,
                n_cores=n_cores,
            )
            log(f"  Done: {summary['completed']} ok, {summary['errors']} errors, "
                f"{summary['elapsed_seconds']:.0f}s")
            if summary["completed"] > 0:
                completed += 1
        except KeyboardInterrupt:
            log("Interrupted by user")
            raise
        except Exception as e:
            log(f"  Combo failed: {e}")
            log(traceback.format_exc()[-500:])

    # Merge all results
    try:
        from batch_runner import _merge_results
        _merge_results("morris")
    except Exception as e:
        log(f"Warning: merge_results failed: {e}")

    log("")
    log(f"MORRIS PHASE DONE: {completed}/{len(combos)} combinations completed")
    return completed


def run_morris_analysis_phase():
    """Run Morris analysis on all available results."""
    log("")
    log("=" * 70)
    log("MORRIS ANALYSIS PHASE")
    log("=" * 70)

    try:
        from analysis import run_morris_analysis
        run_morris_analysis()
        log("Morris analysis completed")
        return True
    except Exception as e:
        log(f"Analysis failed: {e}")
        log(traceback.format_exc())
        return False


def select_sobol_combos(n_combos):
    """Auto-select top-N (city, archetype, scenario) combinations for Sobol.

    Priority criterion: combinations with the largest spread of UTCI stress
    hours across Morris samples (largest sensitivity signal). Falls back to
    highest mean UTCI if rankings unavailable.
    """
    import pandas as pd

    merged_path = PROJECT_ROOT / "results" / "morris_results.csv"
    if not merged_path.exists():
        log("  No merged Morris results; using fallback selection")
        return [
            ("Marrakech", "Dense_medina_LCZ3", "ssp585_2070"),
            ("Casablanca", "Commercial_LCZ2", "ssp245_2050"),
            ("Agadir", "Modern_residential_LCZ6", "baseline"),
        ][:n_combos]

    df = pd.read_csv(merged_path)
    df["UTCI_stress_hours"] = pd.to_numeric(
        df["UTCI_stress_hours"], errors="coerce")
    df = df.dropna(subset=["UTCI_stress_hours"])

    grouped = df.groupby(["city", "archetype", "scenario"])[
        "UTCI_stress_hours"]
    spread = grouped.agg(lambda x: x.max() - x.min())
    mean_v = grouped.mean()

    # Composite score: spread * mean (favors hot, sensitive combos)
    score = (spread * (mean_v / mean_v.max())).sort_values(ascending=False)

    selected = score.head(n_combos).index.tolist()
    log(f"  Selected {len(selected)} Sobol combinations:")
    for s in selected:
        log(f"    {s[0]}_{s[1]}_{s[2]} (spread={spread[s]:.0f}h)")
    return selected


def run_sobol_phase(sobol_n, n_cores, t_start, budget_sec,
                    analysis_reserve_hours=4):
    """Run Sobol analysis on auto-selected combinations using top-10 params
    from Morris.

    Allocates as many Sobol combinations as fit in remaining budget,
    keeping `analysis_reserve_hours` buffer for analysis + article.
    """
    log("")
    log("=" * 70)
    log("SOBOL ANALYSIS PHASE")
    log("=" * 70)

    # Load top parameters from Morris
    top_path = PROJECT_ROOT / "results" / "morris" / "top_parameters.json"
    if not top_path.exists():
        log("  Skipping: top_parameters.json not found "
            "(Morris analysis may have failed)")
        return 0

    with open(top_path) as f:
        top_data = json.load(f)
    top_params = top_data["top_params"]
    log(f"  Top 10 params from Morris: {top_params}")

    # Estimate runtime per combo
    k = len(top_params)
    runs_per_combo = sobol_n * (2 * k + 2)  # 2nd order
    sec_per_run = 110  # conservative estimate from dry-run
    sec_per_combo = runs_per_combo * sec_per_run / n_cores
    h_per_combo = sec_per_combo / 3600

    elapsed = time.time() - t_start
    remaining = budget_sec - elapsed - analysis_reserve_hours * 3600
    if remaining <= 0:
        log(f"  Skipping Sobol: no time remaining "
            f"(elapsed {elapsed/3600:.1f}h, need "
            f"{analysis_reserve_hours}h reserve)")
        return 0

    n_sobol_combos = max(1, int(remaining / sec_per_combo))
    if n_sobol_combos == 0:
        log(f"  Skipping Sobol: each combo needs ~{h_per_combo:.1f}h, "
            f"only {remaining/3600:.1f}h available")
        return 0

    log(f"  Sobol N={sobol_n}, k={k}, ~{runs_per_combo} runs/combo")
    log(f"  Estimated {h_per_combo:.1f}h per combo at {n_cores} cores")
    log(f"  Remaining budget: {remaining/3600:.1f}h "
        f"-> attempting {n_sobol_combos} combination(s)")

    # Auto-select combinations
    selected = select_sobol_combos(n_sobol_combos)

    from src.sobol_sampler import build_sobol_problem, generate_samples as sobol_samples
    from src.parallel_batch import run_batch, PARAM_NAMES
    import numpy as np

    with open(PROJECT_ROOT / "config" / "archetypes.json") as f:
        archetypes = json.load(f)
    with open(PROJECT_ROOT / "config" / "gcm_selection.json") as f:
        gcm = json.load(f)

    problem = build_sobol_problem(top_params)
    completed = 0

    for i, (city, arch, scen) in enumerate(selected, 1):
        elapsed = time.time() - t_start
        remaining_now = budget_sec - elapsed - analysis_reserve_hours * 3600
        if remaining_now < sec_per_combo * 0.8:
            log(f"  Stopping Sobol after {i-1}/{len(selected)} "
                f"(insufficient time)")
            break

        combo_key = f"{city}_{arch}_{scen}"
        epw_path = PROJECT_ROOT / "config" / "cities_epws" / f"{city}_{scen}.epw"
        if not epw_path.exists():
            log(f"  [{i}/{len(selected)}] SKIP {combo_key}: EPW not found")
            continue

        city_info = gcm["cities"][city]
        log(f"  [{i}/{len(selected)}] {combo_key} (elapsed "
            f"{elapsed/3600:.1f}h, remaining {remaining_now/3600:.1f}h)")

        seed = hash(combo_key) % (2**31)
        X = sobol_samples(problem, N=sobol_n,
                          calc_second_order=True, seed=seed)

        # Expand to full 15-param sample matrix using archetype nominals
        nominal = archetypes[arch]["nominal"]
        full_samples = np.zeros((len(X), len(PARAM_NAMES)))
        for j, pn in enumerate(PARAM_NAMES):
            if pn in problem["names"]:
                col_idx = problem["names"].index(pn)
                full_samples[:, j] = X[:, col_idx]
            else:
                full_samples[:, j] = nominal[pn]

        results_dir = PROJECT_ROOT / "results" / "sobol" / combo_key
        results_dir.mkdir(parents=True, exist_ok=True)
        np.save(results_dir / "samples.npy", X)

        try:
            summary = run_batch(
                samples=full_samples,
                param_names=PARAM_NAMES,
                city=city,
                archetype_name=arch,
                scenario=scen,
                epw_path=epw_path,
                rural_epw_path=epw_path,
                archetype_config=archetypes[arch],
                zone=city_info["zone"],
                lat=city_info["lat"],
                lon=city_info["lon"],
                results_dir=results_dir,
                n_cores=n_cores,
            )
            log(f"    Done: {summary['completed']} ok, "
                f"{summary['errors']} errors")
            if summary["completed"] > 0:
                completed += 1
        except Exception as e:
            log(f"    Combo failed: {e}")

    # Merge sobol results
    try:
        from batch_runner import _merge_results
        _merge_results("sobol")
    except Exception as e:
        log(f"  Sobol merge_results failed: {e}")

    # Run sobol analysis
    log("")
    log("Running Sobol analysis...")
    try:
        from analysis import run_sobol_analysis
        run_sobol_analysis()
        log("Sobol analysis completed")
    except Exception as e:
        log(f"Sobol analysis failed: {e}")

    return completed


def run_article_phase():
    """Generate LaTeX manuscript from analysis results."""
    log("")
    log("=" * 70)
    log("ARTICLE GENERATION PHASE")
    log("=" * 70)

    try:
        import generate_article
        generate_article.main()
        log("Article generation completed")
        return True
    except Exception as e:
        log(f"Article generation failed: {e}")
        log(traceback.format_exc())
        return False


def _count_runs(phase):
    """Count successful and errored runs across all combos for a phase."""
    n_ok = 0
    n_err = 0
    n_combos_done = 0
    phase_dir = PROJECT_ROOT / "results" / phase
    if not phase_dir.exists():
        return 0, 0, 0
    for combo_dir in phase_dir.iterdir():
        if not combo_dir.is_dir():
            continue
        ckpt = combo_dir / "checkpoint.json"
        if ckpt.exists():
            with open(ckpt) as f:
                c = json.load(f)
            n_ok += len(c.get("completed_indices", []))
            n_err += len(c.get("error_indices", []))
            if c.get("completed_indices"):
                n_combos_done += 1
    return n_ok, n_err, n_combos_done


def write_summary(t_start, morris_completed, sobol_completed,
                  total_combos=60):
    """Write a human-readable summary of the weekend run."""
    elapsed = time.time() - t_start
    summary_path = PROJECT_ROOT / "results" / "RUN_SUMMARY.txt"

    morris_ok, morris_err, _ = _count_runs("morris")
    sobol_ok, sobol_err, _ = _count_runs("sobol")

    def err_rate(ok, err):
        total = ok + err
        return f"{err/total*100:.1f}%" if total > 0 else "N/A"

    lines = [
        "UWG GSA Pipeline - Weekend Run Summary",
        "=" * 60,
        f"Start:    {datetime.fromtimestamp(t_start).isoformat()}",
        f"End:      {datetime.now().isoformat()}",
        f"Duration: {elapsed/3600:.2f} hours",
        "",
        "Morris screening:",
        f"  Combinations:  {morris_completed}/{total_combos} completed",
        f"  Total runs:    {morris_ok} successful, {morris_err} errors",
        f"  Error rate:    {err_rate(morris_ok, morris_err)}",
        "",
        "Sobol analysis:",
        f"  Combinations:  {sobol_completed} completed",
        f"  Total runs:    {sobol_ok} successful, {sobol_err} errors",
        f"  Error rate:    {err_rate(sobol_ok, sobol_err)}",
        "",
        "Outputs:",
        f"  Morris results:  results/morris_results.csv",
        f"  Sobol results:   results/sobol_results.csv",
        f"  Per-combo CSVs:  results/{{morris,sobol}}/*/results.csv",
        f"  Figures:         results/figures/*.png",
        f"  Morris rankings: results/morris/morris_rankings.csv",
        f"  Top parameters:  results/morris/top_parameters.json",
        f"  Sobol indices:   results/sobol/sobol_indices.csv",
        f"  Manuscript:      manuscript/article2.tex",
        f"  PDF (if built):  manuscript/article2.pdf",
        "",
        "Next steps:",
        "  1. Review manuscript/article2.tex and edit as needed",
        "  2. Compile: cd manuscript && pdflatex article2.tex",
        "  3. If not all combos completed, re-run: python run_weekend.py",
        "     (resumes from checkpoints automatically)",
    ]

    summary_path.write_text("\n".join(lines), encoding="utf-8")
    log("")
    log("=" * 70)
    for line in lines:
        log(line, also_stdout=True)
    log("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Weekend unattended orchestrator for UWG GSA pipeline"
    )
    parser.add_argument("--budget-hours", type=float, default=130.0,
                        help="Total runtime budget in hours (default: 130 "
                             "= ~5.5 days; covers a 5-6 day window)")
    parser.add_argument("--morris-reserve-hours", type=float, default=35.0,
                        help="Hours reserved AFTER Morris for Sobol+analysis"
                             "+article (default: 35)")
    parser.add_argument("--analysis-reserve-hours", type=float, default=4.0,
                        help="Hours reserved AFTER Sobol for analysis+article"
                             " (default: 4)")
    parser.add_argument("--cores", type=int, default=None,
                        help="CPU cores (default: os.cpu_count() - 2)")
    parser.add_argument("--morris-r", type=int, default=20,
                        help="Morris trajectories r (default: 20)")
    parser.add_argument("--sobol-n", type=int, default=256,
                        help="Sobol base sample size N (default: 256). "
                             "Total Sobol runs/combo = N*(2k+2) with k=10")
    parser.add_argument("--skip-pretest", action="store_true",
                        help="Skip smoke test")
    parser.add_argument("--skip-sobol", action="store_true",
                        help="Skip Sobol phase entirely")
    parser.add_argument("--skip-article", action="store_true",
                        help="Skip article generation")

    args = parser.parse_args()

    n_cores = args.cores or max(1, (os.cpu_count() or 4) - 2)
    budget_sec = args.budget_hours * 3600

    t_start = time.time()
    log("")
    log("#" * 70)
    log("# UWG GSA WEEKEND RUN STARTED")
    log(f"# Budget: {args.budget_hours}h  Cores: {n_cores}  "
        f"Morris r={args.morris_r}  Sobol N={args.sobol_n}")
    log("#" * 70)

    # Pre-flight
    if not preflight_check(skip_smoke_test=args.skip_pretest):
        log("PRE-FLIGHT FAILED - aborting")
        sys.exit(1)

    morris_completed = 0
    sobol_completed = 0

    # ============= MORRIS PHASE =============
    try:
        morris_completed = run_morris_phase(
            morris_r=args.morris_r,
            n_cores=n_cores,
            budget_sec=budget_sec,
            t_start=t_start,
            reserve_hours=args.morris_reserve_hours,
        )
    except KeyboardInterrupt:
        log("MORRIS PHASE INTERRUPTED - continuing to analysis")
    except Exception as e:
        log(f"MORRIS PHASE FAILED: {e}")
        log(traceback.format_exc())

    # ============= MORRIS ANALYSIS =============
    run_morris_analysis_phase()

    # ============= SOBOL PHASE =============
    if not args.skip_sobol:
        try:
            sobol_completed = run_sobol_phase(
                sobol_n=args.sobol_n,
                n_cores=n_cores,
                t_start=t_start,
                budget_sec=budget_sec,
                analysis_reserve_hours=args.analysis_reserve_hours,
            )
        except KeyboardInterrupt:
            log("SOBOL PHASE INTERRUPTED - continuing to article")
        except Exception as e:
            log(f"SOBOL PHASE FAILED: {e}")
            log(traceback.format_exc())
    else:
        log("\nSobol phase skipped (--skip-sobol)")

    # ============= ARTICLE GENERATION =============
    if not args.skip_article:
        run_article_phase()

    # ============= SUMMARY =============
    write_summary(t_start, morris_completed, sobol_completed)


if __name__ == "__main__":
    main()
