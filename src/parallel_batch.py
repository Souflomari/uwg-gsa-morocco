"""Multiprocessing batch runner with incremental CSV checkpointing."""

import csv
import json
import os
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

from src.uwg_runner import run_single, cleanup_temp, PARAM_NAMES
from src.utci_analyzer import compute_all_metrics


METRIC_COLS = ["UTCI_stress_hours", "dT_mean", "dT_night", "CDD26_urban"]

RESULT_COLUMNS = (
    ["run_id", "city", "archetype", "scenario"]
    + PARAM_NAMES
    + METRIC_COLS
    + ["runtime_seconds", "status"]
)


def _worker(args):
    """Worker function for multiprocessing Pool.

    Runs one UWG simulation and computes metrics.
    """
    (run_id, param_values, epw_path, rural_epw_path,
     archetype_config, zone, lat, lon) = args

    result = run_single(
        run_id=run_id,
        param_values=param_values,
        epw_path=epw_path,
        archetype_config=archetype_config,
        zone=zone,
    )

    if result["status"] == "ok":
        try:
            metrics = compute_all_metrics(
                urban_epw_path=result["urban_epw_path"],
                rural_epw_path=rural_epw_path,
                lat=lat,
                lon=lon,
            )
            result.update(metrics)
        except Exception as e:
            result["status"] = "error"
            result["error_type"] = "MetricError"
            result["error_msg"] = str(e)[:500]

    # Clean up temp EPW
    cleanup_temp(result)

    return result


def _load_checkpoint(checkpoint_path):
    """Load checkpoint or return empty state."""
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            return json.load(f)
    return {
        "completed_indices": [],
        "error_indices": [],
        "started_at": datetime.now().isoformat(),
        "last_updated": None,
        "total_runs": 0,
    }


def _save_checkpoint(checkpoint_path, ckpt):
    """Atomically save checkpoint JSON."""
    import time as _time
    ckpt["last_updated"] = datetime.now().isoformat()
    tmp = str(checkpoint_path) + ".tmp"
    for attempt in range(5):
        try:
            with open(tmp, "w") as f:
                json.dump(ckpt, f, indent=2)
            os.replace(tmp, str(checkpoint_path))
            return
        except PermissionError:
            if attempt == 4:
                raise
            _time.sleep(0.5 * (attempt + 1))


def _append_result_csv(csv_path, row_dict):
    """Append one result row to CSV. Write header if file is new."""
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row_dict.get(k, "") for k in RESULT_COLUMNS})


def _append_error_csv(error_path, run_id, error_type, error_msg, params):
    """Append one error row to the errors CSV."""
    write_header = not error_path.exists()
    with open(error_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["run_id", "timestamp", "error_type", "error_msg",
                             "param_values"])
        writer.writerow([
            run_id,
            datetime.now().isoformat(),
            error_type,
            error_msg,
            json.dumps(params) if isinstance(params, dict) else str(params),
        ])


def run_batch(
    samples,
    param_names,
    city,
    archetype_name,
    scenario,
    epw_path,
    rural_epw_path,
    archetype_config,
    zone,
    lat,
    lon,
    results_dir,
    n_cores=6,
    checkpoint_every=10,
):
    """Run a batch of UWG simulations with checkpointing.

    Args:
        samples: ndarray of shape (n_runs, n_params), from SALib sampler.
        param_names: List of parameter names matching sample columns.
        city: City name string.
        archetype_name: Archetype key string.
        scenario: Scenario string (baseline, ssp245_2050, ssp585_2070).
        epw_path: Path to input EPW file.
        rural_epw_path: Path to rural EPW (same as epw_path for baseline).
        archetype_config: Archetype dict from archetypes.json.
        zone: ASHRAE zone string.
        lat, lon: Site coordinates.
        results_dir: Path to combination results directory.
        n_cores: Number of parallel processes.
        checkpoint_every: Save checkpoint every N completions.

    Returns:
        Dict with summary stats: total, completed, errors, runtime.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "results.csv"
    error_path = results_dir / "errors.csv"
    checkpoint_path = results_dir / "checkpoint.json"

    # Load or create checkpoint
    ckpt = _load_checkpoint(checkpoint_path)
    done_set = set(ckpt["completed_indices"] + ckpt["error_indices"])
    ckpt["total_runs"] = len(samples)

    # Determine remaining runs
    remaining = [i for i in range(len(samples)) if i not in done_set]

    if not remaining:
        print(f"  All {len(samples)} runs already completed.")
        return {
            "total": len(samples),
            "completed": len(ckpt["completed_indices"]),
            "errors": len(ckpt["error_indices"]),
            "elapsed_seconds": 0.0,
        }

    print(f"  Running {len(remaining)}/{len(samples)} "
          f"({len(done_set)} already done)")

    # Build task list
    tasks = []
    for idx in remaining:
        param_dict = dict(zip(param_names, samples[idx]))
        tasks.append((
            idx, param_dict, str(epw_path), str(rural_epw_path),
            archetype_config, zone, lat, lon,
        ))

    t_batch_start = time.time()
    completed_count = 0

    with Pool(processes=n_cores) as pool:
        for result in pool.imap_unordered(_worker, tasks, chunksize=1):
            rid = result["run_id"]
            param_dict = dict(zip(param_names, samples[rid]))

            if result["status"] == "ok":
                # Build CSV row
                row = {
                    "run_id": rid,
                    "city": city,
                    "archetype": archetype_name,
                    "scenario": scenario,
                    "runtime_seconds": result.get("runtime_seconds", ""),
                    "status": "ok",
                }
                for pn in PARAM_NAMES:
                    row[pn] = round(param_dict.get(pn, 0), 6)
                for mc in METRIC_COLS:
                    row[mc] = result.get(mc, "")
                _append_result_csv(csv_path, row)
                ckpt["completed_indices"].append(rid)
            else:
                _append_error_csv(
                    error_path, rid,
                    result.get("error_type", "Unknown"),
                    result.get("error_msg", ""),
                    param_dict,
                )
                ckpt["error_indices"].append(rid)

            completed_count += 1
            if completed_count % checkpoint_every == 0:
                _save_checkpoint(checkpoint_path, ckpt)
                elapsed = time.time() - t_batch_start
                rate = completed_count / elapsed * 60
                print(f"    [{completed_count}/{len(remaining)}] "
                      f"{rate:.1f} runs/min")

    # Final checkpoint
    _save_checkpoint(checkpoint_path, ckpt)

    elapsed = time.time() - t_batch_start
    n_ok = len(ckpt["completed_indices"])
    n_err = len(ckpt["error_indices"])
    error_rate = n_err / (n_ok + n_err) if (n_ok + n_err) > 0 else 0

    print(f"  Batch complete: {n_ok} ok, {n_err} errors "
          f"({error_rate:.1%}), {elapsed:.0f}s")

    if error_rate > 0.10:
        warn_path = results_dir / "WARNING_HIGH_ERROR_RATE.txt"
        with open(warn_path, "w") as f:
            f.write(f"Error rate: {error_rate:.1%} ({n_err}/{n_ok + n_err})\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        print(f"  WARNING: Error rate {error_rate:.1%} exceeds 10% threshold")

    return {
        "total": len(samples),
        "completed": n_ok,
        "errors": n_err,
        "elapsed_seconds": round(elapsed, 1),
    }
