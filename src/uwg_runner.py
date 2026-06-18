"""Single UWG simulation engine with full 15-parameter override and error handling."""

import os
import time
import tempfile
import traceback
from pathlib import Path

from uwg import UWG


# Verified UWG property names (uwg 5.8.13)
# Direct properties: bldheight, blddensity, vertohor, treecover, grasscover,
#   lattree, sensanth, albroad, albveg, h_mix, albwall, albroof, vegroof, shgc
# Post-generate BEM: wall.layerThermalCond for U-value, building.canyon_fraction

PARAM_NAMES = [
    "bldheight", "blddensity", "vertohor", "treecover", "grasscover",
    "treelat", "vegroof", "vegalbedo", "sensAnthropHeat",
    "albwall", "albroof", "albroad", "shgc", "fracheatcanyon", "uvalue_wall"
]


def enforce_density_constraint(params):
    """Ensure blddensity + treecover + grasscover <= 1.0.

    Reduces grasscover first, then treecover if needed.
    Returns modified copy with all values as native Python floats
    (critical: UWG uses `is not True` checks that fail with numpy booleans).
    """
    p = {k: float(v) for k, v in params.items()}
    total = p["blddensity"] + p["treecover"] + p["grasscover"]
    if total > 1.0:
        excess = total - 1.0
        # Reduce grasscover first
        reduction = min(excess, p["grasscover"])
        p["grasscover"] -= reduction
        excess -= reduction
        # Then treecover
        if excess > 0:
            reduction = min(excess, p["treecover"])
            p["treecover"] -= reduction
    return p


def _create_model(params, archetype_config, zone, epw_path):
    """Create a fully-configured UWG model using from_param_args.

    Uses the official API which initializes all required internal attributes
    (h_ubl1, h_ubl2, h_ref, h_temp, h_wind, etc.).
    """
    model = UWG.from_param_args(
        # --- GSA parameters (15 varied) ---
        bldheight=params["bldheight"],
        blddensity=params["blddensity"],
        vertohor=params["vertohor"],
        treecover=params["treecover"],
        grasscover=params["grasscover"],
        lattree=params["treelat"],
        albveg=params["vegalbedo"],
        sensanth=params["sensAnthropHeat"],
        albroad=params["albroad"],
        h_mix=params["fracheatcanyon"],
        # --- Zone and archetype ---
        zone=zone,
        bld=archetype_config["bld"],
        charlength=archetype_config["charlength"],
        # --- Simulation period: full year ---
        month=1,
        day=1,
        nday=365,
        dtsim=150,
        dtweather=3600,
        # --- EPW paths ---
        epw_path=str(epw_path),
        # --- Defaults from Bueno et al. (kept fixed) ---
        autosize=False,
        sensocc=100,
        latfocc=0.3,
        radfocc=0.2,
        radfequip=0.5,
        radflight=0.7,
        droad=0.5,
        kroad=1,
        croad=1600000,
        rurvegcover=0.9,
        vegstart=3,
        vegend=11,
        latgrss=0.4,
        h_ubl1=1000,
        h_ubl2=80,
        h_ref=150,
        h_temp=2,
        h_wind=10,
        c_circ=1.2,
        c_exch=1,
        maxday=150,
        maxnight=20,
        windmin=1,
        h_obs=0.1,
    )

    # Set optional GSA parameters that from_param_args doesn't accept
    model.flr_h = archetype_config.get("flr_h", 3.0)

    # These are in OPTIONAL_PARAMETER_SET, set after construction
    model.albwall = params["albwall"]
    model.albroof = params["albroof"]
    model.vegroof = params["vegroof"]
    model.shgc = params["shgc"]

    return model


def _set_wall_uvalue(model, target_u):
    """Modify wall thermal conductivities to achieve target U-value.

    After generate(), each BEM has a wall Element with layer_thickness_lst
    and layerThermalCond. We scale all layer conductivities to hit target_u.
    """
    for bem in model.BEM:
        wall = bem.wall
        thicknesses = wall.layer_thickness_lst
        conductivities = wall.layerThermalCond

        if not thicknesses or not conductivities:
            continue

        # Current R-value (m2K/W) from conduction only
        r_current = sum(t / k for t, k in zip(thicknesses, conductivities))
        if r_current <= 0:
            continue

        r_target = 1.0 / target_u

        # Scale factor: increase conductivity to decrease R (and vice versa)
        scale = r_current / r_target
        wall.layerThermalCond = [k * scale for k in conductivities]


def _run_uwg_sim(params, archetype_config, zone, epw_path, run_id,
                  new_epw_dir, dtsim):
    """Internal: run one UWG sim at a specific dtsim. Raises on failure."""
    import io
    import contextlib

    model = _create_model(params, archetype_config, zone, epw_path)
    model.dtsim = dtsim

    epw_name = f"urban_run_{run_id}.epw"
    model._new_epw_dir = str(new_epw_dir)
    model._new_epw_name = epw_name

    with contextlib.redirect_stdout(io.StringIO()):
        model.generate()
        _set_wall_uvalue(model, params["uvalue_wall"])
        model.simulate()
        model.write_epw()

    return os.path.join(new_epw_dir, epw_name)


def run_single(run_id, param_values, epw_path, archetype_config, zone,
               new_epw_dir=None):
    """Execute a single UWG simulation and return results dict.

    Tries dtsim=300 first (fast). On numerical failure, retries with
    dtsim=150 (slower but more stable for extreme parameter combinations).

    Args:
        run_id: Integer run identifier.
        param_values: Dict of 15 GSA parameter values.
        epw_path: Path to input EPW file.
        archetype_config: Dict from archetypes.json for this archetype.
        zone: ASHRAE climate zone string (e.g., '3C').
        new_epw_dir: Directory for urban EPW output. Uses tempdir if None.

    Returns:
        Dict with keys: run_id, status, urban_epw_path, runtime_seconds,
        and either metric values or error info.
    """
    t0 = time.time()
    use_tempdir = new_epw_dir is None

    try:
        params = enforce_density_constraint(param_values)

        if use_tempdir:
            tmp_dir = tempfile.mkdtemp(prefix="uwg_")
            new_epw_dir = tmp_dir
        else:
            tmp_dir = None
            os.makedirs(new_epw_dir, exist_ok=True)

        # Try fast timestep first, fall back to smaller if unstable
        try:
            urban_epw_path = _run_uwg_sim(
                params, archetype_config, zone, epw_path,
                run_id, new_epw_dir, dtsim=300
            )
        except Exception:
            urban_epw_path = _run_uwg_sim(
                params, archetype_config, zone, epw_path,
                run_id, new_epw_dir, dtsim=150
            )

        runtime = time.time() - t0

        return {
            "run_id": run_id,
            "status": "ok",
            "urban_epw_path": urban_epw_path,
            "rural_epw_path": str(epw_path),
            "runtime_seconds": round(runtime, 2),
            "_tmp_dir": tmp_dir,
        }

    except Exception as e:
        runtime = time.time() - t0
        return {
            "run_id": run_id,
            "status": "error",
            "error_type": type(e).__name__,
            "error_msg": str(e)[:500],
            "traceback": traceback.format_exc()[-1000:],
            "runtime_seconds": round(runtime, 2),
            "_tmp_dir": None,
        }


def cleanup_temp(result):
    """Remove temporary directory created by run_single."""
    tmp_dir = result.get("_tmp_dir")
    if tmp_dir and os.path.isdir(tmp_dir):
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
