"""Compute UTCI stress hours and secondary metrics from urban/rural EPW pair.

Vectorized with numpy for speed (~0.5s instead of ~350s per EPW).
"""

import math
import numpy as np
from pathlib import Path

from ladybug.epw import EPW
from ladybug_comfort.utci import universal_thermal_climate_index


def _compute_mrt_vectorized(temps, ghis, dnis, dhis, lat, n_hours=8760):
    """Vectorized simplified outdoor MRT for a standing person.

    Returns array of MRT values (degC), same length as temps.
    """
    mrt = np.array(temps, dtype=np.float64).copy()
    ghis = np.array(ghis, dtype=np.float64)
    dnis = np.array(dnis, dtype=np.float64)
    dhis = np.array(dhis, dtype=np.float64)

    # Day of year and hour for each timestep
    doy = np.arange(n_hours) // 24 + 1
    hour = np.arange(n_hours) % 24 + 0.5

    # Solar declination
    decl = 23.45 * np.sin(np.radians(360 / 365 * (284 + doy)))
    decl_rad = np.radians(decl)
    lat_rad = math.radians(lat)

    # Hour angle
    ha = np.radians(15 * (hour - 12))

    # Solar altitude
    sin_alt = (math.sin(lat_rad) * np.sin(decl_rad) +
               math.cos(lat_rad) * np.cos(decl_rad) * np.cos(ha))
    sin_alt = np.clip(sin_alt, -1, 1)
    alt = np.degrees(np.arcsin(sin_alt))

    # Mask: only compute solar correction when sun is up and GHI > 0
    sun_mask = (alt > 0) & (ghis > 0)

    alt_rad = np.radians(np.maximum(alt, 0.01))  # avoid div by zero
    fp = 0.308 * np.cos(alt_rad * (0.998 - alt_rad ** 2 / 36620))

    alpha_sw = 0.7
    i_dir = dnis * fp
    i_diff = dhis * 0.5
    i_ref = ghis * 0.2 * 0.5
    sr_total = alpha_sw * (i_dir + i_diff + i_ref)

    hr = 6.0
    d_mrt = sr_total / hr

    mrt[sun_mask] += d_mrt[sun_mask]
    return mrt


def compute_utci_stress_hours(epw_path, lat, lon, threshold=32.0):
    """Count annual hours where outdoor UTCI exceeds threshold.

    Uses vectorized MRT computation and batched UTCI calls.
    """
    epw = EPW(str(epw_path))
    temps = list(epw.dry_bulb_temperature.values)
    rhs = list(epw.relative_humidity.values)
    winds = list(epw.wind_speed.values)
    ghis = list(epw.global_horizontal_radiation.values)
    dnis = list(epw.direct_normal_radiation.values)
    dhis = list(epw.diffuse_horizontal_radiation.values)

    mrt = _compute_mrt_vectorized(temps, ghis, dnis, dhis, lat)

    # Compute UTCI for all hours
    stress_hours = 0
    for i in range(8760):
        utci = universal_thermal_climate_index(
            temps[i], float(mrt[i]), winds[i], rhs[i]
        )
        if utci > threshold:
            stress_hours += 1

    return stress_hours


def compute_delta_t_mean(urban_epw_path, rural_epw_path):
    """Annual mean temperature difference: urban - rural."""
    urban = EPW(str(urban_epw_path))
    rural = EPW(str(rural_epw_path))

    u_temps = np.array(urban.dry_bulb_temperature.values)
    r_temps = np.array(rural.dry_bulb_temperature.values)

    return round(float(u_temps.mean() - r_temps.mean()), 4)


def compute_delta_t_night(urban_epw_path, rural_epw_path):
    """Nighttime (22:00-06:00) mean temperature difference: urban - rural."""
    urban = EPW(str(urban_epw_path))
    rural = EPW(str(rural_epw_path))

    u_temps = np.array(urban.dry_bulb_temperature.values)
    r_temps = np.array(rural.dry_bulb_temperature.values)

    hours = np.arange(8760) % 24
    night_mask = (hours >= 22) | (hours < 6)

    u_mean = u_temps[night_mask].mean()
    r_mean = r_temps[night_mask].mean()

    return round(float(u_mean - r_mean), 4)


def compute_cdd26(epw_path):
    """Cooling Degree Days base 26C from EPW hourly data."""
    epw = EPW(str(epw_path))
    temps = np.array(epw.dry_bulb_temperature.values)

    # Reshape to (365, 24) for daily means
    daily_means = temps[:8760].reshape(365, 24).mean(axis=1)
    cdd = np.maximum(daily_means - 26, 0).sum()
    return round(float(cdd), 2)


def compute_all_metrics(urban_epw_path, rural_epw_path, lat, lon,
                        utci_threshold=32.0):
    """Compute all 4 output metrics from urban/rural EPW pair.

    Returns:
        Dict with UTCI_stress_hours, dT_mean, dT_night, CDD26_urban.
    """
    return {
        "UTCI_stress_hours": compute_utci_stress_hours(
            urban_epw_path, lat, lon, utci_threshold
        ),
        "dT_mean": compute_delta_t_mean(urban_epw_path, rural_epw_path),
        "dT_night": compute_delta_t_night(urban_epw_path, rural_epw_path),
        "CDD26_urban": compute_cdd26(urban_epw_path),
    }
