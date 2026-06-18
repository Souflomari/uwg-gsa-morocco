# UWG Global Sensitivity Analysis Pipeline

**Article 2**: Global Sensitivity Analysis of Urban Heat Island Parameters for Moroccan Cities

## Overview

Two-phase GSA pipeline using the Urban Weather Generator (UWG):
1. **Morris Screening** (r=20, k=15) → 320 runs/combination × 60 combinations = 19,200 runs
2. **Sobol Indices** (N=1024, k=10) → 22,528 runs/combination × 4-6 selected triplets

**Cities**: Casablanca, Tangier, Fès, Marrakech, Agadir
**Archetypes**: Dense medina (LCZ3), Modern residential (LCZ6), Commercial (LCZ2), Suburban villa (LCZ8)
**Scenarios**: Baseline TMYx, SSP2-4.5/2050, SSP5-8.5/2070

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Dry-run: validate pipeline with ~48 runs
python batch_runner.py --phase morris --city Casablanca --dry-run

# Full Morris screening (all 60 combinations)
python batch_runner.py --phase morris --full

# Check progress
python monitor.py --status

# Analyze Morris results → identify top 10 parameters
python analysis.py --phase morris

# Sobol analysis on selected combinations
python batch_runner.py --phase sobol --city Marrakech --archetype Dense_medina_LCZ3 --scenario ssp585_2070

# Analyze Sobol results
python analysis.py --phase sobol

# Full summary
python analysis.py --summary
```

## 15 GSA Parameters

| Parameter | Range | Group |
|-----------|-------|-------|
| bldheight | 6–30 m | Geometry |
| blddensity | 0.15–0.70 | Geometry |
| vertohor | 0.3–2.5 | Geometry |
| treecover | 0–0.30 | Vegetation |
| grasscover | 0–0.25 | Vegetation |
| treelat | 0.4–0.9 | Vegetation |
| vegroof | 0–0.50 | Vegetation |
| vegalbedo | 0.15–0.35 | Vegetation |
| sensAnthropHeat | 4–50 W/m² | Traffic |
| albwall | 0.15–0.60 | Materials |
| albroof | 0.15–0.70 | Materials |
| albroad | 0.08–0.50 | Materials |
| shgc | 0.25–0.80 | Building energy |
| fracheatcanyon | 0.3–0.9 | Building energy |
| uvalue_wall | 0.5–3.5 W/m²K | Building energy |

## Output Metrics

- **UTCI_stress_hours**: Hours with UTCI > 32°C (primary)
- **dT_mean**: Annual mean UHI intensity (urban − rural)
- **dT_night**: Nighttime UHI intensity (22:00–06:00)
- **CDD26_urban**: Cooling Degree Days (base 26°C) from urban EPW

## Vacation-Proof Features

- Incremental CSV append (no data loss on crash)
- Per-run try/except with errors.csv logging
- Checkpoint/resume from any interruption
- `monitor.py` with email alerts if stalled > 6 hours

## Monitoring

```bash
# One-shot check
python monitor.py --watch

# Continuous (every 5 min)
python monitor.py --watch --loop --interval 300

# Setup cron
python monitor.py --setup-cron
```

Email alerts require environment variables:
```bash
export SMTP_HOST=smtp.gmail.com
export SMTP_PORT=587
export SMTP_USER=your@email.com
export SMTP_PASS=app_password
export ALERT_EMAIL=your@email.com
```

## Project Structure

```
uwg_gsa_pipeline/
├── config/
│   ├── cities_epws/          # 15 EPW files (5 cities × 3 scenarios)
│   ├── archetypes.json       # 4 LCZ archetype configurations
│   ├── params_bounds.json    # 15 parameter ranges
│   └── gcm_selection.json    # Per-city ensemble-median GCM mapping
├── src/
│   ├── uwg_runner.py         # Single UWG simulation engine
│   ├── morris_sampler.py     # Morris screening (SALib wrapper)
│   ├── sobol_sampler.py      # Sobol analysis (SALib wrapper)
│   ├── utci_analyzer.py      # UTCI + secondary metrics
│   └── parallel_batch.py     # Multiprocessing + checkpointing
├── batch_runner.py           # CLI master launcher
├── monitor.py                # Stall detection + email alerts
├── analysis.py               # Post-processing + figures
├── requirements.txt
└── results/
    ├── morris/               # Per-combination results
    ├── sobol/
    ├── figures/              # Publication-quality plots
    ├── morris_results.csv    # Merged Morris results
    └── sobol_results.csv     # Merged Sobol results
```
