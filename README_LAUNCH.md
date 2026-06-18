# Unattended Launch Guide — UWG GSA Pipeline

**Goal**: Launch once. Come back 5-6 days later to a completed Morris screening, Sobol indices on the most informative combinations, and a fully-written LaTeX manuscript.

**Default budget**: 130 hours (~5.5 days). The pipeline self-paces:
- Morris screening of all 60 combinations (~95h)
- Sobol analysis on auto-selected high-priority combinations (~30h)
- Analysis + figures + LaTeX article (~4h)

---

## 1. Transfer to target PC

Copy the entire `uwg_gsa_pipeline/` directory to the target Windows machine. Destination path is not important (scripts use relative paths), but a short path like `C:\uwg_gsa\` avoids potential Windows path-length issues.

Included in the transfer:
- `config/` — 15 EPW files (~24 MB), parameter configs
- `src/` — Python modules
- `manuscript/templates/` — LaTeX templates
- All `.py` scripts
- `requirements.txt`

---

## 2. Environment setup (target PC)

Open a terminal in the `uwg_gsa_pipeline/` directory:

```cmd
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify Python >= 3.9 and that all packages installed:

```cmd
python -c "import uwg, SALib, ladybug.epw, ladybug_comfort.utci, numpy, pandas, matplotlib; print('all OK')"
```

---

## 3. Disable sleep, hibernation, and screensaver

**Critical**: the pipeline will run for up to 90 hours. Windows must stay awake.

As an administrator:

```cmd
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /change monitor-timeout-ac 0
powercfg /hibernate off
```

Also:
- **Windows Update**: Settings → Update & Security → Advanced options → Active hours → set active hours to cover the full weekend to postpone automatic restarts
- **Screen lock**: Settings → Accounts → Sign-in options → disable screen lock while away
- Plug in the AC adapter (if laptop)

---

## 4. (Optional) Configure email alerts for stalls

If you want to be notified if the pipeline stalls:

```cmd
set SMTP_HOST=smtp.gmail.com
set SMTP_PORT=587
set SMTP_USER=you@gmail.com
set SMTP_PASS=your_app_password
set ALERT_EMAIL=you@gmail.com
```

(Gmail requires an app password, not your regular password.)

---

## 5. Pre-flight smoke test

Before launching the full weekend run, verify the pipeline works with a 1-hour smoke test:

```cmd
python run_weekend.py --budget-hours 1 --morris-r 3 --skip-article
```

This processes ~3 combinations at r=3 (48 runs each) in about 1 hour. Confirm:
- `results/RUN_SUMMARY.txt` exists
- `results/morris/` contains 3 subdirectories with `results.csv` files
- No `FAIL` messages in `results/weekend_run.log`

After the smoke test, clean up:

```cmd
rmdir /S /Q results\morris
rmdir /S /Q results\figures
del results\weekend_run.log
del results\RUN_SUMMARY.txt
```

---

## 6. Launch the full unattended run

In the `uwg_gsa_pipeline/` directory:

```cmd
python run_weekend.py
```

Expected behaviour with default 130-hour budget:
- Pre-flight checks (~1 min)
- Smoke test (~2 min)
- Morris screening of 60 combinations (~95 h, can stop early if running long)
- Morris analysis + figures + top-10 parameter selection (~5 min)
- Sobol analysis on auto-selected combinations (~14 h per combo at N=256; typically 1-2 combos fit)
- Sobol analysis + tornado figures (~2 min)
- LaTeX article generation, including Sobol section if available (~2 min)
- Summary written to `results/RUN_SUMMARY.txt`

All progress is streamed to the terminal **and** logged to `results/weekend_run.log`.

### Useful overrides

```cmd
# Wider time budget (e.g. 6 full days)
python run_weekend.py --budget-hours 144

# Tighter timeline (e.g. 90h weekend) — fewer or no Sobol combos
python run_weekend.py --budget-hours 90

# Skip Sobol entirely if you only want Morris quickly
python run_weekend.py --skip-sobol

# Reduced Morris trajectories for safety margin
python run_weekend.py --morris-r 15

# Reduced Sobol N for faster Sobol with noisier indices
python run_weekend.py --sobol-n 128

# Limit cores
python run_weekend.py --cores 4
```

The orchestrator allocates time as follows:
1. Morris phase runs until `budget - 35h` remain (default reserves 35h for Sobol+analysis+article)
2. After Morris, the time-budgeted Sobol phase computes how many Sobol combos fit, then auto-selects them based on UTCI sensitivity spread
3. Final 4h reserved for analysis + article generation

Reducing `morris-r` from 20 to 15 cuts Morris runtime by ~25% at a modest loss of statistical resolution (still above the Campolongo et al. 2007 recommended minimum of r=10).

---

## 7. Remote monitoring (optional)

From another terminal (e.g.\ via Remote Desktop, SSH, or on-site):

```cmd
python monitor.py --status
```

This prints a progress table. You can also view `results/weekend_run.log` in a text editor — it updates live.

---

## 8. End-of-run checklist

When you return:

1. **Open `results/RUN_SUMMARY.txt`** — top-level statistics for both Morris and Sobol phases
2. **Check `results/weekend_run.log`** — scan for any `FAIL` or `WARNING` entries
3. **Open `manuscript/article2.tex`** — the auto-generated LaTeX manuscript (incorporates Sobol findings if completed)
4. **If `manuscript/article2.pdf` exists**, LaTeX compilation succeeded; otherwise compile manually:
   ```cmd
   cd manuscript
   pdflatex article2.tex
   bibtex article2
   pdflatex article2.tex
   pdflatex article2.tex
   ```
5. **Review figures** in `results/figures/` (Morris scatter+heatmap and Sobol tornado) and `manuscript/figures/`
6. **Review rankings**:
   - `results/morris/morris_rankings.csv` — per-combination Morris μ\*, σ
   - `results/morris/top_parameters.json` — top-10 parameters used as Sobol input
   - `results/sobol/sobol_indices.csv` — first-order and total-order Sobol indices

---

## 9. If the run was interrupted

The pipeline checkpoints every 10 runs. To resume:

```cmd
python run_weekend.py
```

It automatically detects existing checkpoints and continues from where it stopped. No data is lost.

If only some of the 60 combinations completed, the analysis and article generator handle partial data gracefully — a note is added to the manuscript indicating the completion fraction.

---

## 10. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `PRE-FLIGHT FAILED` at package check | Missing dependency | `pip install -r requirements.txt` |
| `PRE-FLIGHT FAILED` at EPW check | EPW files not in `config/cities_epws/` | Re-copy config directory |
| Smoke test fails with `TEMP_COEF_CONFLICT` | UWG numerical divergence on first run (rare) | Re-run; built-in dtsim fallback usually resolves |
| Many errors in `results/morris/*/errors.csv` | Unusually bad parameter combination | Expected; errors <10% of total are normal |
| PDF not generated | `pdflatex` not in PATH | Install MiKTeX or TeX Live |
| Windows restarted mid-run | Auto-update | Relaunch with same command; resumes automatically |

---

## Summary: one-line launch

If everything is set up correctly (dependencies installed, EPW files present, sleep disabled):

```cmd
python run_weekend.py
```

That's it. Come back Monday.
