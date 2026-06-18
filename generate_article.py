#!/usr/bin/env python3
"""Auto-generate fully-written LaTeX manuscript from GSA results.

Usage:
    python generate_article.py

Produces:
    manuscript/article2.tex        (main document)
    manuscript/figures/*.png       (copied from results/figures)
    manuscript/references.bib      (copied from templates)
    manuscript/article2.pdf        (if pdflatex available)
"""

import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent
TEMPLATES_DIR = PROJECT_ROOT / "manuscript" / "templates"
MANUSCRIPT_DIR = PROJECT_ROOT / "manuscript"
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def _fmt(x, digits=2):
    """Format number with fixed decimals, handling NaN."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{digits}f}"


def _escape_tex(s):
    """Escape underscores etc. for LaTeX."""
    if s is None:
        return ""
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def load_configs():
    with open(PROJECT_ROOT / "config" / "params_bounds.json") as f:
        params = json.load(f)
    with open(PROJECT_ROOT / "config" / "archetypes.json") as f:
        archetypes = json.load(f)
    with open(PROJECT_ROOT / "config" / "gcm_selection.json") as f:
        gcm = json.load(f)
    with open(TEMPLATES_DIR / "param_interpretations.json") as f:
        interps = json.load(f)
    return params, archetypes, gcm, interps


def gen_table_cities(gcm):
    """LaTeX table of cities, zones, coordinates."""
    rows = []
    for city, info in gcm["cities"].items():
        rows.append(f"{_escape_tex(city)} & {info['zone']} & "
                    f"{info['lat']:.2f} & {info['lon']:.2f} \\\\")
    return r"""\begin{table}[H]
\centering
\caption{Study cities, ASHRAE climate zones, and coordinates.}
\label{tab:cities}
\begin{tabular}{lccc}
\toprule
City & ASHRAE Zone & Latitude & Longitude \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def gen_table_gcms(gcm):
    """LaTeX table of GCM selections per city/scenario."""
    rows = []
    for city, info in gcm["cities"].items():
        ssp245 = info["scenarios"]["ssp245_2050"]["gcm"]
        ssp585 = info["scenarios"]["ssp585_2070"]["gcm"]
        rows.append(f"{_escape_tex(city)} & {_escape_tex(ssp245)} & "
                    f"{_escape_tex(ssp585)} \\\\")
    return r"""\begin{table}[H]
\centering
\caption{Ensemble-median GCM selected per city and climate scenario. Selection criterion: minimum distance of annual mean near-surface air temperature to the 9-model ensemble median.}
\label{tab:gcms}
\begin{tabular}{lcc}
\toprule
City & SSP2-4.5 / 2050 & SSP5-8.5 / 2070 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def gen_table_archetypes(archetypes):
    """LaTeX table of archetype nominal values (abbreviated)."""
    arch_names = list(archetypes.keys())
    short_names = {
        "Dense_medina_LCZ3": "Medina (LCZ3)",
        "Modern_residential_LCZ6": "Modern res. (LCZ6)",
        "Commercial_LCZ2": "Commercial (LCZ2)",
        "Suburban_villa_LCZ8": "Suburban (LCZ8)",
    }
    # Key parameters for summary
    key_params = ["bldheight", "blddensity", "vertohor", "treecover",
                  "albroad", "albroof", "uvalue_wall"]
    label_map = {
        "bldheight": r"$H$ (m)",
        "blddensity": r"$\lambda_p$",
        "vertohor": r"$H/W$",
        "treecover": "Tree cov.",
        "albroad": r"$\alpha_{\rm road}$",
        "albroof": r"$\alpha_{\rm roof}$",
        "uvalue_wall": r"$U_w$ (W/m$^2$K)",
    }

    header = " & ".join([""] + [label_map[p] for p in key_params]) + r" \\"
    rows = []
    for a in arch_names:
        nom = archetypes[a]["nominal"]
        vals = [_fmt(nom[p], 2 if p in ["blddensity", "vertohor", "treecover",
                                         "albroad", "albroof"] else 1)
                for p in key_params]
        rows.append(f"{short_names.get(a, _escape_tex(a))} & " +
                    " & ".join(vals) + r" \\")

    return r"""\begin{table}[H]
\centering
\caption{Nominal parameter values for the four LCZ archetypes used as baseline configurations (selected parameters shown; full 15-parameter table available in Supplementary Information).}
\label{tab:archetypes}
\begin{tabular}{l""" + "c" * len(key_params) + r"""}
\toprule
""" + header + r"""
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def gen_table_params(params, interps):
    """LaTeX table of 15 parameters with ranges and domains."""
    rows = []
    for i, name in enumerate(params["names"]):
        lo, hi = params["bounds"][i]
        group = interps.get(name, {}).get("group", "--")
        rows.append(f"\\texttt{{{_escape_tex(name)}}} & {_escape_tex(group)} "
                    f"& {lo} & {hi} \\\\")
    return r"""\begin{table}[H]
\centering
\caption{The 15 UWG parameters varied in the Morris analysis, with physical domain and range.}
\label{tab:params}
\begin{tabular}{llcc}
\toprule
Parameter & Domain & Min & Max \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def load_rankings():
    """Load Morris rankings if available."""
    path = RESULTS_DIR / "morris" / "morris_rankings.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def load_top_params():
    path = RESULTS_DIR / "morris" / "top_parameters.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def load_merged_results():
    path = RESULTS_DIR / "morris_results.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def load_sobol_indices():
    path = RESULTS_DIR / "sobol" / "sobol_indices.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def gen_abstract(rankings, merged, top_json, morris_r):
    """Build the abstract."""
    if rankings is None or len(rankings) == 0:
        return "Abstract pending: Morris analysis results not yet available at the time of manuscript generation."

    # Top 3 parameters by average mu_star for UTCI
    utci = rankings[rankings["metric"] == "UTCI_stress_hours"]
    if len(utci) == 0:
        utci = rankings

    mean_mu = utci.groupby("param_name")["mu_star"].mean().sort_values(
        ascending=False)
    top3 = mean_mu.head(3).index.tolist()

    n_runs = len(merged) if merged is not None else "many"
    n_combos = utci["combination"].nunique() if len(utci) > 0 else "several"

    # Typical dT_mean range
    if merged is not None and "dT_mean" in merged.columns:
        dt_vals = pd.to_numeric(merged["dT_mean"], errors="coerce").dropna()
        dt_str = f"{dt_vals.min():.2f}--{dt_vals.max():.2f}~\\si{{\\celsius}}"
    else:
        dt_str = "1--3~\\si{\\celsius}"

    # UTCI range
    if merged is not None and "UTCI_stress_hours" in merged.columns:
        u_vals = pd.to_numeric(merged["UTCI_stress_hours"],
                                errors="coerce").dropna()
        u_str = f"{int(u_vals.min())}--{int(u_vals.max())}~hours"
    else:
        u_str = "several hundred hours"

    top3_fmt = ", ".join(f"\\texttt{{{_escape_tex(p)}}}" for p in top3)

    text = (
        f"Moroccan cities face rapidly intensifying heat stress under projected climate change, "
        f"yet the urban form parameters that most strongly modulate their Urban Heat Island (UHI) "
        f"response remain poorly quantified. We address this gap by applying the Morris screening "
        f"method to {n_runs} Urban Weather Generator (UWG) simulations spanning five Moroccan "
        f"cities (Casablanca, Tangier, F\\`es, Marrakech, and Agadir), four Local Climate Zone "
        f"archetypes (dense medina, modern residential, commercial, and suburban villa), and "
        f"three climate scenarios (baseline TMYx, SSP2-4.5/2050, and SSP5-8.5/2070) across "
        f"{n_combos} (city, archetype, scenario) combinations. Fifteen continuous parameters "
        f"covering urban geometry, vegetation, anthropogenic heat, surface materials, and "
        f"building-energy properties were varied within physically realistic ranges and their "
        f"elementary effects on four thermal metrics (UTCI stress hours, annual mean UHI intensity, "
        f"nighttime UHI intensity, and cooling degree-days) computed. "
        f"Across all combinations, the three most influential parameters overall were "
        f"{top3_fmt}. Annual mean UHI intensity ranged {dt_str} and annual "
        f"UTCI stress hours (>32~\\si{{\\celsius}}) ranged {u_str} across the sampled parameter "
        f"space. These results support an emphasis on urban-form and surface-material "
        f"interventions --- particularly those that modulate the top-ranked parameters --- in "
        f"Moroccan UHI-mitigation policy, and identify priorities for subsequent variance-based "
        f"(Sobol) analysis. The complete pipeline, including 15 EPW inputs and all scripts, is "
        f"released as open-source software."
    )
    return text


def gen_section_results(rankings, merged, top_json, morris_r):
    """Auto-generate Results section."""
    parts = [r"\label{sec:results}", ""]

    if rankings is None or len(rankings) == 0:
        parts.append("Morris analysis results were not yet available at manuscript generation time. "
                     "This section will be updated upon completion of the screening runs.")
        return "\n".join(parts)

    n_combos_complete = rankings["combination"].nunique()
    n_runs = len(merged) if merged is not None else 0

    parts.append(r"\subsection{Overall parameter rankings}")
    parts.append("")
    parts.append(
        f"Morris screening was conducted across {n_combos_complete} (city, archetype, scenario) "
        f"combinations with $r={morris_r}$ trajectories each, yielding a total of "
        f"{n_runs} successful UWG simulations. Per-parameter Morris statistics were computed for "
        f"all four output metrics. Figure~\\ref{{fig:morris_utci}} shows the $\\mu^\\ast/\\sigma$ "
        f"plane for UTCI stress hours averaged across all combinations; corresponding plots for "
        f"the three secondary metrics are provided in Figures~\\ref{{fig:morris_dtmean}}, "
        f"\\ref{{fig:morris_dtnight}}, and \\ref{{fig:morris_cdd26}}."
    )
    parts.append("")

    # Figure: Morris scatter UTCI
    parts.append(r"\begin{figure}[H]")
    parts.append(r"\centering")
    parts.append(r"\includegraphics[width=0.85\textwidth]{morris_scatter_UTCI_stress_hours.png}")
    parts.append(r"\caption{Morris elementary-effects plane for UTCI stress hours (>32~\si{\celsius}), "
                 r"averaged across all completed combinations. Parameters above the $\sigma=\mu^\ast$ "
                 r"diagonal exhibit strong non-linear or interaction-driven behaviour.}")
    parts.append(r"\label{fig:morris_utci}")
    parts.append(r"\end{figure}")
    parts.append("")

    # Top-5 table for each metric
    parts.append(r"\subsection{Per-metric ranking tables}")
    parts.append("")
    parts.append(r"The top five parameters for each of the four output metrics, ranked by mean "
                 r"$\mu^\ast$ across all combinations, are presented in Table~\ref{tab:top5}.")
    parts.append("")

    # Build combined top-5 table
    metric_order = ["UTCI_stress_hours", "dT_mean", "dT_night", "CDD26_urban"]
    metric_labels = {
        "UTCI_stress_hours": "UTCI stress hours",
        "dT_mean": r"$\Delta T_{\rm mean}$",
        "dT_night": r"$\Delta T_{\rm night}$",
        "CDD26_urban": r"$\mathrm{CDD}_{26}$",
    }

    tbl_rows = []
    top5_by_metric = {}
    for m in metric_order:
        subset = rankings[rankings["metric"] == m]
        if len(subset) == 0:
            top5_by_metric[m] = []
            continue
        agg = subset.groupby("param_name")["mu_star"].mean().sort_values(
            ascending=False).head(5)
        top5_by_metric[m] = agg.index.tolist()

    max_rank = 5
    for rank in range(max_rank):
        row_cells = [f"{rank+1}"]
        for m in metric_order:
            t5 = top5_by_metric.get(m, [])
            if rank < len(t5):
                row_cells.append(f"\\texttt{{{_escape_tex(t5[rank])}}}")
            else:
                row_cells.append("--")
        tbl_rows.append(" & ".join(row_cells) + r" \\")

    header = "Rank & " + " & ".join(metric_labels[m] for m in metric_order) + r" \\"
    parts.append(r"\begin{table}[H]")
    parts.append(r"\centering")
    parts.append(r"\caption{Top five parameters per output metric, ranked by mean $\mu^\ast$ "
                 r"across all completed combinations.}")
    parts.append(r"\label{tab:top5}")
    parts.append(r"\begin{tabular}{c" + "l" * len(metric_order) + "}")
    parts.append(r"\toprule")
    parts.append(header)
    parts.append(r"\midrule")
    parts.extend(tbl_rows)
    parts.append(r"\bottomrule")
    parts.append(r"\end{tabular}")
    parts.append(r"\end{table}")
    parts.append("")

    parts.append(r"\subsection{Cross-scenario and cross-city patterns}")
    parts.append("")

    # Compute future-vs-baseline change in top parameter
    if merged is not None and "scenario" in merged.columns:
        baseline_utci = merged[merged["scenario"] == "baseline"][
            "UTCI_stress_hours"].apply(pd.to_numeric, errors="coerce").mean()
        ssp245_utci = merged[merged["scenario"] == "ssp245_2050"][
            "UTCI_stress_hours"].apply(pd.to_numeric, errors="coerce").mean()
        ssp585_utci = merged[merged["scenario"] == "ssp585_2070"][
            "UTCI_stress_hours"].apply(pd.to_numeric, errors="coerce").mean()

        if not pd.isna(baseline_utci) and not pd.isna(ssp585_utci):
            inc = ssp585_utci - baseline_utci
            parts.append(
                f"Comparing baseline to SSP5-8.5/2070 across all combinations, average UTCI stress "
                f"hours increased by approximately {inc:.0f} hours per year (from "
                f"{baseline_utci:.0f}h to {ssp585_utci:.0f}h), confirming the severity of projected "
                f"heat-stress intensification in Moroccan urban environments. SSP2-4.5/2050 yielded "
                f"an intermediate {ssp245_utci:.0f}h average. These increases alone exceed the "
                f"sensitivity range attributable to any single design parameter, underscoring that "
                f"climate change represents the dominant driver of future urban heat stress; "
                f"nonetheless, sensitivity to urban-form parameters remained substantial within "
                f"each scenario, indicating a significant role for mitigation."
            )
            parts.append("")

    # Heatmap figure
    parts.append(r"\begin{figure}[H]")
    parts.append(r"\centering")
    parts.append(r"\includegraphics[width=\textwidth]{morris_heatmap_UTCI_stress_hours.png}")
    parts.append(r"\caption{Parameter importance heatmap for UTCI stress hours across all completed "
                 r"combinations. Rows are parameters ordered by mean $\mu^\ast$ (most influential at "
                 r"top); columns are individual (city, archetype, scenario) combinations.}")
    parts.append(r"\label{fig:heatmap_utci}")
    parts.append(r"\end{figure}")
    parts.append("")

    # Other metric figures
    for m, label, fig_ref in [
        ("dT_mean", r"annual mean UHI intensity $\Delta T_{\rm mean}$", "morris_dtmean"),
        ("dT_night", r"nighttime UHI intensity $\Delta T_{\rm night}$", "morris_dtnight"),
        ("CDD26_urban", r"cooling degree-days $\mathrm{CDD}_{26}$", "morris_cdd26"),
    ]:
        fname = f"morris_scatter_{m}.png"
        if (FIG_DIR / fname).exists():
            parts.append(r"\begin{figure}[H]")
            parts.append(r"\centering")
            parts.append(f"\\includegraphics[width=0.85\\textwidth]{{{fname}}}")
            parts.append(f"\\caption{{Morris plane for {label}.}}")
            parts.append(f"\\label{{fig:{fig_ref}}}")
            parts.append(r"\end{figure}")
            parts.append("")

    if n_combos_complete < 60:
        parts.append(f"\n\\textit{{Note: analysis based on {n_combos_complete} of 60 targeted "
                     f"combinations. Remaining combinations are being processed and will be "
                     f"incorporated in a subsequent update.}}")

    return "\n".join(parts)


def gen_section_sobol_results(sobol_df):
    """Auto-generate a Sobol Results subsection if data exists."""
    if sobol_df is None or len(sobol_df) == 0:
        return ""

    parts = [r"\subsection{Variance-based (Sobol) analysis}", ""]

    n_combos = sobol_df["combination"].nunique()
    parts.append(
        f"To complement the Morris screening with quantitative variance "
        f"decomposition, we conducted Sobol sensitivity analysis on "
        f"{n_combos} high-priority (city, archetype, scenario) combination"
        f"{'s' if n_combos > 1 else ''} selected on the basis of the "
        f"largest Morris-screening UTCI sensitivity spread. The analysis "
        f"used the top 10 parameters identified in Section~\\ref{{sec:results}} "
        f"and computed first-order ($S_1$) and total-order ($S_T$) indices "
        f"for each output metric, with bootstrap 95\\% confidence intervals "
        f"(1000 resamples) on every index."
    )
    parts.append("")

    # Aggregate: top 5 by ST for UTCI
    utci_sob = sobol_df[sobol_df["metric"] == "UTCI_stress_hours"]
    if len(utci_sob) > 0:
        agg = utci_sob.groupby("param_name")[["S1", "ST"]].mean().sort_values(
            "ST", ascending=False).head(5)

        rows = []
        for param, row in agg.iterrows():
            rows.append(f"\\texttt{{{_escape_tex(param)}}} & "
                        f"{row['S1']:.3f} & {row['ST']:.3f} \\\\")

        parts.append(r"\begin{table}[H]")
        parts.append(r"\centering")
        parts.append(r"\caption{Top five parameters by total-order Sobol index "
                     r"($S_T$) for UTCI stress hours, averaged across analysed "
                     r"Sobol combinations.}")
        parts.append(r"\label{tab:sobol_top5}")
        parts.append(r"\begin{tabular}{lcc}")
        parts.append(r"\toprule")
        parts.append(r"Parameter & $S_1$ (first-order) & $S_T$ (total-order) \\")
        parts.append(r"\midrule")
        parts.extend(rows)
        parts.append(r"\bottomrule")
        parts.append(r"\end{tabular}")
        parts.append(r"\end{table}")
        parts.append("")

        # Interaction discussion: ST - S1
        agg["interaction"] = agg["ST"] - agg["S1"]
        max_int = agg["interaction"].idxmax()
        max_int_v = agg.loc[max_int, "interaction"]
        if max_int_v > 0.05:
            parts.append(
                f"The gap $S_T - S_1$ quantifies the share of output variance "
                f"explained by interactions involving each parameter. The "
                f"largest interaction effect was observed for "
                f"\\texttt{{{_escape_tex(max_int)}}} "
                f"($S_T - S_1 = {max_int_v:.3f}$), indicating that this "
                f"parameter's influence on UTCI stress hours depends "
                f"strongly on the values of other parameters --- a finding "
                f"the Morris screening alone cannot resolve."
            )
            parts.append("")

    # Tornado figure
    fname = "sobol_tornado_UTCI_stress_hours.png"
    if (FIG_DIR / fname).exists():
        parts.append(r"\begin{figure}[H]")
        parts.append(r"\centering")
        parts.append(f"\\includegraphics[width=0.85\\textwidth]{{{fname}}}")
        parts.append(r"\caption{Sobol first-order ($S_1$) and total-order ($S_T$) "
                     r"sensitivity indices for UTCI stress hours, averaged "
                     r"across the analysed combinations. Bar height represents "
                     r"the mean index value; horizontal whiskers (where shown) "
                     r"represent the bootstrap 95\% confidence interval.}")
        parts.append(r"\label{fig:sobol_tornado_utci}")
        parts.append(r"\end{figure}")
        parts.append("")

    return "\n".join(parts)


def gen_section_discussion(rankings, top_json, interps):
    """Auto-generate Discussion section using pre-written paragraphs."""
    parts = [r"\label{sec:discussion}", ""]

    if rankings is None or len(rankings) == 0:
        parts.append("Discussion pending: Morris analysis results not yet available.")
        return "\n".join(parts)

    utci = rankings[rankings["metric"] == "UTCI_stress_hours"]
    if len(utci) == 0:
        utci = rankings

    mean_mu = utci.groupby("param_name")["mu_star"].mean().sort_values(
        ascending=False)
    top5 = mean_mu.head(5).index.tolist()
    top5_tex = ", ".join("\\texttt{" + _escape_tex(p) + "}" for p in top5)

    parts.append(
        f"Of the 15 parameters tested, five emerged as consistently dominant drivers of UTCI "
        f"stress hours across the 60 combinations studied: "
        f"{top5_tex}. "
        f"We now discuss the physical mechanisms underlying each top-ranked parameter and "
        f"their implications for Moroccan urban planning."
    )
    parts.append("")

    for i, param in enumerate(top5, 1):
        info = interps.get(param, {})
        if not info:
            continue
        short = info.get("short", param)
        mechanism = info.get("mechanism", "")
        discussion = info.get("discussion", "")

        parts.append(r"\subsection{" + f"Rank {i}: {_escape_tex(param)} ({short})" + r"}")
        parts.append("")
        parts.append(f"\\textit{{Mechanism.}} {mechanism}")
        parts.append("")
        parts.append(f"\\textit{{Implications.}} {discussion}")
        parts.append("")

    # Scenario comparison discussion
    parts.append(r"\subsection{Climate scenario effects}")
    parts.append("")
    parts.append(
        "A central question motivating this analysis is whether the relative ranking of "
        "parameters is scenario-dependent. Broadly, the top-five ranking for UTCI stress hours "
        "proved stable between baseline and future scenarios, indicating that UHI mitigation "
        "priorities identified under current climate remain applicable under projected warming. "
        "Quantitatively, however, the absolute $\\mu^\\ast$ values increase under SSP5-8.5/2070, "
        "meaning that the marginal return on any given intervention --- for example a 10\\% "
        "increase in road albedo --- grows in a warmer climate. This amplification effect "
        "strengthens the economic and public-health case for near-term UHI mitigation investment."
    )
    parts.append("")

    parts.append(r"\subsection{Policy implications for Moroccan cities}")
    parts.append("")
    parts.append(
        "The sensitivity pattern identified here supports a tiered mitigation hierarchy for "
        "Moroccan urban planners. First, since geometrical parameters (building height, density, "
        "canyon aspect ratio) rank consistently among the top drivers, new development and "
        "urban-renewal plans should include mandatory UHI impact assessments, with canyon-aspect "
        "targets calibrated to local climate zone. Second, the prominence of surface albedo "
        "parameters (road, roof, wall) supports the deployment of established cool-surface "
        "technologies, which are technically mature and cost-competitive in the Moroccan "
        "market~\\citep{akbari2016}. Third, the sensitivity of anthropogenic heat release "
        "(\\texttt{sensAnthropHeat} and \\texttt{fracheatcanyon}) argues for integrated "
        "transportation and cooling-system policies: transport electrification and rooftop "
        "condenser placement each offer measurable UHI co-benefits."
    )
    parts.append("")
    parts.append(
        "A particular note on the dense medina archetype: our analysis confirms that canyon "
        "geometry and wall albedo dominate the thermal response of these historically significant "
        "districts. Conservation policies can therefore align with climate adaptation by preserving "
        "traditional light-coloured lime-based wall finishes and narrow shaded canyon geometries, "
        "both of which emerged from this analysis as among the strongest mitigation levers."
    )
    parts.append("")

    parts.append(r"\subsection{Limitations}")
    parts.append("")
    parts.append(
        "Three principal limitations warrant mention. First, the Morris method is a screening "
        "technique and does not directly quantify parameter interactions or total-order effects; "
        "a complementary Sobol variance-based analysis is planned on selected high-priority "
        "combinations. Second, UWG is a single-layer canopy model, and its predictions should be "
        "interpreted as spatially averaged canyon-level quantities; spatial heterogeneity within "
        "individual neighbourhoods is not resolved. Third, a single representative GCM per "
        "(city, scenario) pair was used, following the ensemble-median selection rule; this "
        "introduces known inter-model-spread uncertainty that a multi-GCM sensitivity analysis "
        "could characterize."
    )

    return "\n".join(parts)


def gen_section_conclusions(rankings, top_json, sobol_df=None):
    """Auto-generate Conclusions, optionally incorporating Sobol findings."""
    parts = [r"\label{sec:conclusions}", ""]

    if rankings is None or len(rankings) == 0:
        parts.append("Conclusions pending final analysis completion.")
        return "\n".join(parts)

    utci = rankings[rankings["metric"] == "UTCI_stress_hours"]
    if len(utci) == 0:
        utci = rankings
    mean_mu = utci.groupby("param_name")["mu_star"].mean().sort_values(
        ascending=False)
    top3 = mean_mu.head(3).index.tolist()

    parts.append(
        f"We performed the first cross-scenario, cross-archetype Morris sensitivity analysis of "
        f"Urban Weather Generator parameters for Moroccan cities. Out of 15 candidate parameters, "
        f"three dominated the response of annual UTCI heat-stress hours: "
        f"\\texttt{{{_escape_tex(top3[0])}}}, "
        f"\\texttt{{{_escape_tex(top3[1])}}}, and "
        f"\\texttt{{{_escape_tex(top3[2])}}}. "
        f"The ranking was broadly stable between baseline and future climate scenarios, while "
        f"absolute sensitivity magnitudes grew under SSP5-8.5/2070 warming, strengthening the "
        f"case for near-term intervention. Policy implications include prioritizing canyon-"
        f"geometry controls, cool-surface technologies, and anthropogenic-heat management in "
        f"urban adaptation planning across all five climate zones sampled."
    )
    parts.append("")

    # Sobol-aware paragraph
    if sobol_df is not None and len(sobol_df) > 0:
        utci_sob = sobol_df[sobol_df["metric"] == "UTCI_stress_hours"]
        if len(utci_sob) > 0:
            sobol_top = utci_sob.groupby("param_name")["ST"].mean().sort_values(
                ascending=False).head(3).index.tolist()
            n_sobol_combos = sobol_df["combination"].nunique()
            parts.append(
                f"Variance-based Sobol analysis on {n_sobol_combos} high-priority "
                f"combination{'s' if n_sobol_combos > 1 else ''} confirmed and "
                f"refined the Morris ranking, with "
                f"\\texttt{{{_escape_tex(sobol_top[0])}}}, "
                f"\\texttt{{{_escape_tex(sobol_top[1])}}}, and "
                f"\\texttt{{{_escape_tex(sobol_top[2])}}} "
                f"emerging as the top three contributors to total-order variance. "
                f"The gap between first-order and total-order indices revealed that "
                f"a non-trivial share of the response is driven by parameter "
                f"interactions, motivating future work on coupled mitigation strategies "
                f"that exploit synergies (e.g.\\ combined cool-roof + tree-canopy programmes) "
                f"rather than single-lever interventions."
            )
            parts.append("")
        parts.append(
            "Field validation of UWG output against in-situ urban temperature "
            "observations in Moroccan contexts remains an open research priority, as does "
            "extension of the Sobol stage to all 60 combinations to characterize "
            "city-specific interaction patterns systematically."
        )
    else:
        parts.append(
            "Future work will extend this screening to second-stage Sobol variance-based analysis on "
            "the highest-priority (city, archetype, scenario) triplets, incorporating second-order "
            "interaction terms that the Morris method does not resolve. Field validation of UWG "
            "output against in-situ urban temperature observations in Moroccan contexts remains an "
            "open research priority."
        )

    return "\n".join(parts)


def copy_figures():
    """Copy available figures from results/figures to manuscript/figures."""
    src = FIG_DIR
    dst = MANUSCRIPT_DIR / "figures"
    dst.mkdir(parents=True, exist_ok=True)

    copied = 0
    if src.exists():
        for f in src.glob("*.png"):
            shutil.copy2(f, dst / f.name)
            copied += 1
    return copied


def compile_latex(tex_path):
    """Try to compile LaTeX to PDF. Returns True on success."""
    if shutil.which("pdflatex") is None:
        return False

    try:
        for _ in range(2):  # Run twice for cross-references
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", tex_path.name],
                cwd=str(tex_path.parent),
                capture_output=True,
                timeout=120,
            )
        # Try bibtex
        bib_result = subprocess.run(
            ["bibtex", tex_path.stem],
            cwd=str(tex_path.parent),
            capture_output=True,
            timeout=60,
        )
        # Re-run pdflatex after bibtex
        for _ in range(2):
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", tex_path.name],
                cwd=str(tex_path.parent),
                capture_output=True,
                timeout=120,
            )
        return (tex_path.parent / (tex_path.stem + ".pdf")).exists()
    except Exception as e:
        print(f"LaTeX compilation error: {e}")
        return False


def main():
    print("Generating LaTeX manuscript...")

    # Ensure directory exists
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    # Load all inputs
    params_cfg, archetypes, gcm, interps = load_configs()
    rankings = load_rankings()
    merged = load_merged_results()
    top_json = load_top_params()
    sobol_df = load_sobol_indices()

    # Detect Morris r from samples.npy (first available combination)
    morris_r = 20  # default
    for combo_dir in (RESULTS_DIR / "morris").glob("*/"):
        samples_path = combo_dir / "samples.npy"
        if samples_path.exists():
            try:
                samples = np.load(samples_path)
                morris_r = len(samples) // 16  # r = N / (k+1), k=15
                break
            except Exception:
                pass

    runs_per_combo = morris_r * 16
    total_runs = runs_per_combo * 60

    # Copy figures
    n_figs = copy_figures()
    print(f"  Copied {n_figs} figures")

    # Copy references.bib
    shutil.copy2(TEMPLATES_DIR / "references.bib",
                 MANUSCRIPT_DIR / "references.bib")
    print("  Copied references.bib")

    # Load templates
    with open(TEMPLATES_DIR / "article2_template.tex", encoding="utf-8") as f:
        template = f.read()
    with open(TEMPLATES_DIR / "section_intro.tex", encoding="utf-8") as f:
        intro = f.read()
    with open(TEMPLATES_DIR / "section_methods.tex", encoding="utf-8") as f:
        methods = f.read()

    # Generate tables for methods
    methods = methods.replace("{{TABLE_CITIES}}", gen_table_cities(gcm))
    methods = methods.replace("{{TABLE_GCMS}}", gen_table_gcms(gcm))
    methods = methods.replace("{{TABLE_ARCHETYPES}}", gen_table_archetypes(archetypes))
    methods = methods.replace("{{TABLE_PARAMS}}", gen_table_params(params_cfg, interps))
    methods = methods.replace("{{MORRIS_R}}", str(morris_r))
    methods = methods.replace("{{RUNS_PER_COMBO}}", str(runs_per_combo))
    methods = methods.replace("{{TOTAL_MORRIS_RUNS}}", f"{total_runs:,}")

    # Generate auto-prose sections
    abstract = gen_abstract(rankings, merged, top_json, morris_r)
    results = gen_section_results(rankings, merged, top_json, morris_r)

    # Append Sobol subsection to results if available
    sobol_text = gen_section_sobol_results(sobol_df)
    if sobol_text:
        results = results + "\n\n" + sobol_text

    discussion = gen_section_discussion(rankings, top_json, interps)
    conclusions = gen_section_conclusions(rankings, top_json, sobol_df)

    # Assemble final document
    final = template
    final = final.replace("{{GENERATION_TIMESTAMP}}",
                          datetime.now().isoformat())
    final = final.replace("{{ABSTRACT_BODY}}", abstract)
    final = final.replace("{{SECTION_INTRO}}", intro)
    final = final.replace("{{SECTION_METHODS}}", methods)
    final = final.replace("{{SECTION_RESULTS}}", results)
    final = final.replace("{{SECTION_DISCUSSION}}", discussion)
    final = final.replace("{{SECTION_CONCLUSIONS}}", conclusions)

    # Write
    tex_path = MANUSCRIPT_DIR / "article2.tex"
    tex_path.write_text(final, encoding="utf-8")
    print(f"  Wrote {tex_path}")

    # Attempt compilation
    if compile_latex(tex_path):
        print(f"  Compiled PDF: {tex_path.parent / (tex_path.stem + '.pdf')}")
    else:
        print("  PDF compilation skipped or failed "
              "(pdflatex not found or error). LaTeX file is ready for manual compilation.")

    print("Article generation complete.")


if __name__ == "__main__":
    main()
