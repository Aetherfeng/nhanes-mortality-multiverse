#!/usr/bin/env python3
"""
Gate 5 Publication-Grade Figure Generator (`scripts/gate5_figures_and_tables.py`).

Consumes ONLY the frozen Gate 5 production outputs (`outputs/gate5_production/`) and emits
5 publication-ready figures (300 dpi PNG + vector PDF) inside `figures/`, strictly obeying
all Research Reviewer C Gate 4 visual & methodological polish rules:
  - Fig 1: Multi-Exposure Multiverse Overview (All-Cause, Heart, CVD D-H, Accidental NCO D-H)
  - Fig 2: 3x3 Vibration-of-Effects (Janus) Plot across all 9 exposures (All-Cause)
  - Fig 3: Common-Scale (+1 SD) 7-Axis Variance Decomposition across all 9 exposures
  - Fig 4: Biomarker Triangulation Specification Curves (Dietary Vit C vs Serum Vit C)
  - Fig 5: Negative Control Outcome (UCOD=4) Calibration & Survey-Weighting Distortion
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROD_DIR = PROJECT_ROOT / "outputs" / "gate5_production"
FIG_DIR = PROJECT_ROOT / "figures"
PROTOCOL_PATH = PROJECT_ROOT / "specs" / "MULTIVERSE_PROTOCOL_v1.yaml"

SHORT_LABELS = {
    "NUT_FIBE": "Dietary Fiber",
    "HEI2015": "HEI-2015 Diet Quality",
    "NUT_SODI": "Dietary Sodium",
    "NUT_POTA": "Dietary Potassium",
    "NUT_SFAT": "Saturated Fat",
    "NUT_OMEGA3M": "Marine Omega-3",
    "NUT_VC": "Dietary Vitamin C",
    "SERUM_25OHD": "Serum 25(OH)D",
    "SERUM_VITC": "Serum Vitamin C (D+J)",
}

EXP_ORDER = [
    "SERUM_25OHD", "HEI2015", "NUT_FIBE", "NUT_POTA",
    "SERUM_VITC", "NUT_VC", "NUT_OMEGA3M", "NUT_SFAT", "NUT_SODI",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fig1_multiverse_overview(t_main: pd.DataFrame, out_prefix: Path) -> None:
    """4-panel forest overview across All-Cause, Heart (D-J), Composite CVD (D-H), and Accident NCO (D-H)."""
    endpoints = [
        ("allcause", "A. All-Cause Mortality\n(Cycles D–J, 7 cycles)"),
        ("heart", "B. Heart Disease (UCOD=1)\n(Cycles D–J, 7 cycles)"),
        ("cvd_dh", "C. Composite CVD (1+5)\n(Cycles D–H, 5 cycles)"),
        ("accident_nco_dh", "D. Accidental Injury NCO (4)\n(Cycles D–H, 5 cycles)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 5.8), dpi=300, sharey=True)
    y_pos = np.arange(len(EXP_ORDER))[::-1]

    for ax_idx, (ep_key, ep_title) in enumerate(endpoints):
        ax = axes[ax_idx]
        ax.axvline(1.0, color="#2c3e50", linestyle="--", linewidth=1.0, zorder=1)
        sub = t_main.loc[t_main["endpoint"] == ep_key].set_index("exposure")

        for i, eid in enumerate(EXP_ORDER):
            y = y_pos[i]
            if eid not in sub.index:
                ax.text(1.0, y, "N/A (D+J suppressed)", ha="center", va="center", fontsize=7.5, color="#95a5a6", style="italic")
                continue
            r = sub.loc[eid]
            med = float(r["wt_m23_med_hr"])
            lo = float(r["wt_m23_p05_hr"])
            hi = float(r["wt_m23_p95_hr"])
            m1 = float(r["wt_m1_med_hr"])
            unw = float(r["unw_m23_med_hr"])

            # 5th-95th vibration interval bar for Weighted-TSL M2+M3
            col_main = "#c0392b" if ep_key == "accident_nco_dh" else "#1b6ca8"
            ax.plot([lo, hi], [y, y], color=col_main, linewidth=2.6, alpha=0.85, zorder=3)
            ax.scatter([med], [y], color=col_main, s=48, zorder=4,
                       label="Wt-TSL M2+M3 median (5th–95th)" if (ax_idx == 0 and i == 0) else None)
            ax.scatter([m1], [y + 0.19], color="#e67e22", marker="D", s=24, zorder=4, alpha=0.9,
                       label="Wt-TSL M1 (demographics only)" if (ax_idx == 0 and i == 0) else None)
            ax.scatter([unw], [y - 0.19], color="#7f8c8d", marker="^", s=26, zorder=4, alpha=0.9,
                       label="Unweighted naive M2+M3 median" if (ax_idx == 0 and i == 0) else None)

        ax.set_title(ep_title, fontsize=9.8, fontweight="bold", pad=8)
        ax.set_xlabel("Hazard Ratio (per +1 SD)", fontsize=9.0)
        ax.set_xlim(0.58, 1.38 if ep_key == "accident_nco_dh" else 1.24)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle=":", alpha=0.4)
        if ax_idx == 0:
            ax.set_yticks(y_pos)
            ax.set_yticklabels([SHORT_LABELS[e] for e in EXP_ORDER], fontsize=9.2, fontweight="medium")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.01), ncol=3, frameon=False, fontsize=9.0)
    fig.suptitle(
        "NHANES (2005–2018) Linked-Mortality Multiverse Overview Across 9 Pre-Registered Exposures (29,376 Specifications)",
        fontsize=12.0, fontweight="bold", y=0.98,
    )
    fig.subplots_adjust(left=0.145, right=0.98, top=0.85, bottom=0.15, wspace=0.14)
    fig.savefig(str(out_prefix) + ".png", dpi=300)
    fig.savefig(str(out_prefix) + ".pdf")
    plt.close(fig)


def fig2_janus_vibration(all_df: pd.DataFrame, out_prefix: Path) -> None:
    """3x3 Vibration-of-Effects (Janus) plot (-log10 p vs HR) for All-Cause Mortality (common +1 SD scale)."""
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.5), dpi=300, sharex=False, sharey=False)
    ac = all_df.loc[
        (all_df["endpoint"] == "allcause")
        & all_df["converged"]
        & np.isfinite(all_df["hr"])
        & (all_df["axis2_exposure_spec"] != "quartile_q4_vs_q1")
    ]

    for idx, eid in enumerate(EXP_ORDER):
        ax = axes[idx // 3, idx % 3]
        sub = ac.loc[ac["exposure"] == eid]
        p_clip = np.clip(sub["p_value"].to_numpy(dtype=float), 1e-16, 1.0)
        nlp = -np.log10(p_clip)
        hrs = sub["hr"].to_numpy(dtype=float)

        is_wt = sub["axis6_survey_mode"].to_numpy() == "weighted_tsl"
        is_m1 = sub["axis4_adj_set"].to_numpy() == "M1_demographics"

        m_wt_m23 = is_wt & (~is_m1)
        m_wt_m1 = is_wt & is_m1
        m_unw = ~is_wt

        ax.scatter(hrs[m_unw], nlp[m_unw], c="#95a5a6", alpha=0.45, s=11, edgecolors="none",
                   label="Unweighted Naive (all adj.)" if idx == 0 else None)
        ax.scatter(hrs[m_wt_m1], nlp[m_wt_m1], c="#e67e22", alpha=0.72, s=14, marker="D", edgecolors="none",
                   label="Weighted-TSL M1 (demog. only)" if idx == 0 else None)
        ax.scatter(hrs[m_wt_m23], nlp[m_wt_m23], c="#1b6ca8", alpha=0.82, s=15, edgecolors="none",
                   label="Weighted-TSL M2+M3 (adjusted)" if idx == 0 else None)

        ax.axvline(1.0, color="#2c3e50", linestyle="--", linewidth=0.9)
        ax.axhline(-np.log10(0.05), color="#c0392b", linestyle=":", linewidth=1.0)

        h23 = hrs[m_wt_m23]
        p23 = sub["p_value"].to_numpy(dtype=float)[m_wt_m23]
        rhr = float(np.quantile(h23, 0.95) / np.quantile(h23, 0.05))
        pct_sig = 100.0 * float(np.mean(p23 < 0.05))
        med_hr = float(np.median(h23))

        ax.set_title(SHORT_LABELS[eid], fontsize=10.0, fontweight="bold", pad=5)
        ax.text(
            0.03, 0.95,
            f"Wt M2+M3 med HR={med_hr:.3f}\nRHR={rhr:.2f} | p<0.05: {pct_sig:.0f}%",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#dcdde1", alpha=0.90),
        )
        ax.set_ylim(-0.3, min(16.5, max(5.5, float(np.percentile(nlp, 99)) * 1.18)))
        lo_x = min(0.88, float(np.min(hrs)) * 0.96)
        hi_x = max(1.12, float(np.max(hrs)) * 1.04)
        ax.set_xlim(lo_x, hi_x)
        if idx // 3 == 2:
            ax.set_xlabel("Hazard Ratio (per +1 SD)", fontsize=8.8)
        if idx % 3 == 0:
            ax.set_ylabel("-log10(p-value)", fontsize=8.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(linestyle=":", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(
        "Vibration of Effects (Janus Plots): All-Cause Mortality Across 9 Exposures (Common +1 SD Scale; Dashed Red: p = 0.05)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.065, right=0.98, top=0.92, bottom=0.095, wspace=0.22, hspace=0.30)
    fig.savefig(str(out_prefix) + ".png", dpi=300)
    fig.savefig(str(out_prefix) + ".pdf")
    plt.close(fig)


def fig3_variance_decomposition(t_vd: pd.DataFrame, out_prefix: Path) -> None:
    """Common-Scale (+1 SD) 7-Axis ANOVA Variance Decomposition across all 9 exposures (All-Cause)."""
    axis_meta = [
        ("axis4_adj_set", "Covariate Adj. (M1–M3)", "#e76f51"),
        ("axis6_survey_mode", "Survey Weighting / TSL", "#d62828"),
        ("axis1_recall_or_sub", "Recall / Assay Window", "#2e86ab"),
        ("axis3_sample_excl", "Sample Excl. / 24m Lag", "#2a9d8f"),
        ("axis2_exposure_spec", "Exposure Param. (per-SD)", "#5e60ce"),
        ("axis7_timescale_ties", "Timescale & Ties", "#6a4c93"),
        ("axis5_missing_mode", "Missing Data Mode", "#8d99ae"),
        ("interactions_and_residual", "Interactions & Residual", "#bdc3c7"),
    ]
    sub = t_vd.loc[(t_vd["endpoint"] == "allcause") & (t_vd["subset"] == "continuous_per_sd_only")]

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    y = np.arange(len(EXP_ORDER))[::-1]
    left = np.zeros(len(EXP_ORDER))

    for ax_key, ax_label, color in axis_meta:
        vals = []
        for eid in EXP_ORDER:
            r = sub.loc[(sub["exposure"] == eid) & (sub["axis"] == ax_key)]
            vals.append(float(r["variance_share_pct"].iloc[0]) if len(r) else 0.0)
        vals_arr = np.array(vals)
        ax.barh(y, vals_arr, left=left, height=0.62, label=ax_label, color=color, edgecolor="white", linewidth=0.5)
        for i, v in enumerate(vals_arr):
            if v >= 7.0:
                ax.text(
                    left[i] + v / 2.0, y[i], f"{v:.1f}%",
                    ha="center", va="center", fontsize=8.0,
                    color="white" if color != "#bdc3c7" else "#2c3e50", fontweight="bold",
                )
        left += vals_arr

    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_LABELS[e] for e in EXP_ORDER], fontsize=9.5)
    ax.set_xlabel("Share of Variance in Log-HR Explained (Type-II ANOVA η², %)", fontsize=9.8)
    ax.set_xlim(0, 101.5)
    ax.set_title(
        "What Drives Analytical Vibration in NHANES Mortality Studies?\nCommon-Scale Continuous (+1 SD) 7-Axis Variance Decomposition (All-Cause Mortality)",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=4, frameon=False, fontsize=8.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.4)

    fig.subplots_adjust(left=0.18, right=0.97, top=0.87, bottom=0.22)
    fig.savefig(str(out_prefix) + ".png", dpi=300)
    fig.savefig(str(out_prefix) + ".pdf")
    plt.close(fig)


def fig4_vitc_triangulation_spec_curves(all_df: pd.DataFrame, out_prefix: Path) -> None:
    """
    Side-by-side Specification Curves comparing Self-Reported Dietary Vitamin C (NUT_VC, D-J)
    vs Objective Serum Vitamin C (SERUM_VITC, D+J) on All-Cause Mortality (common +1 SD scale).
    """
    fig = plt.figure(figsize=(14.5, 8.2), dpi=300)
    outer = gridspec.GridSpec(1, 2, wspace=0.26)

    panels = [
        ("NUT_VC", "A. Self-Reported Dietary Vitamin C (NUT_VC, Cycles D–J)",
         [("Recall: Day 1 (DR1)", "axis1_recall_or_sub", "day1_dr1", "#2e86ab"),
          ("Recall: Day 1+2 Mean", "axis1_recall_or_sub", "day12_mean", "#2e86ab"),
          ("Spec: Std Energy-Adj", "axis2_exposure_spec", "std_per_sd_energy_adj", "#5e60ce"),
          ("Spec: Willett Residual", "axis2_exposure_spec", "willett_residual_per_sd", "#5e60ce")]),
        ("SERUM_VITC", "B. Objective Serum Vitamin C (SERUM_VITC, Cycles D+J)",
         [("Cycles: Pooled D+J", "axis1_recall_or_sub", "pooled_dj_cycles", "#2e86ab"),
          ("Cycles: Cycle D Only", "axis1_recall_or_sub", "cycle_d_long_fu_only", "#2e86ab"),
          ("Spec: Raw +1 SD", "axis2_exposure_spec", "std_per_sd_energy_adj", "#5e60ce"),
          ("Spec: Log1p +1 SD", "axis2_exposure_spec", "log1p_per_sd", "#5e60ce")]),
    ]

    shared_rows = [
        ("Excl: Base Non-Preg", "axis3_sample_excl", "base_nonpreg_tpos", "#2a9d8f"),
        ("Excl: Plausible/Trim", "axis3_sample_excl", "implausible_kcal_excl", "#2a9d8f"),
        ("Excl: No CVD/Cancer", "axis3_sample_excl", "exclude_baseline_cvd_cancer", "#2a9d8f"),
        ("Excl: 24-mo Landmark", "axis3_sample_excl", "lag_24m_landmark", "#2a9d8f"),
        ("Adj: M1 Demographics", "axis4_adj_set", "M1_demographics", "#e76f51"),
        ("Adj: M2 SES+Lifestyle", "axis4_adj_set", "M2_ses_lifestyle", "#e76f51"),
        ("Adj: M3 Full Clinical", "axis4_adj_set", "M3_full_clinical", "#e76f51"),
        ("Survey: Weighted TSL", "axis6_survey_mode", "weighted_tsl", "#d62828"),
        ("Survey: Unweighted", "axis6_survey_mode", "unweighted_naive", "#d62828"),
        ("Time: Follow-up Efron", "axis7_timescale_ties", "followup_efron", "#6a4c93"),
        ("Time: Age-Scale Efron", "axis7_timescale_ties", "age_timescale_efron", "#6a4c93"),
    ]

    for p_idx, (eid, title, top_rows) in enumerate(panels):
        inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[p_idx], height_ratios=[1.15, 1.4], hspace=0.10)
        sub = all_df.loc[
            (all_df["exposure"] == eid)
            & (all_df["endpoint"] == "allcause")
            & all_df["converged"]
            & np.isfinite(all_df["hr"])
            & (all_df["axis2_exposure_spec"] != "quartile_q4_vs_q1")
        ].sort_values("hr", kind="mergesort").reset_index(drop=True)

        n = len(sub)
        x = np.arange(1, n + 1)
        hrs = sub["hr"].to_numpy()
        lo = sub["ci95_low_hr"].to_numpy()
        hi = sub["ci95_high_hr"].to_numpy()
        ps = sub["p_value"].to_numpy()
        sig_p = (hrs < 1.0) & (ps < 0.05)
        sig_h = (hrs > 1.0) & (ps < 0.05)
        nonsig = (~sig_p) & (~sig_h)

        ax_top = fig.add_subplot(inner[0])
        ax_top.fill_between(x, lo, hi, color="#bdd7ee", alpha=0.35, linewidth=0, label="95% CI")
        ax_top.axhline(1.0, color="#2c3e50", linestyle="--", linewidth=1.0, label="Null (HR=1)")
        ax_top.scatter(x[sig_p], hrs[sig_p], c="#1b6ca8", s=7, edgecolors="none", label="Sig. prot. (p<0.05)")
        if np.any(sig_h):
            ax_top.scatter(x[sig_h], hrs[sig_h], c="#c0392b", s=7, edgecolors="none", label="Sig. harm. (p<0.05)")
        ax_top.scatter(x[nonsig], hrs[nonsig], c="#7f8c8d", s=7, edgecolors="none", label="Non-sig.")

        med_hr = float(np.median(hrs))
        wt23 = sub.loc[(sub["axis6_survey_mode"] == "weighted_tsl") & (sub["axis4_adj_set"] != "M1_demographics")]
        wt23_med = float(wt23["hr"].median())
        wt23_sig = 100.0 * float((wt23["p_value"] < 0.05).mean())
        ax_top.axhline(med_hr, color="#1b6ca8", linestyle=":", linewidth=1.1)
        ax_top.text(
            0.02, 0.96,
            f"All per-SD med HR = {med_hr:.3f} ({100.0*sig_p.mean():.1f}% sig.)\n"
            f"Wt-TSL M2+M3 med HR = {wt23_med:.3f} ({wt23_sig:.1f}% sig.)",
            transform=ax_top.transAxes, va="top", ha="left", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#bdc3c7", alpha=0.92),
        )
        ax_top.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#dcdde1", ncol=2)
        ax_top.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax_top.set_ylabel("Hazard Ratio (per +1 SD)")
        ax_top.set_xlim(-5, n + 6)
        ax_top.set_ylim(0.60, 1.18)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.grid(axis="y", linestyle=":", alpha=0.4)

        ax_bot = fig.add_subplot(inner[1], sharex=ax_top)
        plt.setp(ax_top.get_xticklabels(), visible=False)
        rows_all = top_rows + shared_rows
        y_pos = np.arange(len(rows_all))[::-1]
        for r_i, (lbl, col, val, chex) in enumerate(rows_all):
            m = sub[col].to_numpy() == val
            ax_bot.scatter(x[m], np.full(m.sum(), y_pos[r_i]), color=chex, s=5, marker="|", linewidths=0.9)
        ax_bot.set_yticks(y_pos)
        ax_bot.set_yticklabels([r[0] for r in rows_all], fontsize=7.6)
        ax_bot.set_xlabel("Specifications Ranked by Hazard Ratio (Ascending)", fontsize=8.8)
        ax_bot.set_ylim(-0.8, len(rows_all) - 0.2)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)

    fig.suptitle(
        "Triangulation of Self-Reported Dietary vs Objective Serum Vitamin C & All-Cause Mortality",
        fontsize=12.2, fontweight="bold", y=0.975,
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.075)
    fig.savefig(str(out_prefix) + ".png", dpi=300)
    fig.savefig(str(out_prefix) + ".pdf")
    plt.close(fig)


def fig5_nco_and_survey_bias(t_main: pd.DataFrame, t_nco: pd.DataFrame, out_prefix: Path) -> None:
    """
    Two-panel methodological diagnostic figure:
      Panel A: All-Cause Mortality HR vs Accidental Injury NCO (UCOD=4) HR (Weighted-TSL M2+M3),
               exposing residual healthy-user / frailty confounding!
      Panel B: Survey-Weighting Distortion — Unweighted Naive vs Weighted-TSL % statistically significant
               (p < 0.05) across all 9 exposures on All-Cause M2+M3 specifications!
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=300)

    # Panel A: All-Cause vs Accidental Injury NCO (8 D-J exposures)
    order_nco = [e for e in EXP_ORDER if e in set(t_nco["exposure"])]
    sub_n = t_nco.set_index("exposure").loc[order_nco]
    y1 = np.arange(len(order_nco))[::-1]

    ax1.axvline(1.0, color="#2c3e50", linestyle="--", linewidth=1.0, zorder=1)
    for i, eid in enumerate(order_nco):
        r = sub_n.loc[eid]
        ac_hr = float(r["allcause_wt_m23_hr"])
        nco_hr = float(r["nco_wt_m23_hr"])
        nco_lo = float(r["nco_wt_m23_p05_hr"])
        nco_hi = float(r["nco_wt_m23_p95_hr"])
        ax1.plot([nco_lo, nco_hi], [y1[i] - 0.14, y1[i] - 0.14], color="#c0392b", linewidth=2.2, alpha=0.65)
        ax1.scatter([ac_hr], [y1[i] + 0.14], color="#1b6ca8", s=58, zorder=4,
                    label="All-Cause Mortality (Wt-TSL M2+M3)" if i == 0 else None)
        ax1.scatter([nco_hr], [y1[i] - 0.14], color="#c0392b", marker="s", s=50, zorder=4,
                    label="Accidental Injury NCO (UCOD=4, D–H)" if i == 0 else None)

    ax1.set_yticks(y1)
    ax1.set_yticklabels([SHORT_LABELS[e] for e in order_nco], fontsize=9.0)
    ax1.set_xlabel("Median Hazard Ratio per +1 SD (with NCO 5th–95th bar)", fontsize=9.2)
    ax1.set_title("A. Negative Control Outcome Calibration\n(Residual Healthy-User Confounding Check)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.set_xlim(0.65, 1.32)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#dcdde1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # Panel B: Survey Weighting Distortion (% p < 0.05 on M2+M3 All-Cause)
    sub_ac = t_main.loc[t_main["endpoint"] == "allcause"].set_index("exposure").loc[EXP_ORDER]
    y2 = np.arange(len(EXP_ORDER))[::-1]
    h = 0.34
    wt_pct = sub_ac["wt_m23_pct_p_lt_05"].to_numpy(dtype=float)
    unw_pct = sub_ac["unw_m23_pct_p_lt_05"].to_numpy(dtype=float)

    ax2.barh(y2 + h / 2, unw_pct, height=h, color="#95a5a6", label="Unweighted Naive Cox (% p < 0.05)")
    ax2.barh(y2 - h / 2, wt_pct, height=h, color="#1b6ca8", label="Survey-Weighted TSL Cox (% p < 0.05)")
    for i in range(len(EXP_ORDER)):
        ax2.text(unw_pct[i] + 1.2, y2[i] + h / 2, f"{unw_pct[i]:.0f}%", va="center", ha="left", fontsize=7.6, color="#555555")
        ax2.text(wt_pct[i] + 1.2, y2[i] - h / 2, f"{wt_pct[i]:.0f}%", va="center", ha="left", fontsize=7.6, color="#1b6ca8", fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([SHORT_LABELS[e] for e in EXP_ORDER], fontsize=9.0)
    ax2.set_xlabel("Specifications Statistically Significant at p < 0.05 (%)", fontsize=9.2)
    ax2.set_title("B. Complex-Survey Weighting Distortion\n(All-Cause Mortality, M2+M3 Adjusted per +1 SD)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_xlim(0, 114)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#dcdde1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)

    fig.suptitle(
        "Methodological Diagnostics: Negative Control Calibration & Complex-Survey Design Effects",
        fontsize=12.0, fontweight="bold", y=0.98,
    )
    fig.subplots_adjust(left=0.14, right=0.98, top=0.84, bottom=0.12, wspace=0.38)
    fig.savefig(str(out_prefix) + ".png", dpi=300)
    fig.savefig(str(out_prefix) + ".pdf")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_df = pd.read_parquet(PROD_DIR / "all_multiverse_specs_v1.parquet")
    t_main = pd.read_csv(PROD_DIR / "table_exposure_endpoint_summary.csv")
    t_nco = pd.read_csv(PROD_DIR / "table_nco_calibration.csv")
    t_vd = pd.read_csv(PROD_DIR / "table_variance_decomposition.csv")

    fig_specs = [
        ("fig1_multiverse_overview_forest", lambda p: fig1_multiverse_overview(t_main, p)),
        ("fig2_janus_vibration_of_effects", lambda p: fig2_janus_vibration(all_df, p)),
        ("fig3_variance_decomposition_all9", lambda p: fig3_variance_decomposition(t_vd, p)),
        ("fig4_vitc_diet_vs_serum_spec_curve", lambda p: fig4_vitc_triangulation_spec_curves(all_df, p)),
        ("fig5_nco_calibration_and_survey_bias", lambda p: fig5_nco_and_survey_bias(t_main, t_nco, p)),
    ]

    hashes = {}
    for name, fn in fig_specs:
        prefix = FIG_DIR / name
        print(f"[Gate 5 Figures] Generating {name}.png/.pdf...", flush=True)
        fn(prefix)
        for ext in (".png", ".pdf"):
            fp = Path(str(prefix) + ext)
            hashes[str(fp.relative_to(PROJECT_ROOT))] = sha256_file(fp)

    # Record figure hashes into FIGURES_MANIFEST.json
    manifest_p = FIG_DIR / "FIGURES_MANIFEST.json"
    manifest_p.write_text(json.dumps({"figures_sha256": hashes}, indent=2), encoding="utf-8")
    print(f"[Gate 5 Figures] Done! Generated {len(fig_specs)} publication figures (PNG + PDF).", flush=True)


if __name__ == "__main__":
    main()
