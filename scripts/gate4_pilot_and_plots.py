#!/usr/bin/env python3
"""
Gate 4 Small-Scale Real-Data Pilot (`NUT_FIBE`, 7-axis multiverse across All-Cause, Heart,
Composite CVD D-H, and Accidental Injury NCO D-H) + Publication-Grade Pilot Figures.

Outputs inside `outputs/gate4_pilot/`:
  - pilot_NUT_FIBE_specs.parquet        (all 3,456 specifications preserved verbatim)
  - pilot_variance_decomp.csv           (7-axis Type-II ANOVA R^2 / eta^2 across endpoints)
  - pilot_summary.json & pilot_summary.md
  - pilot_spec_curve_NUT_FIBE_allcause.png/.pdf
  - pilot_variance_decomp_NUT_FIBE.png/.pdf
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engine.multiverse_runner import (
    compute_anova_variance_decomposition,
    peak_rss_mib,
    run_exposure_endpoint_multiverse,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "gate4_pilot"
PROTOCOL_PATH = PROJECT_ROOT / "specs" / "MULTIVERSE_PROTOCOL_v1.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_endpoint(df_ep: pd.DataFrame, endpoint_name: str) -> dict[str, Any]:
    conv = df_ep.loc[df_ep["converged"] & np.isfinite(df_ep["hr"])]
    cont = conv.loc[conv["axis2_exposure_spec"] != "quartile_q4_vs_q1"]
    q4 = conv.loc[conv["axis2_exposure_spec"] == "quartile_q4_vs_q1"]
    wt = cont.loc[cont["axis6_survey_mode"] == "weighted_tsl"]

    def _stats(sub: pd.DataFrame) -> dict[str, Any]:
        if len(sub) == 0:
            return {"n": 0}
        hrs = sub["hr"].to_numpy()
        ps = sub["p_value"].to_numpy()
        return {
            "n": int(len(sub)),
            "median_hr": round(float(np.median(hrs)), 4),
            "p05_hr": round(float(np.quantile(hrs, 0.05)), 4),
            "p95_hr": round(float(np.quantile(hrs, 0.95)), 4),
            "min_hr": round(float(np.min(hrs)), 4),
            "max_hr": round(float(np.max(hrs)), 4),
            "rhr_95_05": round(float(np.quantile(hrs, 0.95) / np.quantile(hrs, 0.05)), 4),
            "pct_hr_lt_1": round(100.0 * float(np.mean(hrs < 1.0)), 2),
            "pct_sig_protective": round(100.0 * float(np.mean((hrs < 1.0) & (ps < 0.05))), 2),
            "pct_sig_harmful": round(100.0 * float(np.mean((hrs > 1.0) & (ps < 0.05))), 2),
            "pct_p_lt_05": round(100.0 * float(np.mean(ps < 0.05)), 2),
            "median_p": float(f"{np.median(ps):.3e}"),
            "pct_epv_lt_10": round(100.0 * float(sub["epv_lt_10"].mean()), 2),
        }

    return {
        "endpoint": endpoint_name,
        "n_total_specs": int(len(df_ep)),
        "n_converged": int(len(conv)),
        "n_non_converged": int(len(df_ep) - len(conv)),
        "n_with_warnings": int((df_ep["warnings"] != "").sum()),
        "n_epv_lt_10": int(df_ep["epv_lt_10"].sum()),
        "n_events_min_max": [int(conv["n_events"].min()), int(conv["n_events"].max())] if len(conv) else [0, 0],
        "n_domain_min_max": [int(conv["n_domain"].min()), int(conv["n_domain"].max())] if len(conv) else [0, 0],
        "all_converged": _stats(conv),
        "continuous_per_sd": _stats(cont),
        "continuous_per_sd_weighted_tsl": _stats(wt),
        "quartile_q4_vs_q1": _stats(q4),
    }


def plot_pilot_spec_curve(df_ep: pd.DataFrame, out_prefix: Path) -> None:
    """
    Publication-grade Specification Curve (Top: sorted HR + 95% CI; Bottom: 7-axis decision dashboard)
    for Dietary Fiber (NUT_FIBE) -> All-Cause Mortality (continuous per-SD specifications for common HR scale,
    plus annotation of Q4 vs Q1 summary!).
    """
    sub = df_ep.loc[
        df_ep["converged"]
        & np.isfinite(df_ep["hr"])
        & (df_ep["axis2_exposure_spec"] != "quartile_q4_vs_q1")
    ].sort_values("hr", kind="mergesort").reset_index(drop=True)

    n = len(sub)
    x = np.arange(1, n + 1)
    hrs = sub["hr"].to_numpy()
    lo = sub["ci95_low_hr"].to_numpy()
    hi = sub["ci95_high_hr"].to_numpy()
    sig_prot = (hrs < 1.0) & (sub["p_value"].to_numpy() < 0.05)
    sig_harm = (hrs > 1.0) & (sub["p_value"].to_numpy() < 0.05)

    colors = np.where(sig_prot, "#1b6ca8", np.where(sig_harm, "#c0392b", "#7f8c8d"))

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig = plt.figure(figsize=(11.5, 8.8), dpi=300)
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.45], hspace=0.12)

    # Top panel: Specification Curve
    ax_top = fig.add_subplot(gs[0])
    ax_top.fill_between(x, lo, hi, color="#bdd7ee", alpha=0.38, linewidth=0, label="95% CI envelope")
    ax_top.axhline(1.0, color="#2c3e50", linestyle="--", linewidth=1.0, zorder=2, label="Null (HR = 1.0)")
    ax_top.scatter(x[sig_prot], hrs[sig_prot], c="#1b6ca8", s=8, zorder=3, edgecolors="none", label="Sig. protective (p < 0.05)")
    if np.any(sig_harm):
        ax_top.scatter(x[sig_harm], hrs[sig_harm], c="#c0392b", s=8, zorder=3, edgecolors="none", label="Sig. harmful (p < 0.05)")
    nonsig = (~sig_prot) & (~sig_harm)
    ax_top.scatter(x[nonsig], hrs[nonsig], c="#7f8c8d", s=8, zorder=3, edgecolors="none", label="Non-significant (p ≥ 0.05)")

    med_hr = float(np.median(hrs))
    q05, q95 = float(np.quantile(hrs, 0.05)), float(np.quantile(hrs, 0.95))
    ax_top.axhline(med_hr, color="#1b6ca8", linestyle=":", linewidth=1.2, alpha=0.9, label=f"Median HR = {med_hr:.3f}")
    ax_top.text(
        n * 0.015, min(1.13, max(1.09, hi.max() * 1.03)),
        f"N = {n} per-SD specs | Median HR = {med_hr:.3f} (5th–95th: {q05:.3f}–{q95:.3f}) | "
        f"{100.0 * sig_prot.mean():.1f}% sig. protective",
        fontsize=8.5, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#bdc3c7", alpha=0.92),
    )
    ax_top.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#dcdde1", fontsize=7.8, ncol=2)
    ax_top.set_ylabel("Hazard Ratio (per +1 SD Fiber)")
    ax_top.set_title(
        "Gate 4 Pilot Specification Curve: Dietary Fiber (NUT_FIBE) & All-Cause Mortality (NHANES D–J, 2005–2018)",
        fontweight="bold", pad=10,
    )
    ax_top.set_xlim(-5, n + 6)
    ax_top.set_ylim(max(0.55, lo.min() * 0.95), min(1.16, max(1.11, hi.max() * 1.06)))
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.grid(axis="y", linestyle=":", alpha=0.4)

    # Bottom panel: 7-axis decision matrix
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    decision_rows = [
        ("Recall: Day 1 (DR1)", "axis1_recall_or_sub", "day1_dr1", "#2e86ab"),
        ("Recall: Day 1+2 Mean", "axis1_recall_or_sub", "day12_mean", "#2e86ab"),
        ("Spec: Std Energy-Adj", "axis2_exposure_spec", "std_per_sd_energy_adj", "#5e60ce"),
        ("Spec: Willett Residual", "axis2_exposure_spec", "willett_residual_per_sd", "#5e60ce"),
        ("Excl: Base Non-Preg", "axis3_sample_excl", "base_nonpreg_tpos", "#2a9d8f"),
        ("Excl: Plausible kcal", "axis3_sample_excl", "implausible_kcal_excl", "#2a9d8f"),
        ("Excl: No CVD/Cancer", "axis3_sample_excl", "exclude_baseline_cvd_cancer", "#2a9d8f"),
        ("Excl: 24-mo Landmark", "axis3_sample_excl", "lag_24m_landmark", "#2a9d8f"),
        ("Adj: M1 Demographics", "axis4_adj_set", "M1_demographics", "#e76f51"),
        ("Adj: M2 SES+Lifestyle", "axis4_adj_set", "M2_ses_lifestyle", "#e76f51"),
        ("Adj: M3 Full Clinical", "axis4_adj_set", "M3_full_clinical", "#e76f51"),
        ("Missing: Complete-Case", "axis5_missing_mode", "complete_case", "#8d99ae"),
        ("Missing: Indicator Cat", "axis5_missing_mode", "missing_indicator", "#8d99ae"),
        ("Survey: Weighted TSL", "axis6_survey_mode", "weighted_tsl", "#d62828"),
        ("Survey: Unweighted", "axis6_survey_mode", "unweighted_naive", "#d62828"),
        ("Time: Follow-up Efron", "axis7_timescale_ties", "followup_efron", "#6a4c93"),
        ("Time: Follow-up Breslow", "axis7_timescale_ties", "followup_breslow", "#6a4c93"),
        ("Time: Age-Scale Efron", "axis7_timescale_ties", "age_timescale_efron", "#6a4c93"),
    ]

    y_pos = np.arange(len(decision_rows))[::-1]
    for idx, (label, col, val, col_hex) in enumerate(decision_rows):
        mask = sub[col].to_numpy() == val
        ax_bot.scatter(x[mask], np.full(mask.sum(), y_pos[idx]), color=col_hex, s=5, marker="|", linewidths=0.9)

    # Subtle group separators
    for sep_y in [15.5, 13.5, 9.5, 6.5, 4.5, 2.5]:
        ax_bot.axhline(sep_y, color="#dcdde1", linewidth=0.7)

    ax_bot.set_yticks(y_pos)
    ax_bot.set_yticklabels([r[0] for r in decision_rows], fontsize=8.0)
    ax_bot.set_xlabel("Specifications Ranked by Hazard Ratio (Ascending)")
    ax_bot.set_ylim(-0.8, len(decision_rows) - 0.2)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.20, right=0.97, top=0.93, bottom=0.07)
    fig.savefig(str(out_prefix) + ".png", dpi=300)
    fig.savefig(str(out_prefix) + ".pdf")
    plt.close(fig)


def plot_pilot_variance_decomp(vd_df: pd.DataFrame, out_prefix: Path) -> None:
    """Stacked horizontal bar chart of 7-axis ANOVA Variance Decomposition across all 4 pilot endpoints."""
    axis_order = [
        ("axis4_adj_set", "Covariate Adjustment (M1–M3)", "#e76f51"),
        ("axis2_exposure_spec", "Exposure Parameterization", "#5e60ce"),
        ("axis3_sample_excl", "Sample Exclusions / 24m Lag", "#2a9d8f"),
        ("axis6_survey_mode", "Survey Weighting / TSL", "#d62828"),
        ("axis1_recall_or_sub", "Recall Window (DR1 vs DR1+2)", "#2e86ab"),
        ("axis7_timescale_ties", "Timescale & Ties", "#6a4c93"),
        ("axis5_missing_mode", "Missing Data Handling", "#8d99ae"),
        ("interactions_and_residual", "Interactions & Residual", "#bdc3c7"),
    ]
    ep_order = [
        ("allcause", "All-Cause\n(D–J)"),
        ("heart", "Heart Disease\n(D–J, UCOD=1)"),
        ("cvd_dh", "Composite CVD\n(D–H, UCOD=1,5)"),
        ("accident_nco_dh", "Accidental NCO\n(D–H, UCOD=4)"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    y = np.arange(len(ep_order))[::-1]
    left = np.zeros(len(ep_order))

    for ax_key, ax_label, color in axis_order:
        vals = []
        for ep_key, _ in ep_order:
            row = vd_df.loc[(vd_df["endpoint"] == ep_key) & (vd_df["axis"] == ax_key)]
            vals.append(float(row["variance_share_pct"].iloc[0]) if len(row) else 0.0)
        vals_arr = np.array(vals)
        ax.barh(y, vals_arr, left=left, height=0.56, label=ax_label, color=color, edgecolor="white", linewidth=0.5)
        for i, v in enumerate(vals_arr):
            if v >= 7.5:
                ax.text(
                    left[i] + v / 2.0, y[i], f"{v:.1f}%",
                    ha="center", va="center", fontsize=8.0, color="white" if color != "#bdc3c7" else "#2c3e50",
                    fontweight="bold",
                )
        left += vals_arr

    ax.set_yticks(y)
    ax.set_yticklabels([e[1] for e in ep_order], fontsize=9.0)
    ax.set_xlabel("Share of Variance in Log-HR Explained (Type-II ANOVA η², %)")
    ax.set_xlim(0, 102)
    ax.set_title(
        "Gate 4 Pilot Variance Decomposition: Common-Scale Continuous (+1 SD) Dietary Fiber Specifications",
        fontweight="bold", pad=12,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False, fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.4)

    fig.subplots_adjust(left=0.17, right=0.97, top=0.88, bottom=0.26)
    fig.savefig(str(out_prefix) + ".png", dpi=300)
    fig.savefig(str(out_prefix) + ".pdf")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proto = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))

    # Verify frozen Gate 1 & Gate 2 SHA-256 hashes before running pilot!
    cohort_path = PROJECT_ROOT / proto["upstream_frozen_artifacts"]["gate1_cohort_parquet"]
    engine_path = PROJECT_ROOT / proto["upstream_frozen_artifacts"]["gate2_engine_py"]
    assert sha256_file(cohort_path) == proto["upstream_frozen_artifacts"]["gate1_cohort_sha256"], "Gate 1 cohort hash mismatch!"
    assert sha256_file(engine_path) == proto["upstream_frozen_artifacts"]["gate2_engine_sha256"], "Gate 2 engine hash mismatch!"

    pilot_id = proto["pilot_exposure_id"]
    exp_cfg = next(e for e in proto["exposures"] if e["id"] == pilot_id)
    ep_map = {ep["name"]: ep for ep in proto["endpoints"]}

    all_dfs: list[pd.DataFrame] = []
    vd_dfs: list[pd.DataFrame] = []
    ep_summaries: list[dict[str, Any]] = []

    pilot_pq = OUT_DIR / "pilot_NUT_FIBE_specs.parquet"
    vd_csv = OUT_DIR / "pilot_variance_decomp.csv"
    if "--plots-only" in sys.argv and pilot_pq.exists():
        print("[Gate 4 Pilot] Regenerating plots & summaries from frozen pilot_NUT_FIBE_specs.parquet...", flush=True)
        pilot_df = pd.read_parquet(pilot_pq)
        for ep_name in exp_cfg["endpoints"]:
            df_ep = pilot_df.loc[pilot_df["endpoint"] == ep_name]
            ep_summaries.append(summarize_endpoint(df_ep, ep_name))
            vd_all = compute_anova_variance_decomposition(df_ep)
            vd_all["endpoint"] = ep_name
            vd_all["subset"] = "all_specs"
            vd_cont = compute_anova_variance_decomposition(
                df_ep.loc[df_ep["axis2_exposure_spec"] != "quartile_q4_vs_q1"]
            )
            vd_cont["endpoint"] = ep_name
            vd_cont["subset"] = "continuous_per_sd_only"
            vd_dfs.extend([vd_all, vd_cont])
    else:
        print(f"[Gate 4 Pilot] Running 7-axis multiverse for {pilot_id} across {len(exp_cfg['endpoints'])} endpoints...", flush=True)
        for ep_name in exp_cfg["endpoints"]:
            ep_cfg = ep_map[ep_name]
            df_ep = run_exposure_endpoint_multiverse(cohort_path, exp_cfg, ep_cfg, proto["axes"])
            all_dfs.append(df_ep)
            summ = summarize_endpoint(df_ep, ep_name)
            ep_summaries.append(summ)

            vd_all = compute_anova_variance_decomposition(df_ep)
            vd_all["endpoint"] = ep_name
            vd_all["subset"] = "all_specs"
            vd_cont = compute_anova_variance_decomposition(
                df_ep.loc[df_ep["axis2_exposure_spec"] != "quartile_q4_vs_q1"]
            )
            vd_cont["endpoint"] = ep_name
            vd_cont["subset"] = "continuous_per_sd_only"
            vd_dfs.extend([vd_all, vd_cont])

            s_wt = summ["continuous_per_sd_weighted_tsl"]
            print(
                f"  {ep_name:16s} | specs={summ['n_converged']}/{summ['n_total_specs']} "
                f"| events={summ['n_events_min_max'][0]}..{summ['n_events_min_max'][1]} "
                f"| wt-TSL per-SD med HR={s_wt['median_hr']:.3f} ({s_wt['p05_hr']:.3f}-{s_wt['p95_hr']:.3f}) "
                f"| p<0.05={s_wt['pct_p_lt_05']:.1f}% | EPV<10={summ['n_epv_lt_10']} "
                f"| {df_ep.attrs['elapsed_seconds']}s | RSS={df_ep.attrs['peak_rss_mib']:.1f} MiB",
                flush=True,
            )
        pilot_df = pd.concat(all_dfs, ignore_index=True)
        pilot_df.to_parquet(pilot_pq, engine="pyarrow", compression="snappy", index=False)

    vd_df = pd.concat(vd_dfs, ignore_index=True)
    vd_df.to_csv(vd_csv, index=False)

    # Generate publication-grade pilot figures (PRIMARY variance decomposition = common-scale continuous_per_sd_only!)
    plot_pilot_spec_curve(
        pilot_df.loc[pilot_df["endpoint"] == "allcause"],
        OUT_DIR / "pilot_spec_curve_NUT_FIBE_allcause",
    )
    plot_pilot_variance_decomp(
        vd_df.loc[vd_df["subset"] == "continuous_per_sd_only"],
        OUT_DIR / "pilot_variance_decomp_NUT_FIBE",
    )

    wall = time.perf_counter() - t0
    rss = peak_rss_mib()
    summary = {
        "gate": "gate4_pilot",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pilot_exposure": pilot_id,
        "protocol_path": "specs/MULTIVERSE_PROTOCOL_v1.yaml",
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "gate1_cohort_sha256_verified": sha256_file(cohort_path),
        "gate2_engine_sha256_verified": sha256_file(engine_path),
        "pilot_parquet_sha256": sha256_file(pilot_pq),
        "total_specifications_run": int(len(pilot_df)),
        "total_converged": int(pilot_df["converged"].sum()),
        "endpoint_summaries": ep_summaries,
        "runtime": {
            "wall_seconds": round(wall, 2),
            "peak_rss_mib": round(rss, 2),
            "python_version": sys.version,
            "platform": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        },
    }
    summ_json = OUT_DIR / "pilot_summary.json"
    summ_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Gate 4 Small-Scale Real-Data Pilot Report (`NUT_FIBE` Dietary Fiber)",
        "",
        f"- **Generated (UTC)**: `{summary['created_utc']}`",
        f"- **Total Specifications Run**: `{len(pilot_df):,}` (`{int(pilot_df['converged'].sum()):,}` converged, `{int((~pilot_df['converged']).sum())}` non-converged)",
        f"- **Runtime / Peak RSS**: `{wall:.2f} s` | `{rss:.1f} MiB` (< 500 MiB)",
        f"- **Pilot Parquet**: `outputs/gate4_pilot/pilot_NUT_FIBE_specs.parquet` (SHA-256: `{summary['pilot_parquet_sha256']}`)",
        "",
        "## Endpoint Summary (Weighted TSL Continuous per +1 SD Fiber & Q4 vs Q1)",
        "",
        "| Endpoint | Specs (Conv) | Events (min–max) | Wt-TSL per-SD Med HR (5th–95th) | RHR (95/5) | % p<0.05 (Prot) | Q4 vs Q1 Med HR | EPV<10 Specs |",
        "| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for s in ep_summaries:
        wt = s["continuous_per_sd_weighted_tsl"]
        q4 = s["quartile_q4_vs_q1"]
        md.append(
            f"| `{s['endpoint']}` | {s['n_converged']}/{s['n_total_specs']} | "
            f"{s['n_events_min_max'][0]}–{s['n_events_min_max'][1]} | "
            f"**{wt['median_hr']:.3f}** ({wt['p05_hr']:.3f}–{wt['p95_hr']:.3f}) | "
            f"{wt['rhr_95_05']:.3f} | {wt['pct_p_lt_05']:.1f}% ({wt['pct_sig_protective']:.1f}%) | "
            f"{q4['median_hr']:.3f} | {s['n_epv_lt_10']} |"
        )

    md += [
        "",
        "## Primary Variance Decomposition (`continuous_per_sd_only`, Common +1 SD Scale, Type-II ANOVA η² %)",
        "",
        "> *Note*: Using common-scale continuous (+1 SD) specifications avoids scale-mixing distortion from combining +1 SD and Q4-vs-Q1 (~2.7 SD) contrasts. Full `all_specs` sensitivity is preserved in `pilot_variance_decomp.csv`.",
        "",
        "| Axis | All-Cause | Heart (D–J) | CVD (D–H) | Accident NCO (D–H) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    vd_cont_only = vd_df.loc[vd_df["subset"] == "continuous_per_sd_only"]
    for ax_name in vd_cont_only["axis"].unique():
        vals = []
        for ep in ["allcause", "heart", "cvd_dh", "accident_nco_dh"]:
            r = vd_cont_only.loc[(vd_cont_only["endpoint"] == ep) & (vd_cont_only["axis"] == ax_name)]
            vals.append(f"{float(r['variance_share_pct'].iloc[0]):.1f}%")
        md.append(f"| `{ax_name}` | " + " | ".join(vals) + " |")

    (OUT_DIR / "pilot_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Gate 4 Pilot] COMPLETE in {wall:.2f}s | Peak RSS = {rss:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
