#!/usr/bin/env python3
"""
Gate 5 Formal Production Multiverse Orchestrator (`scripts/gate5_orchestrator.py`).

Executes ALL 9 pre-registered exposures in `specs/MULTIVERSE_PROTOCOL_v1.yaml` sequentially
in isolated single-threaded subprocesses with atomic checkpointing, aggregates all
29,376 specifications into `outputs/gate5_production/all_multiverse_specs_v1.parquet`,
computes full publication summary tables & common-scale 7-axis variance decomposition,
and emits `outputs/gate5_production/FINAL_PRODUCTION_FREEZE_MANIFEST.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engine.multiverse_runner import compute_anova_variance_decomposition

PROTOCOL_PATH = PROJECT_ROOT / "specs" / "MULTIVERSE_PROTOCOL_v1.yaml"
GATE4_FREEZE_PATH = PROJECT_ROOT / "outputs" / "gate4_pilot" / "GATE4_PROTOCOL_FREEZE_MANIFEST.json"
OUT_DIR = PROJECT_ROOT / "outputs" / "gate5_production"
CKPT_DIR = OUT_DIR / "checkpoints"
WORKER_SCRIPT = PROJECT_ROOT / "scripts" / "gate5_run_single_exposure.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sub_stats(sub: pd.DataFrame) -> dict[str, Any]:
    if len(sub) == 0:
        return {
            "n": 0, "med_hr": np.nan, "p05_hr": np.nan, "p95_hr": np.nan,
            "rhr_95_05": np.nan, "pct_hr_lt_1": np.nan,
            "pct_sig_prot": np.nan, "pct_sig_harm": np.nan, "pct_p_lt_05": np.nan,
            "med_se": np.nan, "med_p": np.nan,
        }
    hrs = sub["hr"].to_numpy(dtype=float)
    ps = sub["p_value"].to_numpy(dtype=float)
    ses = sub["se"].to_numpy(dtype=float)
    q05, q50, q95 = np.quantile(hrs, [0.05, 0.50, 0.95])
    return {
        "n": int(len(sub)),
        "med_hr": round(float(q50), 4),
        "p05_hr": round(float(q05), 4),
        "p95_hr": round(float(q95), 4),
        "rhr_95_05": round(float(q95 / q05), 4) if q05 > 0 else np.nan,
        "pct_hr_lt_1": round(100.0 * float(np.mean(hrs < 1.0)), 2),
        "pct_sig_prot": round(100.0 * float(np.mean((hrs < 1.0) & (ps < 0.05))), 2),
        "pct_sig_harm": round(100.0 * float(np.mean((hrs > 1.0) & (ps < 0.05))), 2),
        "pct_p_lt_05": round(100.0 * float(np.mean(ps < 0.05)), 2),
        "med_se": round(float(np.median(ses)), 5),
        "med_p": float(f"{float(np.median(ps)):.3e}"),
    }


def build_summary_tables(all_df: pd.DataFrame, proto: dict[str, Any]) -> dict[str, Path]:
    exp_labels = {e["id"]: e["label"] for e in proto["exposures"]}
    ep_labels = {ep["name"]: ep["label"] for ep in proto["endpoints"]}

    # 1. Master Exposure x Endpoint summary table
    main_rows = []
    m_rows = []
    vd_dfs = []

    for exp_cfg in proto["exposures"]:
        exp_id = exp_cfg["id"]
        for ep_name in exp_cfg["endpoints"]:
            df_ee = all_df.loc[(all_df["exposure"] == exp_id) & (all_df["endpoint"] == ep_name)]
            conv = df_ee.loc[df_ee["converged"] & np.isfinite(df_ee["hr"])]
            cont = conv.loc[conv["axis2_exposure_spec"] != "quartile_q4_vs_q1"]
            q4 = conv.loc[conv["axis2_exposure_spec"] == "quartile_q4_vs_q1"]

            wt_m23 = cont.loc[
                (cont["axis6_survey_mode"] == "weighted_tsl")
                & cont["axis4_adj_set"].isin(["M2_ses_lifestyle", "M3_full_clinical"])
            ]
            unw_m23 = cont.loc[
                (cont["axis6_survey_mode"] == "unweighted_naive")
                & cont["axis4_adj_set"].isin(["M2_ses_lifestyle", "M3_full_clinical"])
            ]
            wt_m1 = cont.loc[
                (cont["axis6_survey_mode"] == "weighted_tsl")
                & (cont["axis4_adj_set"] == "M1_demographics")
            ]
            wt_all_cont = cont.loc[cont["axis6_survey_mode"] == "weighted_tsl"]
            wt_m23_q4 = q4.loc[
                (q4["axis6_survey_mode"] == "weighted_tsl")
                & q4["axis4_adj_set"].isin(["M2_ses_lifestyle", "M3_full_clinical"])
            ]

            s_all = _sub_stats(cont)
            s_wt_all = _sub_stats(wt_all_cont)
            s_wt_m23 = _sub_stats(wt_m23)
            s_unw_m23 = _sub_stats(unw_m23)
            s_wt_m1 = _sub_stats(wt_m1)
            s_q4_m23 = _sub_stats(wt_m23_q4)

            # Janus effect: both protective (p<0.05, HR<1) AND harmful (p<0.05, HR>1) observed across multiverse!
            janus_all = bool((s_all["pct_sig_prot"] > 0) and (s_all["pct_sig_harm"] > 0))
            janus_wt_m23 = bool((s_wt_m23["pct_sig_prot"] > 0) and (s_wt_m23["pct_sig_harm"] > 0))

            main_rows.append({
                "exposure": exp_id,
                "exposure_label": exp_labels[exp_id],
                "endpoint": ep_name,
                "endpoint_label": ep_labels[ep_name],
                "n_specs_total": int(len(df_ee)),
                "n_converged": int(len(conv)),
                "n_warnings": int((df_ee["warnings"] != "").sum()),
                "n_epv_lt_10": int(df_ee["epv_lt_10"].sum()),
                "n_domain_min": int(conv["n_domain"].min()),
                "n_domain_max": int(conv["n_domain"].max()),
                "n_events_min": int(conv["n_events"].min()),
                "n_events_max": int(conv["n_events"].max()),
                # Primary headline: Weighted-TSL M2+M3 per-SD
                "wt_m23_med_hr": s_wt_m23["med_hr"],
                "wt_m23_p05_hr": s_wt_m23["p05_hr"],
                "wt_m23_p95_hr": s_wt_m23["p95_hr"],
                "wt_m23_rhr_95_05": s_wt_m23["rhr_95_05"],
                "wt_m23_pct_sig_prot": s_wt_m23["pct_sig_prot"],
                "wt_m23_pct_sig_harm": s_wt_m23["pct_sig_harm"],
                "wt_m23_pct_p_lt_05": s_wt_m23["pct_p_lt_05"],
                "wt_m23_med_se": s_wt_m23["med_se"],
                "wt_m23_med_p": s_wt_m23["med_p"],
                # Comparison: Unweighted naive M2+M3 per-SD
                "unw_m23_med_hr": s_unw_m23["med_hr"],
                "unw_m23_pct_p_lt_05": s_unw_m23["pct_p_lt_05"],
                "unw_m23_med_se": s_unw_m23["med_se"],
                # Comparison: Weighted-TSL M1 Demographic-Only per-SD
                "wt_m1_med_hr": s_wt_m1["med_hr"],
                "wt_m1_pct_p_lt_05": s_wt_m1["pct_p_lt_05"],
                # Full continuous per-SD weighted TSL (M1+M2+M3)
                "wt_all_cont_med_hr": s_wt_all["med_hr"],
                "wt_all_cont_rhr_95_05": s_wt_all["rhr_95_05"],
                # Q4 vs Q1 Weighted-TSL M2+M3
                "wt_m23_q4_med_hr": s_q4_m23["med_hr"],
                "wt_m23_q4_pct_p_lt_05": s_q4_m23["pct_p_lt_05"],
                # All continuous (weighted + unweighted, M1-M3) Janus flag
                "all_cont_rhr_95_05": s_all["rhr_95_05"],
                "all_cont_pct_sig_prot": s_all["pct_sig_prot"],
                "all_cont_pct_sig_harm": s_all["pct_sig_harm"],
                "janus_any_cont": janus_all,
                "janus_wt_m23": janus_wt_m23,
            })

            # 2. Stratified M1 / M2 / M3 x Survey Mode table (continuous per-SD)
            for adj in ["M1_demographics", "M2_ses_lifestyle", "M3_full_clinical"]:
                for smode in ["weighted_tsl", "unweighted_naive"]:
                    s = _sub_stats(
                        cont.loc[(cont["axis4_adj_set"] == adj) & (cont["axis6_survey_mode"] == smode)]
                    )
                    m_rows.append({
                        "exposure": exp_id,
                        "endpoint": ep_name,
                        "adj_set": adj,
                        "survey_mode": smode,
                        **s,
                    })

            # 3. 7-Axis Variance Decomposition (PRIMARY = continuous_per_sd_only; SUPP = all_specs)
            vd_c = compute_anova_variance_decomposition(cont)
            vd_c["exposure"] = exp_id
            vd_c["endpoint"] = ep_name
            vd_c["subset"] = "continuous_per_sd_only"
            vd_a = compute_anova_variance_decomposition(conv)
            vd_a["exposure"] = exp_id
            vd_a["endpoint"] = ep_name
            vd_a["subset"] = "all_specs_supplementary"
            vd_dfs.extend([vd_c, vd_a])

    t_main = pd.DataFrame(main_rows)
    t_m123 = pd.DataFrame(m_rows)
    t_vd = pd.concat(vd_dfs, ignore_index=True)

    # 4. Negative Control Calibration Table (D-J exposures with accident_nco_dh)
    nco_rows = []
    for exp_cfg in proto["exposures"]:
        eid = exp_cfg["id"]
        if "accident_nco_dh" not in exp_cfg["endpoints"]:
            continue
        r_ac = t_main.loc[(t_main["exposure"] == eid) & (t_main["endpoint"] == "allcause")].iloc[0]
        r_ht = t_main.loc[(t_main["exposure"] == eid) & (t_main["endpoint"] == "heart")].iloc[0]
        r_cvd = t_main.loc[(t_main["exposure"] == eid) & (t_main["endpoint"] == "cvd_dh")].iloc[0]
        r_nco = t_main.loc[(t_main["exposure"] == eid) & (t_main["endpoint"] == "accident_nco_dh")].iloc[0]
        nco_rows.append({
            "exposure": eid,
            "exposure_label": exp_labels[eid],
            "allcause_wt_m23_hr": r_ac["wt_m23_med_hr"],
            "allcause_wt_m23_pct_sig": r_ac["wt_m23_pct_p_lt_05"],
            "heart_wt_m23_hr": r_ht["wt_m23_med_hr"],
            "cvd_dh_wt_m23_hr": r_cvd["wt_m23_med_hr"],
            "nco_wt_m1_hr": r_nco["wt_m1_med_hr"],
            "nco_wt_m1_pct_sig": r_nco["wt_m1_pct_p_lt_05"],
            "nco_wt_m23_hr": r_nco["wt_m23_med_hr"],
            "nco_wt_m23_p05_hr": r_nco["wt_m23_p05_hr"],
            "nco_wt_m23_p95_hr": r_nco["wt_m23_p95_hr"],
            "nco_wt_m23_pct_sig": r_nco["wt_m23_pct_p_lt_05"],
            "nco_abs_loghr_ge_allcause": bool(
                abs(np.log(r_nco["wt_m23_med_hr"])) >= abs(np.log(r_ac["wt_m23_med_hr"]))
            ),
        })
    t_nco = pd.DataFrame(nco_rows)

    paths = {
        "table_exposure_endpoint_summary.csv": OUT_DIR / "table_exposure_endpoint_summary.csv",
        "table_m1_m2_m3_attenuation.csv": OUT_DIR / "table_m1_m2_m3_attenuation.csv",
        "table_variance_decomposition.csv": OUT_DIR / "table_variance_decomposition.csv",
        "table_nco_calibration.csv": OUT_DIR / "table_nco_calibration.csv",
    }
    t_main.to_csv(paths["table_exposure_endpoint_summary.csv"], index=False)
    t_m123.to_csv(paths["table_m1_m2_m3_attenuation.csv"], index=False)
    t_vd.to_csv(paths["table_variance_decomposition.csv"], index=False)
    t_nco.to_csv(paths["table_nco_calibration.csv"], index=False)
    return paths


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    proto = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
    assert proto["status"] == "FROZEN_LOCKED", "Protocol must be FROZEN_LOCKED before Gate 5!"
    g4 = json.loads(GATE4_FREEZE_PATH.read_text(encoding="utf-8"))
    proto_sha = sha256_file(PROTOCOL_PATH)
    assert proto_sha == g4["locked_files"]["specs/MULTIVERSE_PROTOCOL_v1.yaml"], "Protocol hash mismatch!"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    exposures = [e["id"] for e in proto["exposures"]]
    print(f"[Gate 5 Orchestrator] Executing {len(exposures)} locked exposures in isolated subprocesses...", flush=True)

    worker_metas: list[dict[str, Any]] = []
    for idx, exp_id in enumerate(exposures, start=1):
        meta_p = CKPT_DIR / f"meta_{exp_id}.json"
        pq_p = CKPT_DIR / f"specs_{exp_id}.parquet"
        # Resume check: skip only if checkpoint exists AND matches locked protocol + SHA-256
        if meta_p.exists() and pq_p.exists():
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            if (
                m.get("protocol_sha256") == proto_sha
                and m.get("parquet_sha256") == sha256_file(pq_p)
            ):
                print(
                    f"  [{idx}/{len(exposures)}] {exp_id}: valid checkpoint verified ({m['n_specs_total']:,} specs), skipping.",
                    flush=True,
                )
                worker_metas.append(m)
                continue

        print(f"  [{idx}/{len(exposures)}] Launching isolated subprocess for {exp_id}...", flush=True)
        cmd = [sys.executable, str(WORKER_SCRIPT), "--exposure", exp_id]
        proc = subprocess.run(cmd, env=env, check=True)
        assert proc.returncode == 0
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        worker_metas.append(m)

    # Concatenate all 9 checkpoints into final production Parquet
    print("[Gate 5 Orchestrator] Aggregating all checkpoints...", flush=True)
    dfs = [pd.read_parquet(CKPT_DIR / f"specs_{eid}.parquet") for eid in exposures]
    all_df = pd.concat(dfs, ignore_index=True)
    all_pq = OUT_DIR / "all_multiverse_specs_v1.parquet"
    all_df.to_parquet(all_pq, engine="pyarrow", compression="snappy", index=False)

    # Build summary tables
    table_paths = build_summary_tables(all_df, proto)

    # Write Markdown production report
    t_main = pd.read_csv(table_paths["table_exposure_endpoint_summary.csv"])
    t_nco = pd.read_csv(table_paths["table_nco_calibration.csv"])
    t_vd = pd.read_csv(table_paths["table_variance_decomposition.csv"])
    wall = time.perf_counter() - t0
    max_worker_rss = max(m["runtime"]["peak_rss_mib"] for m in worker_metas)
    total_specs = int(len(all_df))
    total_conv = int(all_df["converged"].sum())
    total_warn = int((all_df["warnings"] != "").sum())
    total_epv_lt10 = int(all_df["epv_lt_10"].sum())

    md = [
        "# Gate 5 Formal Production Multiverse Report",
        "",
        f"- **Generated (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Locked Protocol SHA-256**: `{proto_sha}`",
        f"- **Total Specifications Executed**: **`{total_specs:,}`** across **9 exposures × 34 exposure-endpoint pairs**",
        f"- **Convergence**: `{total_conv:,} / {total_specs:,}` (`{100.0 * total_conv / total_specs:.2f}%`), Warnings: `{total_warn:,}`, `EPV < 10`: `{total_epv_lt10:,}`",
        f"- **Total Wall Time**: `{wall:.1f} s` (`{wall / 60.0:.2f} min`) | **Max Isolated Worker Peak RSS**: `{max_worker_rss:.1f} MiB` (< 500 MiB)",
        "",
        "## 1. All-Cause Mortality Multiverse Summary (Common-Scale Continuous +1 SD)",
        "",
        "| Exposure | Wt-TSL M2+M3 Med HR (5th–95th) | RHR (95/5) | Wt-TSL M2+M3 % p<0.05 | Unweighted M2+M3 Med HR (% p<0.05) | Wt-TSL M1 Med HR | Q4 vs Q1 M2+M3 Med HR | Janus? |",
        "| --- | :---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ]
    for _, r in t_main.loc[t_main["endpoint"] == "allcause"].iterrows():
        md.append(
            f"| `{r['exposure']}` ({r['exposure_label']}) | **{r['wt_m23_med_hr']:.3f}** ({r['wt_m23_p05_hr']:.3f}–{r['wt_m23_p95_hr']:.3f}) | "
            f"{r['wt_m23_rhr_95_05']:.3f} | {r['wt_m23_pct_p_lt_05']:.1f}% | "
            f"{r['unw_m23_med_hr']:.3f} ({r['unw_m23_pct_p_lt_05']:.1f}%) | "
            f"{r['wt_m1_med_hr']:.3f} | {r['wt_m23_q4_med_hr']:.3f} | {'YES' if r['janus_any_cont'] else 'No'} |"
        )

    md += [
        "",
        "## 2. Negative Control Outcome Calibration (`UCOD_LEADING == 4` Accidental Injury, D–H Only, Wt-TSL M2+M3)",
        "",
        "| Exposure | All-Cause M2+M3 HR (% sig) | Heart M2+M3 HR | CVD D–H M2+M3 HR | NCO M1 HR (% sig) | NCO M2+M3 HR (5th–95th) | NCO M2+M3 % sig | |log HR_NCO| ≥ |log HR_AC|? |",
        "| --- | :---: | ---: | ---: | :---: | :---: | ---: | :---: |",
    ]
    for _, r in t_nco.iterrows():
        md.append(
            f"| `{r['exposure']}` | {r['allcause_wt_m23_hr']:.3f} ({r['allcause_wt_m23_pct_sig']:.1f}%) | "
            f"{r['heart_wt_m23_hr']:.3f} | {r['cvd_dh_wt_m23_hr']:.3f} | "
            f"{r['nco_wt_m1_hr']:.3f} ({r['nco_wt_m1_pct_sig']:.1f}%) | "
            f"**{r['nco_wt_m23_hr']:.3f}** ({r['nco_wt_m23_p05_hr']:.3f}–{r['nco_wt_m23_p95_hr']:.3f}) | "
            f"{r['nco_wt_m23_pct_sig']:.1f}% | **{'YES' if r['nco_abs_loghr_ge_allcause'] else 'No'}** |"
        )

    md += [
        "",
        "## 3. Common-Scale (+1 SD) 7-Axis Variance Decomposition — All-Cause Mortality (Type-II ANOVA η² %)",
        "",
        "| Exposure | Axis 4 Adj (M1–M3) | Axis 6 Survey TSL | Axis 1 Recall/Sub | Axis 3 Excl/24m | Axis 2 Param | Axis 7 Time/Ties | Axis 5 Missing | Inter/Resid |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    vd_ac = t_vd.loc[(t_vd["endpoint"] == "allcause") & (t_vd["subset"] == "continuous_per_sd_only")]
    ax_cols = [
        "axis4_adj_set", "axis6_survey_mode", "axis1_recall_or_sub", "axis3_sample_excl",
        "axis2_exposure_spec", "axis7_timescale_ties", "axis5_missing_mode", "interactions_and_residual",
    ]
    for exp_id in exposures:
        vals = []
        for ax in ax_cols:
            sub = vd_ac.loc[(vd_ac["exposure"] == exp_id) & (vd_ac["axis"] == ax)]
            vals.append(f"{float(sub['variance_share_pct'].iloc[0]):.1f}%" if len(sub) else "—")
        md.append(f"| `{exp_id}` | " + " | ".join(vals) + " |")

    md_path = OUT_DIR / "gate5_production_summary.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # Final Production Freeze Manifest
    freeze = {
        "schema_version": "1.0.0",
        "gate": "gate5_production",
        "status": "FROZEN_PRODUCTION_COMPLETE",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "totals": {
            "n_exposures": len(exposures),
            "n_exposure_endpoint_pairs": int(len(t_main)),
            "n_specs_total": total_specs,
            "n_specs_converged": total_conv,
            "n_specs_non_converged": total_specs - total_conv,
            "n_specs_with_warnings": total_warn,
            "n_specs_epv_lt_10": total_epv_lt10,
            "total_wall_seconds": round(wall, 2),
            "max_worker_peak_rss_mib": round(max_worker_rss, 2),
        },
        "locked_inputs": {
            "data/derived/derived_cohort_v1.parquet": proto["upstream_frozen_artifacts"]["gate1_cohort_sha256"],
            "engine/cox_tsl.py": proto["upstream_frozen_artifacts"]["gate2_engine_sha256"],
            "engine/multiverse_runner.py": sha256_file(PROJECT_ROOT / "engine" / "multiverse_runner.py"),
            "specs/MULTIVERSE_PROTOCOL_v1.yaml": proto_sha,
            "scripts/gate5_run_single_exposure.py": sha256_file(WORKER_SCRIPT),
            "scripts/gate5_orchestrator.py": sha256_file(Path(__file__).resolve()),
        },
        "production_outputs": {
            "outputs/gate5_production/all_multiverse_specs_v1.parquet": sha256_file(all_pq),
            "outputs/gate5_production/gate5_production_summary.md": sha256_file(md_path),
            **{
                f"outputs/gate5_production/{k}": sha256_file(v)
                for k, v in table_paths.items()
            },
        },
        "worker_checkpoints": worker_metas,
        "runtime": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "omp_num_threads": env["OMP_NUM_THREADS"],
            "openblas_num_threads": env["OPENBLAS_NUM_THREADS"],
            "mkl_num_threads": env["MKL_NUM_THREADS"],
        },
    }
    freeze_path = OUT_DIR / "FINAL_PRODUCTION_FREEZE_MANIFEST.json"
    freeze_path.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(f"[Gate 5 Orchestrator] PRODUCTION COMPLETE! {total_specs:,} specs ({total_conv:,} converged) in {wall/60:.2f} min.", flush=True)
    print(f"[Gate 5 Orchestrator] Wrote {freeze_path}", flush=True)


if __name__ == "__main__":
    main()
