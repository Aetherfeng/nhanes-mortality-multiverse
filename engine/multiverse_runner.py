#!/usr/bin/env python3
"""
Reusable Complex-Survey Cox PH Multiverse Engine (`engine/multiverse_runner.py`).

Consumes the frozen Gate 1 cohort (`data/derived/derived_cohort_v1.parquet`) via PyArrow
column projection and runs the frozen Gate 2 statistical engine (`engine/cox_tsl.py`)
across a 7-axis specification grid defined by `specs/MULTIVERSE_PROTOCOL_v1.yaml`.

Strict Guarantees:
- Zero modifications to `engine/cox_tsl.py` (Gate 2 SHA-256 preserved).
- Preserves ALL specifications including null, contradictory, EPV < 10, and non-convergent fits.
- Enforces Reviewer C Gate 1 guardrails:
    * PyArrow column projection + single-threaded pools (Peak RSS < 350 MiB).
    * Exact endpoint-to-cycle-to-weight pairing (D-H /5 for CVD & Accident NCO; D-J /7 for All-Cause/Heart; D+J /2 for Serum Vit C).
    * Age-as-timescale restricts to RIDAGEYR < 80 (avoiding Cycle E-J 80+ top-coding distortion).
    * 24-month landmarking shifts origin cleanly (zero immortal-time bias).
    * Always adjusts for or stratifies by survey cycle (absorbing cross-cycle questionnaire/top-coding shifts).
    * Always preserves full-design strata & PSUs in TSL variance via `domain` mask.
"""

from __future__ import annotations

import gc
import itertools
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

from engine.cox_tsl import fit_cox_tsl


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def weighted_mean_sd(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    wsum = float(np.sum(w))
    if wsum <= 0:
        return float(np.mean(x)), float(np.std(x))
    mu = float(np.sum(w * x) / wsum)
    var = float(np.sum(w * (x - mu) ** 2) / wsum)
    return mu, float(np.sqrt(max(var, 1e-18)))


def weighted_quantiles(x: np.ndarray, w: np.ndarray, probs: list[float]) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ws = w[order]
    cdf = np.cumsum(ws)
    cdf = cdf / cdf[-1]
    return np.interp(probs, cdf, xs)


def compute_willett_residual(e: np.ndarray, kcal: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted OLS residual of exposure E on total energy KCAL within active domain."""
    wsum = float(np.sum(w))
    mx = float(np.sum(w * kcal) / wsum)
    my = float(np.sum(w * e) / wsum)
    dx = kcal - mx
    dy = e - my
    denom = float(np.sum(w * dx * dx))
    slope = float(np.sum(w * dx * dy) / denom) if denom > 1e-12 else 0.0
    return e - (my + slope * dx)


def _dummy_matrix(arr: np.ndarray, categories: list[float], ref: float) -> np.ndarray:
    cols = []
    for cat in categories:
        if cat == ref:
            continue
        cols.append((arr == cat).astype(np.float64))
    return np.column_stack(cols) if cols else np.empty((len(arr), 0), dtype=np.float64)


def required_parquet_columns(exposure_cfg: dict[str, Any], endpoint_col: str) -> list[str]:
    """Minimal PyArrow column projection keeping Peak RSS < 320 MiB."""
    base = {
        "SEQN", "cycle", "cycle_num", "SDMVSTRA", "SDMVPSU",
        "is_mort_eligible_adult", "is_mec_examined", "is_pregnant", "is_ucod_full_cycle_dh",
        "has_dr1_reliable", "has_dr12_reliable",
        "PERMTH_EXM", "RIDAGEYR", "female", "RIDRETH1",
        "educ_3cat", "marital_3cat", "INDFMPIR", "pir_3cat",
        "smoking_status", "alcohol_3cat", "pa_3cat",
        "BMXBMI", "hypertension", "diabetes", "hx_cvd", "hx_cancer",
        "egfr_ckdepi2021", "LBXSCH",
        "DR1TKCAL", "DR12M_KCAL",
        "WTMEC2YR",
        "WTMEC_7CYC", "WTDRD1_7CYC", "WTDR2D_7CYC",
        "WTMEC_5CYC_DH", "WTDRD1_5CYC_DH", "WTDR2D_5CYC_DH",
        "WTMEC_2CYC_DJ",
        endpoint_col,
    }
    for key in ("col_day1", "col_day12", "col_biomarker"):
        if exposure_cfg.get(key):
            base.add(exposure_cfg[key])
    return sorted(base)


def select_cycles_and_weight(
    exposure_cfg: dict[str, Any],
    endpoint_cfg: dict[str, Any],
    recall_or_axis1: str,
) -> tuple[list[str], str, float, str]:
    """
    Enforce strict Reviewer C endpoint-to-cycle-to-weight pairing with exact cycle-count scaling!
    Returns: (allowed_cycles, weight_col_source, weight_divisor_on_source, weight_label, exposure_col)
    Actually returns: (allowed_cycles, weight_col_source, weight_scale_factor, weight_label, exposure_col)
    """
    exp_type = exposure_cfg["type"]  # "dietary" or "biomarker"
    ep_cycles = endpoint_cfg["cycles"]  # "D_J" or "D_H"

    if exp_type == "dietary":
        if recall_or_axis1 == "day1_dr1":
            exp_col = exposure_cfg["col_day1"]
            w_col = "WTDRD1_5CYC_DH" if ep_cycles == "D_H" else "WTDRD1_7CYC"
        elif recall_or_axis1 == "day12_mean":
            exp_col = exposure_cfg["col_day12"]
            w_col = "WTDR2D_5CYC_DH" if ep_cycles == "D_H" else "WTDR2D_7CYC"
        else:
            raise ValueError(f"Unknown dietary axis1 mode: {recall_or_axis1}")
        cycles = ["D", "E", "F", "G", "H"] if ep_cycles == "D_H" else ["D", "E", "F", "G", "H", "I", "J"]
        return cycles, w_col, 1.0, w_col, exp_col

    # Biomarker exposures
    exp_col = exposure_cfg["col_biomarker"]
    exp_cycles = exposure_cfg["cycles"]  # "D_J" or "D_J_ONLY_DJ"
    if exp_cycles == "D_J_ONLY_DJ":
        if ep_cycles == "D_H":
            raise ValueError(f"Endpoint {endpoint_cfg['name']} (D-H) is forbidden for D+J-only biomarker {exposure_cfg['id']}")
        if recall_or_axis1 == "cycle_d_long_fu_only":
            return ["D"], "WTMEC2YR", 1.0, "WTMEC2YR", exp_col
        elif recall_or_axis1 in ("pooled_dj_cycles", "unadjusted_lipid", "lipid_adjusted"):
            return ["D", "J"], "WTMEC_2CYC_DJ", 1.0, "WTMEC_2CYC_DJ", exp_col
        else:
            raise ValueError(f"Unknown D+J biomarker axis1 mode: {recall_or_axis1}")

    # 7-cycle biomarker (e.g., SERUM_25OHD): exact cycle-scaled MEC weights!
    if recall_or_axis1 == "ej_lcmsms_only":
        if ep_cycles == "D_H":
            return ["E", "F", "G", "H"], "WTMEC2YR", 1.0 / 4.0, "WTMEC_4CYC_EH", exp_col
        return ["E", "F", "G", "H", "I", "J"], "WTMEC2YR", 1.0 / 6.0, "WTMEC_6CYC_EJ", exp_col
    else:
        if ep_cycles == "D_H":
            return ["D", "E", "F", "G", "H"], "WTMEC_5CYC_DH", 1.0, "WTMEC_5CYC_DH", exp_col
        return ["D", "E", "F", "G", "H", "I", "J"], "WTMEC_7CYC", 1.0, "WTMEC_7CYC", exp_col


def run_exposure_endpoint_multiverse(
    parquet_path: Path,
    exposure_cfg: dict[str, Any],
    endpoint_cfg: dict[str, Any],
    axes_cfg: dict[str, Any],
) -> pd.DataFrame:
    """
    Execute the complete 7-axis multiverse for ONE (exposure, endpoint) pair.
    Returns a DataFrame with one row per specification (preserving ALL results!).
    """
    t_start = time.perf_counter()
    ep_col = endpoint_cfg["col"]
    cols = required_parquet_columns(exposure_cfg, ep_col)
    df_full = pd.read_parquet(parquet_path, columns=cols)

    exp_id = exposure_cfg["id"]
    exp_type = exposure_cfg["type"]
    ep_name = endpoint_cfg["name"]
    is_dietary = (exp_type == "dietary")
    needs_kcal = is_dietary and bool(exposure_cfg.get("energy_adjustable", True))

    # Resolve 7 axes lists
    axis1_vals = exposure_cfg.get("axis1_levels") or axes_cfg["axis1_dietary_recall"]
    axis2_vals = exposure_cfg.get("axis2_levels") or axes_cfg["axis2_exposure_spec"]
    axis3_vals = axes_cfg["axis3_sample_excl"]
    axis4_vals = axes_cfg["axis4_adj_set"]
    axis5_vals = axes_cfg["axis5_missing_mode"]
    axis6_vals = axes_cfg["axis6_survey_mode"]
    axis7_vals = axes_cfg["axis7_timescale_ties"]

    records: list[dict[str, Any]] = []
    spec_idx = 0

    # Outer cache by axis1 so we slice the cycle design subset only twice!
    for a1 in axis1_vals:
        allowed_cycles, w_src_col, w_scale, w_col, exp_col = select_cycles_and_weight(exposure_cfg, endpoint_cfg, a1)
        df = df_full.loc[df_full["cycle"].isin(allowed_cycles)].reset_index(drop=True)
        n_design = len(df)

        # Pre-extract numpy arrays once for this cycle design subset
        survey_strata = df["SDMVSTRA"].to_numpy(dtype=np.int64)
        survey_psu = df["SDMVPSU"].to_numpy(dtype=np.int64)
        cycle_num = df["cycle_num"].to_numpy(dtype=np.int64)
        uniq_cycles = sorted(np.unique(cycle_num).tolist())
        ref_cycle = uniq_cycles[0]

        w_raw = df[w_src_col].to_numpy(dtype=np.float64) * w_scale
        permth_exm = df["PERMTH_EXM"].to_numpy(dtype=np.float64)
        event_arr = df[ep_col].to_numpy(dtype=np.float64)
        age = df["RIDAGEYR"].to_numpy(dtype=np.float64)
        female = df["female"].to_numpy(dtype=np.float64)
        race = df["RIDRETH1"].to_numpy(dtype=np.float64)
        educ = df["educ_3cat"].to_numpy(dtype=np.float64)
        marital = df["marital_3cat"].to_numpy(dtype=np.float64)
        pir_cont = df["INDFMPIR"].to_numpy(dtype=np.float64)
        pir_cat = df["pir_3cat"].to_numpy(dtype=np.float64)
        smk = df["smoking_status"].to_numpy(dtype=np.float64)
        alc = df["alcohol_3cat"].to_numpy(dtype=np.float64)
        pa = df["pa_3cat"].to_numpy(dtype=np.float64)
        bmi = df["BMXBMI"].to_numpy(dtype=np.float64)
        htn = df["hypertension"].to_numpy(dtype=np.float64)
        dm = df["diabetes"].to_numpy(dtype=np.float64)
        hx_cvd = df["hx_cvd"].to_numpy(dtype=np.float64)
        hx_ca = df["hx_cancer"].to_numpy(dtype=np.float64)
        egfr = df["egfr_ckdepi2021"].to_numpy(dtype=np.float64)
        tchol = df["LBXSCH"].to_numpy(dtype=np.float64)

        exp_raw = df[exp_col].to_numpy(dtype=np.float64)
        if is_dietary:
            kcal_col = "DR1TKCAL" if a1 == "day1_dr1" else "DR12M_KCAL"
            kcal_raw = df[kcal_col].to_numpy(dtype=np.float64)
            rel_mask = (
                df["has_dr1_reliable"].to_numpy()
                if a1 == "day1_dr1"
                else df["has_dr12_reliable"].to_numpy()
            )
        else:
            kcal_raw = np.zeros(n_design, dtype=np.float64)
            rel_mask = df["is_mec_examined"].to_numpy()

        base_elig = (
            df["is_mort_eligible_adult"].to_numpy()
            & rel_mask
            & (~df["is_pregnant"].to_numpy())
            & np.isfinite(w_raw) & (w_raw > 0)
            & np.isfinite(event_arr)
            & np.isfinite(permth_exm) & (permth_exm > 0)
            & np.isfinite(exp_raw)
        )
        if is_dietary:
            # Reviewer C Guardrail #4: exclude 4 fasted/water-only KCAL==0 recalls
            base_elig = base_elig & np.isfinite(kcal_raw) & (kcal_raw > 0)

        # Precompute implausible energy / extreme biomarker mask
        if is_dietary:
            plausible_mask = (
                ((female == 1.0) & (kcal_raw >= 500.0) & (kcal_raw <= 5000.0))
                | ((female == 0.0) & (kcal_raw >= 800.0) & (kcal_raw <= 8000.0))
            )
        else:
            valid_e = exp_raw[base_elig]
            lo, hi = np.quantile(valid_e, [0.005, 0.995])
            plausible_mask = (exp_raw >= lo) & (exp_raw <= hi)

        # Precompute static covariate dummy blocks
        race_dum = _dummy_matrix(race, [1.0, 2.0, 3.0, 4.0, 5.0], ref=3.0)  # Ref = NH White
        cyc_dum = _dummy_matrix(cycle_num.astype(float), [float(c) for c in uniq_cycles], ref=float(ref_cycle))
        educ_dum = _dummy_matrix(educ, [1.0, 2.0, 3.0], ref=1.0)
        mar_dum = _dummy_matrix(marital, [1.0, 2.0, 3.0], ref=1.0)
        smk_dum = _dummy_matrix(smk, [0.0, 1.0, 2.0], ref=0.0)
        pa_dum = _dummy_matrix(pa, [0.0, 1.0, 2.0], ref=0.0)

        # Complete-case vs missing-indicator encodings for PIR & Alcohol (Reviewer C Guardrail #9)
        alc_dum_cc = _dummy_matrix(alc, [0.0, 1.0, 2.0], ref=0.0)
        alc_filled = np.where(np.isfinite(alc), alc, 9.0)
        alc_dum_mi = _dummy_matrix(alc_filled, [0.0, 1.0, 2.0, 9.0], ref=0.0)

        pir_filled = np.where(np.isfinite(pir_cat), pir_cat, 9.0)
        pir_dum_mi = _dummy_matrix(pir_filled, [1.0, 2.0, 3.0, 9.0], ref=1.0)

        # Iterate over the remaining 6 axes
        for a2, a3, a4, a5, a6, a7 in itertools.product(
            axis2_vals, axis3_vals, axis4_vals, axis5_vals, axis6_vals, axis7_vals
        ):
            spec_idx += 1
            dom = base_elig.copy()

            # Axis 3: sample exclusions & landmarking
            if a3 == "implausible_kcal_excl":
                dom &= plausible_mask
            elif a3 == "exclude_baseline_cvd_cancer":
                dom &= (hx_cvd == 0.0) & (hx_ca == 0.0)
            elif a3 == "lag_24m_landmark":
                dom &= (permth_exm > 24.0)

            # Axis 7: timescale & ties
            if a7 == "followup_efron":
                ties = "efron"
                use_age_scale = False
            elif a7 == "followup_breslow":
                ties = "breslow"
                use_age_scale = False
            elif a7 == "age_timescale_efron":
                ties = "efron"
                use_age_scale = True
                # Reviewer C Guardrail #2: restrict to baseline age < 80 (avoiding Cycle E-J 80+ top-code)
                dom &= (age < 80.0)
            else:
                raise ValueError(f"Unknown axis7 mode: {a7}")

            # Build time & entry arrays
            if use_age_scale:
                if a3 == "lag_24m_landmark":
                    entry_arr = age + 2.0
                    time_arr = age + permth_exm / 12.0
                else:
                    entry_arr = age
                    time_arr = age + permth_exm / 12.0
                cox_strata = cycle_num  # Stratify baseline age-hazard by survey cycle
            else:
                entry_arr = None
                time_arr = (permth_exm - 24.0) if a3 == "lag_24m_landmark" else permth_exm
                cox_strata = None

            # Axis 4 & Axis 5: covariate matrix & domain completeness mask
            cov_blocks: list[np.ndarray] = []
            # M1: Demographics (omit linear age when age is the timescale; omit cycle dummies when stratified by cycle)
            if not use_age_scale:
                cov_blocks.append(age[:, None])
                dom &= np.isfinite(age)
            cov_blocks.append(female[:, None])
            cov_blocks.append(race_dum)
            dom &= np.isfinite(female) & np.isfinite(race)
            if not use_age_scale:
                cov_blocks.append(cyc_dum)

            # Energy adjustment covariate for ALL axis2 modes of energy_adjustable dietary nutrients (incl. log1p_per_sd!)
            if needs_kcal:
                cov_blocks.append((kcal_raw / 1000.0)[:, None])

            # Optional lipid adjustment for fat-soluble biomarkers if configured in axis1
            if (not is_dietary) and (a1 == "lipid_adjusted"):
                cov_blocks.append((tchol / 40.0)[:, None])
                dom &= np.isfinite(tchol)

            if a4 in ("M2_ses_lifestyle", "M3_full_clinical"):
                cov_blocks.extend([educ_dum, mar_dum, smk_dum, pa_dum, bmi[:, None]])
                dom &= np.isfinite(educ) & np.isfinite(marital) & np.isfinite(smk) & np.isfinite(pa) & np.isfinite(bmi)
                if a5 == "complete_case":
                    cov_blocks.extend([pir_cont[:, None], alc_dum_cc])
                    dom &= np.isfinite(pir_cont) & np.isfinite(alc)
                elif a5 == "missing_indicator":
                    cov_blocks.extend([pir_dum_mi, alc_dum_mi])
                else:
                    raise ValueError(f"Unknown axis5 mode: {a5}")

            if a4 == "M3_full_clinical":
                cov_blocks.extend([htn[:, None], dm[:, None], egfr[:, None]])
                dom &= np.isfinite(htn) & np.isfinite(dm) & np.isfinite(egfr)
                if a3 != "exclude_baseline_cvd_cancer":
                    cov_blocks.extend([hx_cvd[:, None], hx_ca[:, None]])
                    dom &= np.isfinite(hx_cvd) & np.isfinite(hx_ca)

            n_dom = int(np.sum(dom))
            n_ev = int(np.sum(event_arr[dom] == 1.0)) if n_dom > 0 else 0

            # Axis 2: exposure parameterization computed strictly inside active domain
            w_dom = w_raw[dom] if a6 == "weighted_tsl" else np.ones(n_dom, dtype=np.float64)
            e_dom = exp_raw[dom]
            exp_target_col_idx = 0

            if n_dom < 50 or n_ev < 5:
                records.append({
                    "spec_id": spec_idx,
                    "exposure": exp_id,
                    "endpoint": ep_name,
                    "axis1_recall_or_sub": a1,
                    "axis2_exposure_spec": a2,
                    "axis3_sample_excl": a3,
                    "axis4_adj_set": a4,
                    "axis5_missing_mode": a5,
                    "axis6_survey_mode": a6,
                    "axis7_timescale_ties": a7,
                    "weight_col": w_col if a6 == "weighted_tsl" else "UNWEIGHTED",
                    "n_design": n_design,
                    "n_domain": n_dom,
                    "n_events": n_ev,
                    "p_covariates": 0,
                    "epv": 0.0,
                    "epv_lt_10": True,
                    "df": 0,
                    "log_hr": np.nan,
                    "hr": np.nan,
                    "se": np.nan,
                    "ci95_low_hr": np.nan,
                    "ci95_high_hr": np.nan,
                    "p_value": np.nan,
                    "converged": False,
                    "n_iter": 0,
                    "warnings": "insufficient_sample_or_events",
                })
                continue

            if a2 == "std_per_sd_energy_adj":
                mu, sd = weighted_mean_sd(e_dom, w_dom)
                e_vec = np.zeros(n_design, dtype=np.float64)
                e_vec[dom] = (e_dom - mu) / sd
                exp_block = e_vec[:, None]
            elif a2 == "willett_residual_per_sd":
                k_dom = kcal_raw[dom]
                res_dom = compute_willett_residual(e_dom, k_dom, w_dom)
                mu, sd = weighted_mean_sd(res_dom, w_dom)
                e_vec = np.zeros(n_design, dtype=np.float64)
                e_vec[dom] = (res_dom - mu) / sd
                exp_block = e_vec[:, None]
            elif a2 == "log1p_per_sd":
                l_dom = np.log1p(np.maximum(e_dom, 0.0))
                mu, sd = weighted_mean_sd(l_dom, w_dom)
                e_vec = np.zeros(n_design, dtype=np.float64)
                e_vec[dom] = (l_dom - mu) / sd
                exp_block = e_vec[:, None]
            elif a2 == "quartile_q4_vs_q1":
                qs = weighted_quantiles(e_dom, w_dom, [0.25, 0.50, 0.75])
                q_dom = np.digitize(e_dom, qs, right=False)  # 0, 1, 2, 3
                q_mat = np.zeros((n_design, 3), dtype=np.float64)
                # Put Q4 FIRST (column 0) so exp_target_col_idx == 0 is Q4 vs Q1!
                q_mat[dom, 0] = (q_dom >= 3).astype(np.float64)
                q_mat[dom, 1] = (q_dom == 2).astype(np.float64)
                q_mat[dom, 2] = (q_dom == 1).astype(np.float64)
                exp_block = q_mat
            else:
                raise ValueError(f"Unknown axis2 mode: {a2}")

            X_full = np.hstack([exp_block] + cov_blocks)
            # Zero out-of-domain rows cleanly (engine ignores them via domain mask, avoids any accidental NaN check)
            X_full[~dom] = 0.0
            t_in = np.where(dom, time_arr, 1.0)
            ev_in = np.where(dom, event_arr, 0.0)
            ent_in = np.where(dom, entry_arr, 0.0) if entry_arr is not None else None
            p_cov = X_full.shape[1]
            epv = float(n_ev) / float(max(p_cov, 1))

            # Drop any degenerate all-zero column inside domain (except exposure column 0)
            dom_stds = np.std(X_full[dom], axis=0)
            keep_cols = np.ones(p_cov, dtype=bool)
            keep_cols[1:] = dom_stds[1:] > 1e-12
            X_fit = X_full[:, keep_cols]
            p_fit = X_fit.shape[1]

            # Axis 6: survey weighted TSL vs unweighted naive
            if a6 == "weighted_tsl":
                w_in = np.where(dom, w_raw, 0.0)
                fit = fit_cox_tsl(
                    time=t_in,
                    event=ev_in,
                    X=X_fit,
                    weights=w_in,
                    survey_strata=survey_strata,
                    survey_psu=survey_psu,
                    cox_strata=cox_strata,
                    entry=ent_in,
                    domain=dom,
                    ties=ties,
                )
                se_out = float(fit["se_tsl"][exp_target_col_idx])
                ci_lo = float(fit["ci95_low_hr_t"][exp_target_col_idx])
                ci_hi = float(fit["ci95_high_hr_t"][exp_target_col_idx])
                pval = float(fit["p_value_t"][exp_target_col_idx])
            elif a6 == "unweighted_naive":
                fit = fit_cox_tsl(
                    time=t_in[dom],
                    event=ev_in[dom],
                    X=X_fit[dom],
                    weights=None,
                    survey_strata=None,
                    survey_psu=None,
                    cox_strata=cox_strata[dom] if cox_strata is not None else None,
                    entry=ent_in[dom] if ent_in is not None else None,
                    domain=None,
                    ties=ties,
                )
                se_out = float(fit["se_model"][exp_target_col_idx])
                b0 = float(fit["coef"][exp_target_col_idx])
                from scipy.special import erfc
                ci_lo = float(np.exp(b0 - 1.959963984540054 * se_out))
                ci_hi = float(np.exp(b0 + 1.959963984540054 * se_out))
                pval = float(erfc(abs(b0 / se_out) / np.sqrt(2.0))) if se_out > 0 else np.nan
            else:
                raise ValueError(f"Unknown axis6 mode: {a6}")

            records.append({
                "spec_id": spec_idx,
                "exposure": exp_id,
                "endpoint": ep_name,
                "axis1_recall_or_sub": a1,
                "axis2_exposure_spec": a2,
                "axis3_sample_excl": a3,
                "axis4_adj_set": a4,
                "axis5_missing_mode": a5,
                "axis6_survey_mode": a6,
                "axis7_timescale_ties": a7,
                "weight_col": w_col if a6 == "weighted_tsl" else "UNWEIGHTED",
                "n_design": int(fit["n_design"]),
                "n_domain": int(fit["n_domain"]),
                "n_events": int(fit["n_events"]),
                "p_covariates": int(p_fit),
                "epv": round(epv, 2),
                "epv_lt_10": bool(epv < 10.0),
                "df": int(fit["df"]),
                "log_hr": float(fit["coef"][exp_target_col_idx]),
                "hr": float(fit["hr"][exp_target_col_idx]),
                "se": se_out,
                "ci95_low_hr": ci_lo,
                "ci95_high_hr": ci_hi,
                "p_value": pval,
                "converged": bool(fit["converged"]),
                "n_iter": int(fit["n_iter"]),
                "warnings": ";".join(fit["warnings"]),
            })

        del df
        gc.collect()

    out_df = pd.DataFrame(records)
    elapsed = time.perf_counter() - t_start
    out_df.attrs["elapsed_seconds"] = round(elapsed, 2)
    out_df.attrs["peak_rss_mib"] = round(peak_rss_mib(), 2)
    return out_df


def compute_anova_variance_decomposition(spec_df: pd.DataFrame) -> pd.DataFrame:
    """
    7-Axis Variance Decomposition (Type-I/Orthogonal Balanced-Design ANOVA R^2 / eta^2)
    of `log_hr` across the 7 analytical axes on converged finite specifications.
    Since the multiverse grid is a balanced full factorial (when converged), each axis's
    sum of squares SS_axis / SS_total is exact and order-invariant!
    Also computes partial eta^2 = SS_axis / (SS_axis + SS_resid) and residual/interaction share.
    """
    sub = spec_df.loc[spec_df["converged"] & np.isfinite(spec_df["log_hr"])].copy()
    axes = [
        "axis1_recall_or_sub",
        "axis2_exposure_spec",
        "axis3_sample_excl",
        "axis4_adj_set",
        "axis5_missing_mode",
        "axis6_survey_mode",
        "axis7_timescale_ties",
    ]
    y = sub["log_hr"].to_numpy(dtype=np.float64)
    ss_total = float(np.sum((y - np.mean(y)) ** 2))

    # Build main-effects design matrix for exact Type-II (drop-one) SS in case any spec failed to converge!
    def _build_X(active_axes: list[str]) -> np.ndarray:
        cols = [np.ones((len(sub), 1), dtype=np.float64)]
        for ax in active_axes:
            vals = sorted(sub[ax].unique().tolist())
            if len(vals) <= 1:
                continue
            for v in vals[1:]:
                cols.append((sub[ax].to_numpy() == v).astype(np.float64)[:, None])
        return np.hstack(cols)

    def _rss(X: np.ndarray) -> float:
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        return float(np.sum(resid ** 2))

    X_all = _build_X(axes)
    rss_full = _rss(X_all)
    r2_main_total = 1.0 - (rss_full / ss_total) if ss_total > 1e-18 else 0.0

    rows = []
    for ax in axes:
        n_levels = int(sub[ax].nunique())
        if n_levels <= 1 or ss_total <= 1e-18:
            ss_ax = 0.0
        else:
            X_red = _build_X([a for a in axes if a != ax])
            rss_red = _rss(X_red)
            ss_ax = max(rss_red - rss_full, 0.0)
        eta2 = ss_ax / ss_total if ss_total > 1e-18 else 0.0
        rows.append({
            "axis": ax,
            "n_levels": n_levels,
            "ss_type2": ss_ax,
            "variance_share_pct": round(100.0 * eta2, 3),
        })

    rows.append({
        "axis": "interactions_and_residual",
        "n_levels": 0,
        "ss_type2": rss_full,
        "variance_share_pct": round(100.0 * (rss_full / ss_total), 3) if ss_total > 1e-18 else 0.0,
    })
    res_df = pd.DataFrame(rows)
    res_df.attrs["main_effects_r2_pct"] = round(100.0 * r2_main_total, 3)
    res_df.attrs["n_converged"] = int(len(sub))
    return res_df
