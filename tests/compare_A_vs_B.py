#!/usr/bin/env python3
"""
Gate 2 Neutral Comparator: Developer A (engine/cox_tsl.py) vs Independent Auditor B
(auditor_b/ref_cox_reference.py).

Strict Governance:
1. Enforces static AST isolation check (auditor_b/ has ZERO imports from engine/ and vice versa).
2. Evaluates identical synthetic and real-NHANES benchmarks across unweighted, weighted,
   Breslow, Efron, Cox-stratified, left-truncated (age-as-timescale), and domain-preserving
   PSU-clustered TSL models.
3. Checks exact Charter tolerances:
     - Log-HR (coef):          max |diff| < 1e-6
     - SE (model, linwei, TSL): max rel diff < 1e-5
     - 95% CI (HR) & p-values: max |diff| < 1e-5
     - Benchmark speed (A):    < 50 ms for N=30,000, p=10 weighted Cox TSL fit
     - Peak RSS (A):           < 350 MiB
4. Emits machine-readable PASS/FAIL JSON + Markdown report, and writes
   engine/ENGINE_FREEZE_MANIFEST.json ONLY when 100% of checks PASS.
"""

from __future__ import annotations

import ast
import gc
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

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from auditor_b.ref_cox_reference import fit_cox_reference
from engine.cox_tsl import fit_cox_tsl

OUT_DIR = PROJECT_ROOT / "outputs" / "gate2_engine"
FREEZE_PATH = PROJECT_ROOT / "engine" / "ENGINE_FREEZE_MANIFEST.json"

TOL_COEF_ABS = 1e-6
TOL_SE_REL = 1e-5
TOL_CI_P_ABS = 1e-5
TOL_RESID_ABS = 1e-6
SPEED_LIMIT_MS = 50.0
RSS_LIMIT_MIB = 350.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def check_ast_isolation() -> dict[str, Any]:
    """Verify auditor_b/ never imports engine/ and engine/ never imports auditor_b/."""
    violations: list[str] = []

    def _scan_dir(folder: Path, forbidden_prefix: str) -> None:
        for py in sorted(folder.glob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == forbidden_prefix or alias.name.startswith(forbidden_prefix + "."):
                            violations.append(f"{py.name} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == forbidden_prefix or mod.startswith(forbidden_prefix + "."):
                        violations.append(f"{py.name} imports from {mod}")

    _scan_dir(PROJECT_ROOT / "auditor_b", "engine")
    _scan_dir(PROJECT_ROOT / "engine", "auditor_b")
    return {"passed": len(violations) == 0, "violations": violations}


def make_synthetic_survey(
    n: int,
    p: int,
    seed: int,
    heavy_ties: bool = True,
    unequal_weights: bool = True,
    n_strata: int = 15,
    with_3psu: bool = True,
    with_entry: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    # Strata and PSUs (2 or 3 PSUs per stratum, matching NHANES F/G)
    strata = np.repeat(np.arange(1, n_strata + 1), n // n_strata + 1)[:n]
    rng.shuffle(strata)
    psu = np.ones(n, dtype=np.int64)
    for s in range(1, n_strata + 1):
        idx = np.where(strata == s)[0]
        k_psu = 3 if (with_3psu and s % 3 == 0) else 2
        psu[idx] = rng.integers(1, k_psu + 1, size=len(idx))

    # Cluster random effect to induce genuine PSU correlation
    u_cluster = {}
    for s in range(1, n_strata + 1):
        for j in (1, 2, 3):
            u_cluster[(s, j)] = rng.normal(0.0, 0.35)
    re = np.array([u_cluster[(int(s), int(j))] for s, j in zip(strata, psu)])

    X = rng.normal(0.0, 1.0, size=(n, p))
    X[:, 0] += 0.4 * re
    beta_true = np.linspace(-0.4, 0.5, p)
    lin = X @ beta_true + 0.5 * re

    # Exponential hazard survival times + heavy censoring (~75%)
    rate = 0.015 * np.exp(lin)
    t_event = rng.exponential(scale=1.0 / rate)
    t_cens = rng.uniform(5.0, 60.0, size=n)
    raw_time = np.minimum(t_event, t_cens)
    event = (t_event <= t_cens).astype(np.float64)

    if heavy_ties:
        time = np.ceil(raw_time).astype(np.float64)
    else:
        time = np.maximum(raw_time, 1e-4)

    entry = None
    if with_entry:
        base_age = rng.uniform(20.0, 75.0, size=n)
        entry = base_age
        time = base_age + np.maximum(time / 12.0, 0.05)

    if unequal_weights:
        weights = np.exp(rng.normal(0.0, 1.1, size=n))
        weights = np.clip(weights, 0.1, 15.0)
    else:
        weights = None

    cox_strata = (strata % 4).astype(np.int64)
    return {
        "time": time,
        "event": event,
        "X": X,
        "weights": weights,
        "survey_strata": strata,
        "survey_psu": psu,
        "cox_strata": cox_strata,
        "entry": entry,
    }


def compare_case(name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    res_a = fit_cox_tsl(return_score_residuals=True, **kwargs)
    ms_a = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_b = fit_cox_reference(return_score_residuals=True, **kwargs)
    ms_b = (time.perf_counter() - t1) * 1000.0

    def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))

    def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
        aa = np.asarray(a, dtype=float)
        bb = np.asarray(b, dtype=float)
        denom = np.maximum(np.abs(bb), 1e-12)
        return float(np.max(np.abs(aa - bb) / denom))

    diff_coef = _max_abs(res_a["coef"], res_b["coef"])
    diff_hr = _max_abs(res_a["hr"], res_b["hr"])
    rel_se_model = _max_rel(res_a["se_model"], res_b["se_model"])
    rel_se_linwei = _max_rel(res_a["se_linwei"], res_b["se_linwei"])
    rel_se_tsl = _max_rel(res_a["se_tsl"], res_b["se_tsl"])
    diff_ci_t = max(
        _max_abs(res_a["ci95_low_hr_t"], res_b["ci95_low_hr_t"]),
        _max_abs(res_a["ci95_high_hr_t"], res_b["ci95_high_hr_t"]),
    )
    diff_ci_z = max(
        _max_abs(res_a["ci95_low_hr_z"], res_b["ci95_low_hr_z"]),
        _max_abs(res_a["ci95_high_hr_z"], res_b["ci95_high_hr_z"]),
    )
    diff_p_t = _max_abs(res_a["p_value_t"], res_b["p_value_t"])
    diff_p_z = _max_abs(res_a["p_value_z"], res_b["p_value_z"])
    diff_loglik = abs(float(res_a["loglik"]) - float(res_b["loglik"]))
    diff_resid = _max_abs(res_a["score_residuals"], res_b["score_residuals"])

    meta_match = (
        int(res_a["df"]) == int(res_b["df"])
        and int(res_a["n_domain"]) == int(res_b["n_domain"])
        and int(res_a["n_events"]) == int(res_b["n_events"])
        and int(res_a["n_strata_design"]) == int(res_b["n_strata_design"])
        and int(res_a["n_psu_design"]) == int(res_b["n_psu_design"])
        and bool(res_a["converged"])
        and bool(res_b["converged"])
    )

    passed = (
        meta_match
        and diff_coef < TOL_COEF_ABS
        and rel_se_model < TOL_SE_REL
        and rel_se_linwei < TOL_SE_REL
        and rel_se_tsl < TOL_SE_REL
        and diff_ci_t < TOL_CI_P_ABS
        and diff_ci_z < TOL_CI_P_ABS
        and diff_p_t < TOL_CI_P_ABS
        and diff_p_z < TOL_CI_P_ABS
        and diff_resid < TOL_RESID_ABS
    )

    return {
        "case": name,
        "ties": kwargs.get("ties", "efron"),
        "auditor_b_backend": res_b.get("backend_used", "unknown"),
        "passed": passed,
        "meta_match": meta_match,
        "n_design": int(res_a["n_design"]),
        "n_domain": int(res_a["n_domain"]),
        "n_events": int(res_a["n_events"]),
        "df": int(res_a["df"]),
        "max_abs_diff_coef": diff_coef,
        "max_abs_diff_hr": diff_hr,
        "max_rel_diff_se_model": rel_se_model,
        "max_rel_diff_se_linwei": rel_se_linwei,
        "max_rel_diff_se_tsl": rel_se_tsl,
        "max_abs_diff_ci95_hr_t": diff_ci_t,
        "max_abs_diff_ci95_hr_z": diff_ci_z,
        "max_abs_diff_p_t": diff_p_t,
        "max_abs_diff_p_z": diff_p_z,
        "abs_diff_loglik": diff_loglik,
        "max_abs_diff_score_resid": diff_resid,
        "time_a_ms": round(ms_a, 2),
        "time_b_ms": round(ms_b, 2),
    }


def benchmark_developer_a() -> dict[str, Any]:
    """Benchmark Developer A on N=30,000, p=10 weighted Cox TSL (105 strata, 214 PSUs)."""
    d = make_synthetic_survey(
        n=30000, p=10, seed=20261215, heavy_ties=True, unequal_weights=True, n_strata=105, with_3psu=True
    )
    results = {}
    for ties in ("efron", "breslow"):
        # Warmup
        _ = fit_cox_tsl(
            time=d["time"], event=d["event"], X=d["X"], weights=d["weights"],
            survey_strata=d["survey_strata"], survey_psu=d["survey_psu"], ties=ties,
        )
        times_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            r = fit_cox_tsl(
                time=d["time"], event=d["event"], X=d["X"], weights=d["weights"],
                survey_strata=d["survey_strata"], survey_psu=d["survey_psu"], ties=ties,
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(times_ms))
        results[ties] = {
            "median_ms": round(med_ms, 2),
            "min_ms": round(float(np.min(times_ms)), 2),
            "max_ms": round(float(np.max(times_ms)), 2),
            "n_iter": int(r["n_iter"]),
            "converged": bool(r["converged"]),
            "under_50ms": med_ms < SPEED_LIMIT_MS,
        }
    rss = peak_rss_mib()
    results["peak_rss_mib"] = round(rss, 2)
    results["rss_under_350_mib"] = rss < RSS_LIMIT_MIB
    results["passed"] = results["efron"]["under_50ms"] and results["breslow"]["under_50ms"] and results["rss_under_350_mib"]
    return results


def build_real_nhanes_case() -> dict[str, Any]:
    """
    Load Cycle D (2005-2006) real NHANES cohort slice via PyArrow column projection
    (N=10,348 full design; domain = non-pregnant DR1-reliable eligible adults with PERMTH_EXM > 0)
    to verify Developer A vs Auditor B on authentic NHANES ties, weights, strata, PSUs, and domain masking!
    """
    parquet_path = PROJECT_ROOT / "data" / "derived" / "derived_cohort_v1.parquet"
    cols = [
        "cycle", "SDMVSTRA", "SDMVPSU", "WTDRD1_7CYC", "PERMTH_EXM",
        "event_allcause", "is_mort_eligible_adult", "has_dr1_reliable", "is_pregnant",
        "DR1TFIBE", "DR1TKCAL", "RIDAGEYR", "female", "BMXBMI",
    ]
    df = pd.read_parquet(parquet_path, columns=cols)
    df = df.loc[df["cycle"] == "D"].reset_index(drop=True)

    domain = (
        df["is_mort_eligible_adult"].to_numpy()
        & df["has_dr1_reliable"].to_numpy()
        & (~df["is_pregnant"].to_numpy())
        & (df["PERMTH_EXM"].to_numpy(dtype=float) > 0)
        & df[["DR1TFIBE", "DR1TKCAL", "RIDAGEYR", "female", "BMXBMI"]].notna().all(axis=1).to_numpy()
    )
    # Fill out-of-domain NaNs with dummy 0 (domain=False masks them out cleanly!)
    time_arr = np.where(domain, df["PERMTH_EXM"].to_numpy(dtype=float), 1.0)
    event_arr = np.where(domain, df["event_allcause"].to_numpy(dtype=float), 0.0)
    weights_arr = np.where(domain, df["WTDRD1_7CYC"].to_numpy(dtype=float), 0.0)
    X_raw = np.column_stack([
        np.where(domain, df["DR1TFIBE"].to_numpy(dtype=float) / 10.0, 0.0),
        np.where(domain, df["DR1TKCAL"].to_numpy(dtype=float) / 1000.0, 0.0),
        np.where(domain, df["RIDAGEYR"].to_numpy(dtype=float) / 10.0, 0.0),
        np.where(domain, df["female"].to_numpy(dtype=float), 0.0),
        np.where(domain, df["BMXBMI"].to_numpy(dtype=float) / 5.0, 0.0),
    ])
    return {
        "time": time_arr,
        "event": event_arr,
        "X": X_raw,
        "weights": weights_arr,
        "survey_strata": df["SDMVSTRA"].to_numpy(dtype=np.int64),
        "survey_psu": df["SDMVPSU"].to_numpy(dtype=np.int64),
        "domain": domain,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Gate 2 Comparator] Running AST isolation check...", flush=True)
    iso = check_ast_isolation()
    print(f"  AST isolation PASS: {iso['passed']} (violations={iso['violations']})", flush=True)

    # Synthetic benchmark cases
    d_unw = make_synthetic_survey(n=1200, p=4, seed=101, heavy_ties=True, unequal_weights=False, n_strata=12)
    d_wt = make_synthetic_survey(n=1500, p=5, seed=202, heavy_ties=True, unequal_weights=True, n_strata=15)
    d_ent = make_synthetic_survey(n=1200, p=4, seed=303, heavy_ties=True, unequal_weights=True, n_strata=12, with_entry=True)
    rng_dom = np.random.default_rng(404)
    dom_mask = rng_dom.random(1500) < 0.65
    # Integer weights for exact Breslow frequency-expansion check
    rng_iw = np.random.default_rng(505)
    int_w = rng_iw.integers(1, 6, size=800).astype(np.float64)
    d_iw = make_synthetic_survey(n=800, p=3, seed=505, heavy_ties=True, unequal_weights=False, n_strata=10)

    nhanes_d = build_real_nhanes_case()

    cases: list[tuple[str, dict[str, Any]]] = [
        ("01_unweighted_breslow_phreg", {
            "time": d_unw["time"], "event": d_unw["event"], "X": d_unw["X"],
            "survey_strata": d_unw["survey_strata"], "survey_psu": d_unw["survey_psu"], "ties": "breslow",
        }),
        ("02_unweighted_efron_phreg", {
            "time": d_unw["time"], "event": d_unw["event"], "X": d_unw["X"],
            "survey_strata": d_unw["survey_strata"], "survey_psu": d_unw["survey_psu"], "ties": "efron",
        }),
        ("03_unweighted_stratified_efron_phreg", {
            "time": d_unw["time"], "event": d_unw["event"], "X": d_unw["X"],
            "cox_strata": d_unw["cox_strata"],
            "survey_strata": d_unw["survey_strata"], "survey_psu": d_unw["survey_psu"], "ties": "efron",
        }),
        ("04_unweighted_left_trunc_efron_phreg", {
            "time": d_ent["time"], "event": d_ent["event"], "X": d_ent["X"], "entry": d_ent["entry"],
            "survey_strata": d_ent["survey_strata"], "survey_psu": d_ent["survey_psu"], "ties": "efron",
        }),
        ("05_integer_weighted_breslow", {
            "time": d_iw["time"], "event": d_iw["event"], "X": d_iw["X"], "weights": int_w,
            "survey_strata": d_iw["survey_strata"], "survey_psu": d_iw["survey_psu"], "ties": "breslow",
        }),
        ("06_weighted_breslow_tsl_3psu", {
            "time": d_wt["time"], "event": d_wt["event"], "X": d_wt["X"], "weights": d_wt["weights"],
            "survey_strata": d_wt["survey_strata"], "survey_psu": d_wt["survey_psu"], "ties": "breslow",
        }),
        ("07_weighted_efron_tsl_3psu", {
            "time": d_wt["time"], "event": d_wt["event"], "X": d_wt["X"], "weights": d_wt["weights"],
            "survey_strata": d_wt["survey_strata"], "survey_psu": d_wt["survey_psu"], "ties": "efron",
        }),
        ("08_weighted_stratified_efron_tsl", {
            "time": d_wt["time"], "event": d_wt["event"], "X": d_wt["X"], "weights": d_wt["weights"],
            "cox_strata": d_wt["cox_strata"],
            "survey_strata": d_wt["survey_strata"], "survey_psu": d_wt["survey_psu"], "ties": "efron",
        }),
        ("09_weighted_left_trunc_stratified_efron_tsl", {
            "time": d_ent["time"], "event": d_ent["event"], "X": d_ent["X"], "weights": d_ent["weights"],
            "entry": d_ent["entry"], "cox_strata": d_ent["cox_strata"],
            "survey_strata": d_ent["survey_strata"], "survey_psu": d_ent["survey_psu"], "ties": "efron",
        }),
        ("10_domain_preserving_weighted_efron_tsl", {
            "time": d_wt["time"], "event": d_wt["event"], "X": d_wt["X"], "weights": d_wt["weights"],
            "domain": dom_mask,
            "survey_strata": d_wt["survey_strata"], "survey_psu": d_wt["survey_psu"], "ties": "efron",
        }),
        ("11_domain_preserving_weighted_breslow_tsl", {
            "time": d_wt["time"], "event": d_wt["event"], "X": d_wt["X"], "weights": d_wt["weights"],
            "domain": dom_mask,
            "survey_strata": d_wt["survey_strata"], "survey_psu": d_wt["survey_psu"], "ties": "breslow",
        }),
        ("12_real_nhanes_cycleD_fiber_efron_tsl", {**nhanes_d, "ties": "efron"}),
        ("13_real_nhanes_cycleD_fiber_breslow_tsl", {**nhanes_d, "ties": "breslow"}),
    ]

    case_results = []
    for name, kw in cases:
        res = compare_case(name, kw)
        case_results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"  [{status}] {name:44s} | d_coef={res['max_abs_diff_coef']:.2e} "
            f"| rel_se_tsl={res['max_rel_diff_se_tsl']:.2e} | d_p_t={res['max_abs_diff_p_t']:.2e} "
            f"| d_resid={res['max_abs_diff_score_resid']:.2e} | A={res['time_a_ms']:.1f}ms B={res['time_b_ms']:.1f}ms",
            flush=True,
        )

    gc.collect()
    print("[Gate 2 Comparator] Running Developer A speed & RSS benchmark (N=30,000, p=10)...", flush=True)
    bench = benchmark_developer_a()
    print(
        f"  Speed Efron={bench['efron']['median_ms']:.2f} ms, Breslow={bench['breslow']['median_ms']:.2f} ms "
        f"(< {SPEED_LIMIT_MS} ms), Peak RSS={bench['peak_rss_mib']:.1f} MiB (< {RSS_LIMIT_MIB} MiB) -> PASS={bench['passed']}",
        flush=True,
    )

    all_cases_pass = all(r["passed"] for r in case_results)
    overall_pass = bool(iso["passed"] and all_cases_pass and bench["passed"])

    report = {
        "gate": "gate2_engine",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "PASS" if overall_pass else "FAIL",
        "tolerances": {
            "max_abs_diff_coef": TOL_COEF_ABS,
            "max_rel_diff_se": TOL_SE_REL,
            "max_abs_diff_ci_p": TOL_CI_P_ABS,
            "max_abs_diff_score_resid": TOL_RESID_ABS,
            "speed_limit_ms_n30k": SPEED_LIMIT_MS,
            "rss_limit_mib": RSS_LIMIT_MIB,
        },
        "ast_isolation": iso,
        "cases": case_results,
        "benchmark_n30000_p10": bench,
        "runtime": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "peak_rss_mib": round(peak_rss_mib(), 2),
        },
    }

    report_json = OUT_DIR / "compare_A_vs_B_report.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Gate 2 Independent Statistical Engine Verification Report (Developer A vs Auditor B)",
        "",
        f"- **Generated (UTC)**: `{report['created_utc']}`",
        f"- **Overall Verdict**: **`{report['overall_status']}`**",
        f"- **AST Isolation Check**: **`{'PASS' if iso['passed'] else 'FAIL'}`** (zero cross-imports between `engine/` and `auditor_b/`)",
        f"- **Speed Benchmark (`N=30,000, p=10`, 105 strata / 214 PSUs)**: Efron `{bench['efron']['median_ms']:.2f} ms`, Breslow `{bench['breslow']['median_ms']:.2f} ms` (target `< 50 ms`), Peak RSS `{bench['peak_rss_mib']:.1f} MiB` (target `< 350 MiB`)",
        "",
        "## Comparison Matrix (A vs B)",
        "",
        "| Case | Ties | B Backend | N_dom (Ev) | df | max |Δβ| | max rel ΔSE_TSL | max |ΔCI_t| | max |Δp_t| | max |ΔU_i| | A (ms) | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in case_results:
        md.append(
            f"| `{r['case']}` | `{r['ties']}` | `{r['auditor_b_backend']}` | {r['n_domain']:,} ({r['n_events']:,}) | "
            f"{r['df']} | {r['max_abs_diff_coef']:.2e} | {r['max_rel_diff_se_tsl']:.2e} | "
            f"{r['max_abs_diff_ci95_hr_t']:.2e} | {r['max_abs_diff_p_t']:.2e} | "
            f"{r['max_abs_diff_score_resid']:.2e} | {r['time_a_ms']:.1f} | **{'PASS' if r['passed'] else 'FAIL'}** |"
        )
    report_md = OUT_DIR / "compare_A_vs_B_report.md"
    report_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    if overall_pass:
        freeze = {
            "schema_version": "1.0.0",
            "gate": "gate2_engine",
            "status": "FROZEN_PASS",
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "files": {
                "engine/cox_tsl.py": sha256_file(PROJECT_ROOT / "engine" / "cox_tsl.py"),
                "auditor_b/ref_cox_reference.py": sha256_file(PROJECT_ROOT / "auditor_b" / "ref_cox_reference.py"),
                "tests/compare_A_vs_B.py": sha256_file(PROJECT_ROOT / "tests" / "compare_A_vs_B.py"),
                "outputs/gate2_engine/compare_A_vs_B_report.json": sha256_file(report_json),
                "outputs/gate2_engine/compare_A_vs_B_report.md": sha256_file(report_md),
            },
            "summary": {
                "cases_passed": len(case_results),
                "cases_total": len(case_results),
                "speed_efron_n30k_ms": bench["efron"]["median_ms"],
                "speed_breslow_n30k_ms": bench["breslow"]["median_ms"],
                "peak_rss_mib": bench["peak_rss_mib"],
            },
        }
        FREEZE_PATH.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
        print(f"[Gate 2 Comparator] ALL CHECKS PASSED! Wrote {FREEZE_PATH}", flush=True)
    else:
        print("[Gate 2 Comparator] FAILED! Engine NOT frozen.", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
