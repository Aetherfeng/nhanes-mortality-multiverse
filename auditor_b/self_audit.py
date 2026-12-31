"""Self-audit verification suite for Independent Auditor B's reference Cox solver."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow running directly as a script from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor_b.ref_cox_reference import (
    _build_strata_structures,
    _eval_strata_cox_terms,
    compute_weighted_cox_terms,
    compute_weighted_score_residuals,
    finite_difference_hessian,
    fit_cox_reference,
    fit_cox_statsmodels_freq_expanded,
    fit_cox_statsmodels_unweighted,
)

REQUIRED_KEYS = {
    "coef",
    "hr",
    "se_model",
    "se_linwei",
    "se_tsl",
    "cov_model",
    "cov_linwei",
    "cov_tsl",
    "t_stat",
    "p_value_t",
    "p_value_z",
    "ci95_low_hr_t",
    "ci95_high_hr_t",
    "ci95_low_hr_z",
    "ci95_high_hr_z",
    "df",
    "n_design",
    "n_domain",
    "n_events",
    "n_strata_design",
    "n_psu_design",
    "loglik",
    "loglik_null",
    "converged",
    "n_iter",
    "max_grad",
    "warnings",
    "ties",
    "backend_used",
}


def _make_survey_design(n: int, n_strata: int = 10, psu_per_stratum: int = 2) -> tuple[np.ndarray, np.ndarray]:
    strata = np.repeat(np.arange(1, n_strata + 1), int(np.ceil(n / n_strata)))[:n]
    psu = np.tile(np.arange(1, psu_per_stratum + 1), int(np.ceil(n / psu_per_stratum)))[:n]
    return strata, psu


def _simulate_survival(
    rng: np.random.Generator,
    n: int,
    p: int = 4,
    induce_ties: bool = True,
    with_entry: bool = False,
    avoid_entry_event_eq: bool = True,
) -> dict[str, np.ndarray]:
    X = rng.normal(size=(n, p))
    X[:, 0] = (X[:, 0] > 0.2).astype(np.float64)  # binary exposure
    X[:, 1] = X[:, 1] * 15.0 + 50.0  # age-like scale
    beta_true = np.array([0.45, 0.025, -0.35, 0.20])[:p]
    linpred = X @ beta_true - np.mean(X @ beta_true)
    raw_t = rng.exponential(scale=10.0 * np.exp(-linpred))
    if induce_ties:
        t = np.round(raw_t * 2.0) / 2.0 + 0.5
    else:
        t = raw_t + 0.5
    # Ensure some observations are censored before the first event.
    event = (rng.uniform(size=n) < 0.65).astype(np.int64)
    t[:3] = 0.1
    event[:3] = 0

    entry = None
    if with_entry:
        entry = rng.uniform(0.0, 0.6, size=n) * t
        if avoid_entry_event_eq:
            # Shift entry slightly away from any event time so statsmodels (<=) and (<) agree.
            ev_times = set(np.unique(t[event == 1]).tolist())
            for i in range(n):
                if entry[i] in ev_times:
                    entry[i] = max(0.0, entry[i] - 0.0137)
            entry = np.minimum(entry, t - 1e-3)
            entry = np.maximum(entry, 0.0)

    survey_strata, survey_psu = _make_survey_design(n, n_strata=12, psu_per_stratum=2)
    return {
        "time": t,
        "event": event,
        "X": X,
        "entry": entry,
        "survey_strata": survey_strata,
        "survey_psu": survey_psu,
    }


def _check_pair(label: str, res_a: dict, res_b: dict, tol: float = 1e-9) -> dict[str, float]:
    assert REQUIRED_KEYS.issubset(res_a.keys()), f"Missing keys in {label} (A): {REQUIRED_KEYS - set(res_a.keys())}"
    assert REQUIRED_KEYS.issubset(res_b.keys()), f"Missing keys in {label} (B): {REQUIRED_KEYS - set(res_b.keys())}"
    assert res_a["converged"] and res_b["converged"], f"Non-convergence in {label}"

    diffs = {
        "coef": float(np.max(np.abs(res_a["coef"] - res_b["coef"]))),
        "loglik": float(abs(res_a["loglik"] - res_b["loglik"])),
        "loglik_null": float(abs(res_a["loglik_null"] - res_b["loglik_null"])),
        "cov_model": float(np.max(np.abs(res_a["cov_model"] - res_b["cov_model"]))),
        "score_residuals": float(np.max(np.abs(res_a["score_residuals"] - res_b["score_residuals"]))),
        "se_linwei": float(np.max(np.abs(res_a["se_linwei"] - res_b["se_linwei"]))),
        "se_tsl": float(np.max(np.abs(res_a["se_tsl"] - res_b["se_tsl"]))),
        "t_stat": float(np.max(np.abs(res_a["t_stat"] - res_b["t_stat"]))),
        "p_value_t": float(np.max(np.abs(res_a["p_value_t"] - res_b["p_value_t"]))),
    }
    print(
        f"[PASS-CHECK] {label}: "
        f"coef={diffs['coef']:.2e}, ll={diffs['loglik']:.2e}, "
        f"cov_m={diffs['cov_model']:.2e}, sr={diffs['score_residuals']:.2e}, "
        f"se_tsl={diffs['se_tsl']:.2e} "
        f"(backends: {res_a['backend_used']} vs {res_b['backend_used']})"
    )
    for k, v in diffs.items():
        assert v < tol, f"{label} failed tolerance {tol} on {k}: {v:.3e}"
    return diffs


def run_self_audit() -> None:
    rng = np.random.default_rng(20261215)
    print("=== Independent Auditor B Self-Audit ===")

    # ------------------------------------------------------------------
    # 1. Weighted backend (weights=1) vs direct statsmodels.PHReg
    # ------------------------------------------------------------------
    # 1a. Unweighted Breslow (with ties + early censoring)
    d1 = _simulate_survival(rng, n=260, p=4, induce_ties=True, with_entry=False)
    r_sm_b = fit_cox_reference(
        d1["time"], d1["event"], d1["X"],
        survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
        ties="breslow", use_statsmodels_when_unweighted=True, return_score_residuals=True,
    )
    r_sc_b = fit_cox_reference(
        d1["time"], d1["event"], d1["X"],
        survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
        ties="breslow", use_statsmodels_when_unweighted=False, return_score_residuals=True,
    )
    assert r_sm_b["backend_used"] == "statsmodels_phreg_breslow"
    assert r_sc_b["backend_used"] == "scipy_weighted_breslow"
    _check_pair("1a. Unweighted Breslow (ties)", r_sm_b, r_sc_b, tol=1e-9)

    # 1b-i. Unweighted Efron (untied -> direct PHReg score_residuals)
    d1u = _simulate_survival(rng, n=260, p=4, induce_ties=False, with_entry=False)
    r_sm_eu = fit_cox_reference(
        d1u["time"], d1u["event"], d1u["X"],
        survey_strata=d1u["survey_strata"], survey_psu=d1u["survey_psu"],
        ties="efron", use_statsmodels_when_unweighted=True, return_score_residuals=True,
    )
    r_sc_eu = fit_cox_reference(
        d1u["time"], d1u["event"], d1u["X"],
        survey_strata=d1u["survey_strata"], survey_psu=d1u["survey_psu"],
        ties="efron", use_statsmodels_when_unweighted=False, return_score_residuals=True,
    )
    assert r_sm_eu["backend_used"] == "statsmodels_phreg_efron"
    _check_pair("1b-i. Unweighted Efron (untied, direct PHReg scores)", r_sm_eu, r_sc_eu, tol=1e-9)

    # 1b-ii. Unweighted Efron (tied)
    r_sm_et = fit_cox_reference(
        d1["time"], d1["event"], d1["X"],
        survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
        ties="efron", use_statsmodels_when_unweighted=True, return_score_residuals=True,
    )
    r_sc_et = fit_cox_reference(
        d1["time"], d1["event"], d1["X"],
        survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
        ties="efron", use_statsmodels_when_unweighted=False, return_score_residuals=True,
    )
    assert r_sm_et["backend_used"] == "statsmodels_phreg_efron_exact_scores"
    _check_pair("1b-ii. Unweighted Efron (tied)", r_sm_et, r_sc_et, tol=1e-9)
    efron_sr_sum = float(np.max(np.abs(np.sum(r_sc_et["score_residuals"], axis=0))))
    print(f"    Efron tied sum(U_i) inf-norm = {efron_sr_sum:.2e}")
    assert efron_sr_sum < 1e-10

    # 1c. Stratified Cox (including an empty-event stratum) — Breslow & Efron
    cox_strata = np.array(["A", "B", "C", "EMPTY"])[rng.integers(0, 3, size=260)]
    cox_strata[:5] = "EMPTY"
    ev_strat = d1["event"].copy()
    ev_strat[:5] = 0
    for ties in ("breslow", "efron"):
        r_sm_s = fit_cox_reference(
            d1["time"], ev_strat, d1["X"],
            survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
            cox_strata=cox_strata, ties=ties,
            use_statsmodels_when_unweighted=True, return_score_residuals=True,
        )
        r_sc_s = fit_cox_reference(
            d1["time"], ev_strat, d1["X"],
            survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
            cox_strata=cox_strata, ties=ties,
            use_statsmodels_when_unweighted=False, return_score_residuals=True,
        )
        _check_pair(f"1c. Stratified Cox ({ties})", r_sm_s, r_sc_s, tol=1e-9)

    # 1d. Left-truncated Cox (entry) — Breslow & Efron
    d_ent = _simulate_survival(
        rng, n=260, p=4, induce_ties=True, with_entry=True, avoid_entry_event_eq=True
    )
    for ties in ("breslow", "efron"):
        r_sm_e = fit_cox_reference(
            d_ent["time"], d_ent["event"], d_ent["X"],
            survey_strata=d_ent["survey_strata"], survey_psu=d_ent["survey_psu"],
            entry=d_ent["entry"], ties=ties,
            use_statsmodels_when_unweighted=True, return_score_residuals=True,
        )
        r_sc_e = fit_cox_reference(
            d_ent["time"], d_ent["event"], d_ent["X"],
            survey_strata=d_ent["survey_strata"], survey_psu=d_ent["survey_psu"],
            entry=d_ent["entry"], ties=ties,
            use_statsmodels_when_unweighted=False, return_score_residuals=True,
        )
        sm_sum_u = float(np.max(np.abs(np.sum(r_sm_e["score_residuals"], axis=0))))
        print(f"    Left-trunc PHReg ({ties}) |sum(U_i)| = {sm_sum_u:.2e}")
        assert sm_sum_u < 1e-10
        assert any("left-truncation" in w.lower() for w in r_sm_e["warnings"])
        _check_pair(f"1d. Left-truncated Cox ({ties})", r_sm_e, r_sc_e, tol=1e-9)

    # 1d-ii. Explicit regression test for upstream statsmodels 0.15.0 PHReg.score_residuals
    #        bug when censored observations lie strictly between two event times
    #        (uft[k] < entry_i < time_i < uft[k+1]).
    n_gap = 200
    X_gap = rng.normal(size=(n_gap, 3))
    ss_gap, sp_gap = _make_survey_design(n_gap, n_strata=10, psu_per_stratum=2)
    # Place event times on integer multiples of 2.0 (2, 4, 6, ..., 20).
    t_gap = (rng.integers(1, 11, size=n_gap) * 2.0).astype(np.float64)
    ev_gap = (rng.uniform(size=n_gap) < 0.55).astype(np.int64)
    ent_gap = np.maximum(0.0, t_gap - rng.uniform(1.5, 6.0, size=n_gap))
    # Force 20 censored subjects strictly between consecutive event times (e.g., (2.3, 3.7]).
    gap_idx = np.arange(0, 20)
    ev_gap[gap_idx] = 0
    base_gap = (rng.integers(1, 9, size=len(gap_idx)) * 2.0).astype(np.float64)
    ent_gap[gap_idx] = base_gap + 0.3
    t_gap[gap_idx] = base_gap + 1.7
    # Ensure no entry equals any event time so PHReg backend is exercised directly.
    ev_set_gap = set(np.unique(t_gap[ev_gap == 1]).tolist())
    for i in range(n_gap):
        if ent_gap[i] in ev_set_gap:
            ent_gap[i] = max(0.0, ent_gap[i] - 0.05)

    for ties in ("breslow", "efron"):
        r_gap_sm = fit_cox_reference(
            t_gap, ev_gap, X_gap,
            survey_strata=ss_gap, survey_psu=sp_gap,
            entry=ent_gap, ties=ties,
            use_statsmodels_when_unweighted=True, return_score_residuals=True,
        )
        r_gap_sc = fit_cox_reference(
            t_gap, ev_gap, X_gap,
            survey_strata=ss_gap, survey_psu=sp_gap,
            entry=ent_gap, ties=ties,
            use_statsmodels_when_unweighted=False, return_score_residuals=True,
        )
        sum_u_gap = float(np.max(np.abs(np.sum(r_gap_sm["score_residuals"], axis=0))))
        max_zero_gap = float(np.max(np.abs(r_gap_sm["score_residuals"][gap_idx])))
        print(
            f"    Left-trunc between-event censored gap ({ties}): "
            f"|sum(U_i)|={sum_u_gap:.2e}, max|U_gap|={max_zero_gap:.2e}"
        )
        assert sum_u_gap < 1e-10
        assert max_zero_gap == 0.0
        assert any("left-truncation" in w.lower() for w in r_gap_sm["warnings"])
        _check_pair(f"1d-ii. Left-trunc between-event gap ({ties})", r_gap_sm, r_gap_sc, tol=1e-9)

    # 1e. Domain-preserving subpopulation TSL (with empty PSU + out-of-domain NaNs)
    domain = np.ones(260, dtype=bool)
    # Empty out PSU 2 in stratum 1 completely, and mask 25% of other rows.
    domain[(d1["survey_strata"] == 1) & (d1["survey_psu"] == 2)] = False
    domain[rng.uniform(size=260) < 0.25] = False
    X_nan = d1["X"].copy()
    t_nan = d1["time"].copy()
    X_nan[~domain] = np.nan
    t_nan[~domain] = np.nan

    r_sm_dom = fit_cox_reference(
        t_nan, d1["event"], X_nan,
        survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
        domain=domain, ties="breslow",
        use_statsmodels_when_unweighted=True, return_score_residuals=True,
    )
    r_sc_dom = fit_cox_reference(
        t_nan, d1["event"], X_nan,
        survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
        domain=domain, ties="breslow",
        use_statsmodels_when_unweighted=False, return_score_residuals=True,
    )
    assert r_sm_dom["n_design"] == 260
    assert r_sm_dom["n_domain"] == int(np.sum(domain))
    assert r_sm_dom["n_strata_design"] == 12
    assert r_sm_dom["n_psu_design"] == 24
    assert r_sm_dom["df"] == 12
    assert np.all(r_sm_dom["score_residuals"][~domain] == 0.0)
    _check_pair("1e. Domain-preserving TSL (empty PSU + OOD NaNs)", r_sm_dom, r_sc_dom, tol=1e-9)

    # 1f. Exact counting-process open-left boundary (entry_j == event_time)
    entry_bnd = np.array([48.0, 50.0, 45.0, 40.0, 50.0, 42.0])
    time_bnd = np.array([50.0, 55.0, 55.0, 60.0, 60.0, 55.0])
    ev_bnd = np.array([1, 0, 1, 0, 1, 0])
    X_bnd = np.array([[1.0], [0.0], [-1.0], [0.5], [1.5], [-0.5]])
    r_bnd = fit_cox_reference(
        time_bnd, ev_bnd, X_bnd, entry=entry_bnd, ties="breslow",
        use_statsmodels_when_unweighted=True,
    )
    # At beta=0:
    #   t=50: at risk {0, 2, 3, 5} (4 subjects; subjects 1 & 4 have entry=50 NOT < 50!)
    #   t=55: at risk {1, 2, 3, 4, 5} (5 subjects)
    #   t=60: at risk {3, 4} (2 subjects)
    expected_ll0 = -(np.log(4.0) + np.log(5.0) + np.log(2.0))
    bnd_err = abs(r_bnd["loglik_null"] - expected_ll0)
    print(
        f"[PASS-CHECK] 1f. Open-left (entry < t <= time) boundary fallback: "
        f"|ll0 - exact|={bnd_err:.2e}, backend={r_bnd['backend_used']}, warnings={len(r_bnd['warnings'])}"
    )
    assert r_bnd["backend_used"] == "scipy_weighted_breslow"
    assert bnd_err < 1e-14

    # ------------------------------------------------------------------
    # 2. Weighted Breslow vs statsmodels.PHReg Integer Frequency Expansion
    # ------------------------------------------------------------------
    w_int = rng.integers(1, 6, size=260).astype(np.float64)
    r_w_b = fit_cox_reference(
        d1["time"], d1["event"], d1["X"], weights=w_int,
        survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
        ties="breslow", return_score_residuals=True,
    )
    r_fe_b = fit_cox_statsmodels_freq_expanded(
        d1["time"], d1["event"], d1["X"], weights=w_int,
        survey_strata=d1["survey_strata"], survey_psu=d1["survey_psu"],
        ties="breslow", return_score_residuals=True,
    )
    _check_pair("2a. Weighted Breslow vs PHReg freq-expansion (unstratified)", r_w_b, r_fe_b, tol=1e-9)

    r_w_bs = fit_cox_reference(
        d_ent["time"], d_ent["event"], d_ent["X"], weights=w_int,
        survey_strata=d_ent["survey_strata"], survey_psu=d_ent["survey_psu"],
        cox_strata=cox_strata, entry=d_ent["entry"], domain=domain,
        ties="breslow", return_score_residuals=True,
    )
    r_fe_bs = fit_cox_statsmodels_freq_expanded(
        d_ent["time"], d_ent["event"], d_ent["X"], weights=w_int,
        survey_strata=d_ent["survey_strata"], survey_psu=d_ent["survey_psu"],
        cox_strata=cox_strata, entry=d_ent["entry"], domain=domain,
        ties="breslow", return_score_residuals=True,
    )
    _check_pair(
        "2b. Weighted Breslow vs PHReg freq-expansion (stratified + entry + domain)",
        r_w_bs, r_fe_bs, tol=1e-9,
    )

    # ------------------------------------------------------------------
    # 3. Analytical Gradient, Hessian & Score Residuals vs Finite Differences
    #    on continuous-weighted Breslow & Efron (stratified + entry + ties)
    # ------------------------------------------------------------------
    w_cont = rng.lognormal(mean=0.0, sigma=0.8, size=260)
    for ties in ("breslow", "efron"):
        r_cw = fit_cox_reference(
            d_ent["time"], d_ent["event"], d_ent["X"], weights=w_cont,
            survey_strata=d_ent["survey_strata"], survey_psu=d_ent["survey_psu"],
            cox_strata=cox_strata, entry=d_ent["entry"], domain=domain,
            ties=ties, return_score_residuals=True,
        )
        assert r_cw["converged"]
        # Evaluate at non-MLE test point AND at MLE so both nonzero gradient and MLE are tested.
        for pt_name, beta_pt in [("MLE", r_cw["coef"]), ("off-MLE", r_cw["coef"] + np.array([0.1, -0.005, 0.08, -0.07]))]:
            terms = compute_weighted_cox_terms(
                beta_pt, d_ent["time"], d_ent["event"], d_ent["X"],
                weights=w_cont, cox_strata=cox_strata, entry=d_ent["entry"],
                domain=domain, ties=ties,
            )
            # Central FD gradient of loglik (step scaled to covariate RMS to avoid age^3 truncation)
            p = len(beta_pt)
            x_rms = np.sqrt(np.mean(d_ent["X"][domain] ** 2, axis=0))
            g_fd = np.zeros(p)
            eps_g = 1e-5
            for j in range(p):
                step = eps_g / max(1.0, float(x_rms[j]))
                bp = beta_pt.copy(); bp[j] += step
                bm = beta_pt.copy(); bm[j] -= step
                lp = compute_weighted_cox_terms(
                    bp, d_ent["time"], d_ent["event"], d_ent["X"],
                    weights=w_cont, cox_strata=cox_strata, entry=d_ent["entry"],
                    domain=domain, ties=ties,
                )["loglik"]
                lm = compute_weighted_cox_terms(
                    bm, d_ent["time"], d_ent["event"], d_ent["X"],
                    weights=w_cont, cox_strata=cox_strata, entry=d_ent["entry"],
                    domain=domain, ties=ties,
                )["loglik"]
                g_fd[j] = (lp - lm) / (2.0 * step)
            grad_err = float(np.max(np.abs(terms["grad"] - g_fd)))
            grad_rel = grad_err / max(1.0, float(np.max(np.abs(terms["grad"]))), float(abs(terms["loglik"])))

            # Central FD Hessian of gradient
            def _grad_fn(b: np.ndarray) -> np.ndarray:
                return compute_weighted_cox_terms(
                    b, d_ent["time"], d_ent["event"], d_ent["X"],
                    weights=w_cont, cox_strata=cox_strata, entry=d_ent["entry"],
                    domain=domain, ties=ties,
                )["grad"]

            H_fd = finite_difference_hessian(_grad_fn, beta_pt, eps=1e-6)
            hess_err = float(np.max(np.abs(terms["hess"] - H_fd)))
            hess_rel = hess_err / max(1.0, float(np.max(np.abs(terms["hess"]))))

            print(
                f"[PASS-CHECK] 3a/b. Continuous-weighted {ties} ({pt_name}): "
                f"grad_abs={grad_err:.2e} (rel={grad_rel:.2e}), "
                f"hess_abs={hess_err:.2e} (rel={hess_rel:.2e})"
            )
            assert grad_rel < 1e-7 and hess_rel < 1e-7

        # 3c. Exact score residuals vs Gateaux weight-perturbation FD:
        #     U_i(beta) == w_i * d/dw_i [grad ell(beta; w)]
        U_exact = r_cw["score_residuals"]
        sum_U = np.sum(U_exact, axis=0)
        sum_U_err = float(np.max(np.abs(sum_U)))
        active_indices = np.flatnonzero(domain)[:25]
        max_gateaux_err = 0.0
        max_gateaux_rel = 0.0
        u_scale = max(1.0, float(np.max(np.abs(U_exact))))
        for idx in active_indices:
            eps_w = 1e-5 * w_cont[idx]
            w_p = w_cont.copy(); w_p[idx] += eps_w
            w_m = w_cont.copy(); w_m[idx] -= eps_w
            gp = compute_weighted_cox_terms(
                r_cw["coef"], d_ent["time"], d_ent["event"], d_ent["X"],
                weights=w_p, cox_strata=cox_strata, entry=d_ent["entry"],
                domain=domain, ties=ties,
            )["grad"]
            gm = compute_weighted_cox_terms(
                r_cw["coef"], d_ent["time"], d_ent["event"], d_ent["X"],
                weights=w_m, cox_strata=cox_strata, entry=d_ent["entry"],
                domain=domain, ties=ties,
            )["grad"]
            u_fd = w_cont[idx] * (gp - gm) / (2.0 * eps_w)
            err_i = float(np.max(np.abs(U_exact[idx] - u_fd)))
            max_gateaux_err = max(max_gateaux_err, err_i)
            max_gateaux_rel = max(max_gateaux_rel, err_i / u_scale)
        print(
            f"[PASS-CHECK] 3c. Continuous-weighted {ties} score residuals: "
            f"|sum U_i|={sum_U_err:.2e}, max |U_i - w_i d(grad)/dw_i|={max_gateaux_err:.2e} "
            f"(rel={max_gateaux_rel:.2e})"
        )
        assert sum_U_err < 1e-9
        assert max_gateaux_err < 1e-7 and max_gateaux_rel < 1e-9

    # ------------------------------------------------------------------
    # 4. NHANES-scale weight invariance (x50,000) & return_score_residuals=False
    # ------------------------------------------------------------------
    for ties in ("breslow", "efron"):
        r_base = fit_cox_reference(
            d_ent["time"], d_ent["event"], d_ent["X"], weights=w_cont,
            survey_strata=d_ent["survey_strata"], survey_psu=d_ent["survey_psu"],
            cox_strata=cox_strata, entry=d_ent["entry"], domain=domain,
            ties=ties, return_score_residuals=False,
        )
        assert "score_residuals" not in r_base
        r_nhanes = fit_cox_reference(
            d_ent["time"], d_ent["event"], d_ent["X"], weights=w_cont * 50_000.0,
            survey_strata=d_ent["survey_strata"], survey_psu=d_ent["survey_psu"],
            cox_strata=cox_strata, entry=d_ent["entry"], domain=domain,
            ties=ties, return_score_residuals=False,
        )
        assert r_nhanes["converged"]
        d_coef = float(np.max(np.abs(r_base["coef"] - r_nhanes["coef"])))
        d_tsl = float(np.max(np.abs(r_base["se_tsl"] - r_nhanes["se_tsl"])))
        d_lw = float(np.max(np.abs(r_base["se_linwei"] - r_nhanes["se_linwei"])))
        d_pt = float(np.max(np.abs(r_base["p_value_t"] - r_nhanes["p_value_t"])))
        print(
            f"[PASS-CHECK] 4. Weight-scale invariance x50,000 ({ties}): "
            f"coef={d_coef:.2e}, se_tsl={d_tsl:.2e}, se_lw={d_lw:.2e}, p_t={d_pt:.2e}"
        )
        assert max(d_coef, d_tsl, d_lw, d_pt) < 1e-11

    # ------------------------------------------------------------------
    # 5. Lonely PSU warning check
    # ------------------------------------------------------------------
    ss_lonely = d1["survey_strata"].copy()
    sp_lonely = d1["survey_psu"].copy()
    sp_lonely[ss_lonely == 1] = 1  # singleton PSU in stratum 1
    r_lonely = fit_cox_reference(
        d1["time"], d1["event"], d1["X"], weights=w_cont,
        survey_strata=ss_lonely, survey_psu=sp_lonely, ties="efron",
    )
    assert any("singleton" in w.lower() for w in r_lonely["warnings"])
    print(f"[PASS-CHECK] 5. Lonely PSU warning emitted cleanly: {r_lonely['warnings'][0]}")

    # ------------------------------------------------------------------
    # 6. Large left-truncated dataset (exercises backward sweep for entry)
    #    vs direct statsmodels.PHReg
    # ------------------------------------------------------------------
    d_big = _simulate_survival(
        rng, n=1200, p=3, induce_ties=False, with_entry=True, avoid_entry_event_eq=True
    )
    r_big_sm = fit_cox_reference(
        d_big["time"], d_big["event"], d_big["X"],
        survey_strata=d_big["survey_strata"], survey_psu=d_big["survey_psu"],
        entry=d_big["entry"], ties="efron",
        use_statsmodels_when_unweighted=True, return_score_residuals=True,
    )
    r_big_sc = fit_cox_reference(
        d_big["time"], d_big["event"], d_big["X"],
        survey_strata=d_big["survey_strata"], survey_psu=d_big["survey_psu"],
        entry=d_big["entry"], ties="efron",
        use_statsmodels_when_unweighted=False, return_score_residuals=True,
    )
    _check_pair("6. Large left-truncated (n=1200, backward sweep) vs PHReg", r_big_sm, r_big_sc, tol=1e-9)

    # ------------------------------------------------------------------
    # 7. Unit-scale continuous-weighted Hessian FD check (abs < 1e-7)
    # ------------------------------------------------------------------
    X_unit = rng.normal(size=(260, 4))
    for ties in ("breslow", "efron"):
        r_u = fit_cox_reference(
            d_ent["time"], d_ent["event"], X_unit, weights=w_cont,
            cox_strata=cox_strata, entry=d_ent["entry"], domain=domain, ties=ties,
        )
        terms_u = compute_weighted_cox_terms(
            r_u["coef"], d_ent["time"], d_ent["event"], X_unit,
            weights=w_cont, cox_strata=cox_strata, entry=d_ent["entry"],
            domain=domain, ties=ties,
        )
        H_fd_u = finite_difference_hessian(
            lambda b: compute_weighted_cox_terms(
                b, d_ent["time"], d_ent["event"], X_unit,
                weights=w_cont, cox_strata=cox_strata, entry=d_ent["entry"],
                domain=domain, ties=ties,
            )["grad"],
            r_u["coef"],
            eps=1e-6,
        )
        h_abs = float(np.max(np.abs(terms_u["hess"] - H_fd_u)))
        h_rel = h_abs / max(1.0, float(np.max(np.abs(terms_u["hess"]))))
        print(
            f"[PASS-CHECK] 7. Unit-scale continuous-weighted {ties} Hessian vs FD: "
            f"abs={h_abs:.2e}, rel={h_rel:.2e}"
        )
        assert h_abs < 1e-7 and h_rel < 1e-9

    print("=== ALL SELF-AUDIT CHECKS PASSED ===")


if __name__ == "__main__":
    run_self_audit()
