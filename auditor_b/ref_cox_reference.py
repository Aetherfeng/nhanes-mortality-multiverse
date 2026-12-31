"""Independent reference complex-survey Cox Proportional Hazards solver (Auditor B).

This module implements an independent statistical verification reference for
unweighted and complex-survey weighted Cox proportional hazards regression
supporting:
  - Ties: Efron (exact R ``survival::coxph`` / ``survey::svycoxph`` convention)
    and Breslow.
  - Stratified baseline hazards (``cox_strata``).
  - Left-truncated / counting-process risk sets ``(entry, time]`` where
    ``R_t = {j : entry_j < t <= T_j}`` (or ``{j : T_j >= t}`` when ``entry is None``).
  - Domain-preserving (subpopulation) Binder (1992) complex-survey stratified
    PSU-clustered Taylor Series Linearization (TSL) variance estimation.
  - Lin-Wei (1989) observation-level robust sandwich variance and model-based
    inverse observed information variance.

Two mutually cross-checked independent backends are provided:
  1. Direct ``statsmodels.duration.hazard_regression.PHReg`` backend for
     unweighted models (``fit_cox_statsmodels_unweighted``) plus an
     integer-weight frequency-expansion cross-check for weighted Breslow
     (``fit_cox_statsmodels_freq_expanded``).
  2. Textbook event-time weighted partial log-likelihood / exact analytical
     gradient & Hessian / exact Binder (1992) & Therneau-Grambsch score
     residuals optimized via ``scipy.optimize.minimize`` (``trust-ncg`` with
     ``BFGS`` fallback) and cross-checked with central finite differences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg, optimize, stats
from statsmodels.duration.hazard_regression import PHReg


@dataclass
class _StratumData:
    """Precomputed event-time structure for one Cox baseline stratum."""

    global_idx: np.ndarray  # indices into active domain rows, shape (n_s,)
    time: np.ndarray  # shape (n_s,)
    event: np.ndarray  # binary int8, shape (n_s,)
    X: np.ndarray  # shape (n_s, p)
    weights: np.ndarray  # shape (n_s,)
    entry: np.ndarray | None  # shape (n_s,) or None
    uft: np.ndarray  # sorted unique event times, shape (K,)
    event_groups: list[np.ndarray]  # local indices failing at each uft[k]
    k_start: np.ndarray  # smallest k in risk set for each local obs
    k_end: np.ndarray  # largest k in risk set for each local obs
    enter_at: list[np.ndarray]  # local indices entering backward risk set at k
    exit_after: list[np.ndarray]  # local indices exiting backward risk set after k
    has_ties: bool


def _prepare_inputs(
    time: np.ndarray,
    event: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray | None,
    survey_strata: np.ndarray | None,
    survey_psu: np.ndarray | None,
    cox_strata: np.ndarray | None,
    entry: np.ndarray | None,
    domain: np.ndarray | None,
    ties: str,
) -> dict[str, Any]:
    """Validate and normalize all inputs while preserving full-design rows."""
    ties_norm = str(ties).strip().lower()
    if ties_norm not in ("efron", "breslow"):
        raise ValueError(f"ties must be 'efron' or 'breslow', got {ties!r}")

    time_arr = np.asarray(time, dtype=np.float64)
    if time_arr.ndim != 1:
        raise ValueError(f"time must be 1D, got shape {time_arr.shape}")
    n_design = int(time_arr.shape[0])
    if n_design == 0:
        raise ValueError("Input arrays must be non-empty.")

    event_raw = np.asarray(event)
    if event_raw.ndim != 1 or event_raw.shape[0] != n_design:
        raise ValueError(
            f"event must be 1D of length {n_design}, got shape {event_raw.shape}"
        )

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if X_arr.ndim != 2 or X_arr.shape[0] != n_design:
        raise ValueError(
            f"X must have shape ({n_design}, p), got {X_arr.shape}"
        )
    p = int(X_arr.shape[1])
    if p == 0:
        raise ValueError("X must have at least 1 covariate column.")

    if weights is None:
        w_arr = np.ones(n_design, dtype=np.float64)
        weights_provided = False
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape[0] != n_design:
            raise ValueError(
                f"weights must be 1D of length {n_design}, got shape {w_arr.shape}"
            )
        weights_provided = True

    if domain is None:
        domain_mask = np.ones(n_design, dtype=bool)
    else:
        domain_mask = np.asarray(domain, dtype=bool)
        if domain_mask.ndim != 1 or domain_mask.shape[0] != n_design:
            raise ValueError(
                f"domain must be 1D bool of length {n_design}, got shape {domain_mask.shape}"
            )

    # Check weights validity on domain rows (non-domain rows may have 0 or NaN weights).
    if np.any(np.isnan(w_arr[domain_mask])):
        raise ValueError("weights contains NaN values inside domain.")
    if np.any(w_arr[domain_mask] < 0.0):
        raise ValueError("weights must be non-negative inside domain.")

    active = domain_mask & np.isfinite(w_arr) & (w_arr > 0.0)
    n_domain = int(np.sum(active))
    if n_domain == 0:
        raise ValueError("No active in-domain observations with positive weights.")

    # Validate active estimation fields (out-of-domain rows may contain NaNs).
    time_a = time_arr[active]
    if not np.all(np.isfinite(time_a)):
        raise ValueError("time contains non-finite values inside active domain.")

    event_a_float = np.asarray(event_raw[active], dtype=np.float64)
    if not np.all(np.isfinite(event_a_float)):
        raise ValueError("event contains non-finite values inside active domain.")
    if not np.all((event_a_float == 0.0) | (event_a_float == 1.0)):
        raise ValueError("event must be binary (0 or 1) inside active domain.")
    event_a = event_a_float.astype(np.int8)

    X_a = X_arr[active]
    if not np.all(np.isfinite(X_a)):
        raise ValueError("X contains non-finite values inside active domain.")

    w_a = w_arr[active]

    if entry is None:
        entry_a = None
    else:
        entry_arr = np.asarray(entry, dtype=np.float64)
        if entry_arr.ndim != 1 or entry_arr.shape[0] != n_design:
            raise ValueError(
                f"entry must be 1D of length {n_design}, got shape {entry_arr.shape}"
            )
        entry_a = entry_arr[active]
        if not np.all(np.isfinite(entry_a)):
            raise ValueError("entry contains non-finite values inside active domain.")
        if np.any(entry_a > time_a):
            raise ValueError("entry must be <= time for all active observations.")
        if np.any((event_a == 1) & (entry_a >= time_a)):
            raise ValueError(
                "entry must be strictly less than time for all active event observations."
            )

    if cox_strata is None:
        cox_strata_a = None
    else:
        cs_arr = np.asarray(cox_strata)
        if cs_arr.ndim != 1 or cs_arr.shape[0] != n_design:
            raise ValueError(
                f"cox_strata must be 1D of length {n_design}, got shape {cs_arr.shape}"
            )
        cox_strata_a = cs_arr[active]

    if survey_strata is not None:
        ss_arr = np.asarray(survey_strata)
        if ss_arr.ndim != 1 or ss_arr.shape[0] != n_design:
            raise ValueError(
                f"survey_strata must be 1D of length {n_design}, got shape {ss_arr.shape}"
            )
        if np.issubdtype(ss_arr.dtype, np.floating) and np.any(np.isnan(ss_arr)):
            raise ValueError("survey_strata contains NaN values.")
    else:
        ss_arr = None

    if survey_psu is not None:
        sp_arr = np.asarray(survey_psu)
        if sp_arr.ndim != 1 or sp_arr.shape[0] != n_design:
            raise ValueError(
                f"survey_psu must be 1D of length {n_design}, got shape {sp_arr.shape}"
            )
        if np.issubdtype(sp_arr.dtype, np.floating) and np.any(np.isnan(sp_arr)):
            raise ValueError("survey_psu contains NaN values.")
    else:
        sp_arr = None

    n_events = int(np.sum(event_a == 1))
    if n_events == 0:
        raise ValueError("No events observed inside active domain.")

    return {
        "ties": ties_norm,
        "n_design": n_design,
        "n_domain": n_domain,
        "n_events": n_events,
        "p": p,
        "active": active,
        "time_a": time_a,
        "event_a": event_a,
        "X_a": X_a,
        "w_a": w_a,
        "weights_provided": weights_provided,
        "entry_a": entry_a,
        "cox_strata_a": cox_strata_a,
        "survey_strata": ss_arr,
        "survey_psu": sp_arr,
    }


def _build_strata_structures(
    time_a: np.ndarray,
    event_a: np.ndarray,
    X_a: np.ndarray,
    w_a: np.ndarray,
    entry_a: np.ndarray | None,
    cox_strata_a: np.ndarray | None,
) -> list[_StratumData]:
    """Partition active rows by Cox strata and precompute textbook event-time indices."""
    n_a = len(time_a)
    if cox_strata_a is None:
        groups = [np.arange(n_a, dtype=np.int64)]
    else:
        # Preserve deterministic ordering by unique stratum label.
        _, inv = np.unique(cox_strata_a, return_inverse=True)
        n_strat = int(inv.max()) + 1
        groups = [np.flatnonzero(inv == s) for s in range(n_strat)]

    strata_list: list[_StratumData] = []
    for g_idx in groups:
        ev_s = event_a[g_idx]
        ev_local = np.flatnonzero(ev_s == 1)
        if ev_local.size == 0:
            # Stratum with no events contributes 0 to loglik, grad, hess, and scores.
            continue

        t_s = time_a[g_idx]
        X_s = X_a[g_idx]
        w_s = w_a[g_idx]
        e_s = None if entry_a is None else entry_a[g_idx]

        uft = np.unique(t_s[ev_local])
        K = int(uft.shape[0])

        # Group failing observations by unique event time index k in 0..K-1.
        ev_k = np.searchsorted(uft, t_s[ev_local])
        event_groups_py: list[list[int]] = [[] for _ in range(K)]
        for loc_i, k_val in zip(ev_local.tolist(), ev_k.tolist(), strict=True):
            event_groups_py[k_val].append(loc_i)
        event_groups = [np.asarray(lst, dtype=np.int64) for lst in event_groups_py]
        has_ties = any(len(grp) > 1 for grp in event_groups)

        # Exact risk set interval [k_start[i], k_end[i]]:
        #   entry is None:  uft[k] <= time[i]            -> k in [0, searchsorted(uft, time, 'right') - 1]
        #   entry not None: entry[i] < uft[k] <= time[i] -> k in [searchsorted(uft, entry, 'right'),
        #                                                         searchsorted(uft, time, 'right') - 1]
        k_end = np.searchsorted(uft, t_s, side="right") - 1
        if e_s is None:
            k_start = np.zeros(len(g_idx), dtype=np.int64)
        else:
            k_start = np.searchsorted(uft, e_s, side="right")

        enter_py: list[list[int]] = [[] for _ in range(K)]
        exit_py: list[list[int]] = [[] for _ in range(K)]
        for i in range(len(g_idx)):
            ks = int(k_start[i])
            ke = int(k_end[i])
            if ks <= ke:
                enter_py[ke].append(i)
                exit_py[ks].append(i)

        enter_at = [np.asarray(lst, dtype=np.int64) for lst in enter_py]
        exit_after = [np.asarray(lst, dtype=np.int64) for lst in exit_py]

        strata_list.append(
            _StratumData(
                global_idx=g_idx,
                time=t_s,
                event=ev_s,
                X=X_s,
                weights=w_s,
                entry=e_s,
                uft=uft,
                event_groups=event_groups,
                k_start=k_start,
                k_end=k_end,
                enter_at=enter_at,
                exit_after=exit_after,
                has_ties=has_ties,
            )
        )

    return strata_list


def _compute_stratum_risk_sums(
    st: _StratumData,
    r_s: np.ndarray,
    eta_s: np.ndarray,
    need_second_moment: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute risk-set sums S0[k], S1[k], and optionally S2[k] at each uft[k].

    Uses exact direct summation (zero floating-point subtraction) whenever
    left-truncation is active and either the problem is moderate in size or
    ``eta`` has wide dynamic range; otherwise uses exact backward sweep.
    """
    K = len(st.uft)
    n_s, p = st.X.shape

    use_direct = False
    if st.entry is not None:
        eta_span = float(np.max(eta_s) - np.min(eta_s)) if n_s > 0 else 0.0
        if K * n_s <= 250_000 or eta_span > 16.0:
            use_direct = True

    S0 = np.zeros(K, dtype=np.float64)
    S1 = np.zeros((K, p), dtype=np.float64)
    S2 = np.zeros((K, p, p), dtype=np.float64) if need_second_moment else None

    if use_direct:
        for k in range(K):
            in_risk = (st.k_start <= k) & (k <= st.k_end)
            if not np.any(in_risk):
                continue
            rk = r_s[in_risk]
            Xk = st.X[in_risk]
            S0[k] = float(np.sum(rk))
            S1[k] = rk @ Xk
            if need_second_moment and S2 is not None:
                S2[k] = (Xk.T * rk) @ Xk
    else:
        s0_run = 0.0
        s1_run = np.zeros(p, dtype=np.float64)
        s2_run = np.zeros((p, p), dtype=np.float64) if need_second_moment else None

        for k in range(K - 1, -1, -1):
            ent = st.enter_at[k]
            if ent.size > 0:
                re = r_s[ent]
                Xe = st.X[ent]
                s0_run += float(np.sum(re))
                s1_run += re @ Xe
                if need_second_moment and s2_run is not None:
                    s2_run += (Xe.T * re) @ Xe

            S0[k] = s0_run
            S1[k] = s1_run
            if need_second_moment and S2 is not None and s2_run is not None:
                S2[k] = s2_run

            ext = st.exit_after[k]
            if st.entry is not None and ext.size > 0:
                rx = r_s[ext]
                Xx = st.X[ext]
                s0_run -= float(np.sum(rx))
                s1_run -= rx @ Xx
                if need_second_moment and s2_run is not None:
                    s2_run -= (Xx.T * rx) @ Xx

    return S0, S1, S2


def _eval_strata_cox_terms(
    beta: np.ndarray,
    strata_list: list[_StratumData],
    ties: str,
    need_grad: bool = True,
    need_hess: bool = True,
    need_scores: bool = False,
    n_active: int | None = None,
) -> dict[str, Any]:
    """Textbook weighted Breslow/Efron partial log-likelihood, gradient, Hessian, and scores."""
    beta_arr = np.asarray(beta, dtype=np.float64)
    p = beta_arr.shape[0]

    loglik = 0.0
    grad = np.zeros(p, dtype=np.float64) if need_grad else None
    hess = np.zeros((p, p), dtype=np.float64) if need_hess else None
    scores = (
        np.zeros((n_active, p), dtype=np.float64)
        if (need_scores and n_active is not None)
        else None
    )

    for st in strata_list:
        K = len(st.uft)
        eta_raw = st.X @ beta_arr
        eta_shift = float(np.max(eta_raw))
        eta_c = eta_raw - eta_shift
        exp_eta = np.exp(eta_c)
        r_s = st.weights * exp_eta

        S0, S1, S2 = _compute_stratum_risk_sums(
            st, r_s, eta_c, need_second_moment=need_hess
        )

        # Arrays for O(1)-per-observation prefix-sum score residual accumulation.
        if need_scores:
            B0 = np.zeros(K, dtype=np.float64)
            B1 = np.zeros((K, p), dtype=np.float64)
            C0 = np.zeros(K, dtype=np.float64)
            C1 = np.zeros((K, p), dtype=np.float64)
            Xbar_avg = np.zeros((K, p), dtype=np.float64)

        for k in range(K):
            dk = st.event_groups[k]
            m_k = int(dk.size)
            w_dk = st.weights[dk]
            W_k = float(np.sum(w_dk))
            X_dk = st.X[dk]
            eta_dk_c = eta_c[dk]

            # Numerator contribution: sum_{i in D_k} w_i * (eta_i - eta_shift).
            # Shifting eta by eta_shift cancels identically with -W_k * log(exp(-eta_shift) * S0).
            loglik += float(np.dot(w_dk, eta_dk_c))
            if need_grad and grad is not None:
                grad += w_dk @ X_dk

            if ties == "breslow" or m_k == 1:
                s0_k = S0[k]
                if s0_k <= 0.0:
                    raise FloatingPointError(
                        f"Non-positive risk-set sum S0={s0_k} at event time {st.uft[k]}"
                    )
                xbar_k = S1[k] / s0_k
                loglik -= W_k * np.log(s0_k)
                if need_grad and grad is not None:
                    grad -= W_k * xbar_k
                if need_hess and hess is not None and S2 is not None:
                    hess -= W_k * (S2[k] / s0_k - np.outer(xbar_k, xbar_k))
                if need_scores:
                    b0_k = W_k / s0_k
                    B0[k] = b0_k
                    B1[k] = b0_k * xbar_k
                    C0[k] = b0_k
                    C1[k] = B1[k]
                    Xbar_avg[k] = xbar_k
            else:
                # Exact weighted Efron (R survival::coxph / survey::svycoxph):
                #   w_bar_k = W_k / m_k, a_l = l / m_k for l = 0..m_k-1,
                #   S_{0,l} = S_0 - a_l D_0, S_{1,l} = S_1 - a_l D_1, S_{2,l} = S_2 - a_l D_2.
                w_bar_k = W_k / float(m_k)
                r_dk = r_s[dk]
                D0_k = float(np.sum(r_dk))
                D1_k = r_dk @ X_dk
                D2_k = (X_dk.T * r_dk) @ X_dk if need_hess else None

                sum_log_s0 = 0.0
                sum_xbar = np.zeros(p, dtype=np.float64)
                sum_b0 = 0.0
                sum_b1 = np.zeros(p, dtype=np.float64)
                sum_c0 = 0.0
                sum_c1 = np.zeros(p, dtype=np.float64)

                for ell in range(m_k):
                    a_l = float(ell) / float(m_k)
                    s0_l = S0[k] - a_l * D0_k
                    if s0_l <= 0.0:
                        raise FloatingPointError(
                            f"Non-positive Efron denominator S0_l={s0_l} at event time {st.uft[k]}"
                        )
                    s1_l = S1[k] - a_l * D1_k
                    xbar_l = s1_l / s0_l

                    sum_log_s0 += np.log(s0_l)
                    sum_xbar += xbar_l

                    if need_hess and hess is not None and S2 is not None and D2_k is not None:
                        s2_l = S2[k] - a_l * D2_k
                        hess -= w_bar_k * (s2_l / s0_l - np.outer(xbar_l, xbar_l))

                    if need_scores:
                        inv_s0_l = 1.0 / s0_l
                        sum_b0 += inv_s0_l
                        sum_b1 += inv_s0_l * xbar_l
                        factor = (1.0 - a_l) * inv_s0_l
                        sum_c0 += factor
                        sum_c1 += factor * xbar_l

                loglik -= w_bar_k * sum_log_s0
                if need_grad and grad is not None:
                    grad -= w_bar_k * sum_xbar
                if need_scores:
                    B0[k] = w_bar_k * sum_b0
                    B1[k] = w_bar_k * sum_b1
                    C0[k] = w_bar_k * sum_c0
                    C1[k] = w_bar_k * sum_c1
                    Xbar_avg[k] = sum_xbar / float(m_k)

        if need_scores and scores is not None:
            # Prefix sums of non-event hazard increments over k = 0..K-1.
            P0 = np.concatenate(([0.0], np.cumsum(B0)))
            P1 = np.vstack((np.zeros((1, p), dtype=np.float64), np.cumsum(B1, axis=0)))

            n_s = len(st.global_idx)
            U_s = np.zeros((n_s, p), dtype=np.float64)

            for i in range(n_s):
                ks = int(st.k_start[i])
                ke = int(st.k_end[i])
                if ks > ke:
                    continue

                is_ev = int(st.event[i]) == 1
                # Non-event times in risk set: [ks, ke - 1] if event (fails at ke), else [ks, ke].
                k_non_end = ke - 1 if is_ev else ke
                if ks <= k_non_end:
                    h0 = P0[k_non_end + 1] - P0[ks]
                    h1 = P1[k_non_end + 1] - P1[ks]
                    U_s[i] -= r_s[i] * (h0 * st.X[i] - h1)

                if is_ev:
                    # Event occurs at uft[ke].
                    U_s[i] += st.weights[i] * (st.X[i] - Xbar_avg[ke])
                    U_s[i] -= r_s[i] * (C0[ke] * st.X[i] - C1[ke])

            scores[st.global_idx] = U_s

    return {
        "loglik": float(loglik),
        "grad": grad,
        "hess": hess,
        "score_residuals": scores,
    }


def compute_weighted_cox_terms(
    beta: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray | None = None,
    cox_strata: np.ndarray | None = None,
    entry: np.ndarray | None = None,
    domain: np.ndarray | None = None,
    ties: str = "efron",
) -> dict[str, Any]:
    """Evaluate exact weighted Cox partial log-likelihood, gradient, and Hessian at ``beta``."""
    prep = _prepare_inputs(
        time=time,
        event=event,
        X=X,
        weights=weights,
        survey_strata=None,
        survey_psu=None,
        cox_strata=cox_strata,
        entry=entry,
        domain=domain,
        ties=ties,
    )
    strata_list = _build_strata_structures(
        prep["time_a"],
        prep["event_a"],
        prep["X_a"],
        prep["w_a"],
        prep["entry_a"],
        prep["cox_strata_a"],
    )
    out = _eval_strata_cox_terms(
        beta=np.asarray(beta, dtype=np.float64),
        strata_list=strata_list,
        ties=prep["ties"],
        need_grad=True,
        need_hess=True,
        need_scores=False,
    )
    return {
        "loglik": out["loglik"],
        "grad": out["grad"],
        "hess": out["hess"],
    }


def compute_weighted_score_residuals(
    beta: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray | None = None,
    cox_strata: np.ndarray | None = None,
    entry: np.ndarray | None = None,
    domain: np.ndarray | None = None,
    ties: str = "efron",
) -> np.ndarray:
    """Compute exact full-design-aligned weighted Binder/Therneau-Grambsch score residuals.

    Out-of-domain and zero-weight observations receive exact zero score vectors so
    the returned matrix always has shape ``(n_design, p)``.
    """
    prep = _prepare_inputs(
        time=time,
        event=event,
        X=X,
        weights=weights,
        survey_strata=None,
        survey_psu=None,
        cox_strata=cox_strata,
        entry=entry,
        domain=domain,
        ties=ties,
    )
    strata_list = _build_strata_structures(
        prep["time_a"],
        prep["event_a"],
        prep["X_a"],
        prep["w_a"],
        prep["entry_a"],
        prep["cox_strata_a"],
    )
    out = _eval_strata_cox_terms(
        beta=np.asarray(beta, dtype=np.float64),
        strata_list=strata_list,
        ties=prep["ties"],
        need_grad=False,
        need_hess=False,
        need_scores=True,
        n_active=prep["n_domain"],
    )
    full_scores = np.zeros((prep["n_design"], prep["p"]), dtype=np.float64)
    full_scores[prep["active"]] = out["score_residuals"]
    return full_scores


def finite_difference_hessian(
    grad_fn: Any,
    beta: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Central finite-difference Jacobian of ``grad_fn`` (symmetrized)."""
    beta_arr = np.asarray(beta, dtype=np.float64)
    p = beta_arr.shape[0]
    H_fd = np.zeros((p, p), dtype=np.float64)
    for j in range(p):
        step = eps * max(1.0, abs(float(beta_arr[j])))
        b_plus = beta_arr.copy()
        b_minus = beta_arr.copy()
        b_plus[j] += step
        b_minus[j] -= step
        g_plus = np.asarray(grad_fn(b_plus), dtype=np.float64)
        g_minus = np.asarray(grad_fn(b_minus), dtype=np.float64)
        H_fd[:, j] = (g_plus - g_minus) / (2.0 * step)
    return 0.5 * (H_fd + H_fd.T)


def compute_binder_tsl_variance(
    score_residuals_full: np.ndarray,
    cov_model: np.ndarray,
    survey_strata: np.ndarray | None = None,
    survey_psu: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Binder (1992) complex-survey stratified PSU-clustered TSL variance.

    Preserves all full-design strata and PSUs even when some PSUs have zero
    in-domain observations (their PSU score total is zero and remains included
    in ``n_h`` and ``z_bar_h``).
    """
    U = np.asarray(score_residuals_full, dtype=np.float64)
    n_design, p = U.shape
    inv_info = np.asarray(cov_model, dtype=np.float64)
    warns: list[str] = []

    if survey_strata is None:
        strata_ids = np.zeros(n_design, dtype=np.int64)
    else:
        strata_ids = np.asarray(survey_strata)

    if survey_psu is None:
        psu_ids = np.arange(n_design, dtype=np.int64)
    else:
        psu_ids = np.asarray(survey_psu)

    # Group full-design rows by stratum h, and within h by PSU j.
    stratum_to_psu_totals: dict[Any, dict[Any, np.ndarray]] = {}
    for i in range(n_design):
        h = strata_ids[i].item() if hasattr(strata_ids[i], "item") else strata_ids[i]
        j = psu_ids[i].item() if hasattr(psu_ids[i], "item") else psu_ids[i]
        psu_map = stratum_to_psu_totals.get(h)
        if psu_map is None:
            psu_map = {}
            stratum_to_psu_totals[h] = psu_map
        if j not in psu_map:
            psu_map[j] = U[i].copy()
        else:
            psu_map[j] += U[i]

    n_strata_design = len(stratum_to_psu_totals)
    n_psu_design = sum(len(pm) for pm in stratum_to_psu_totals.values())
    df = int(n_psu_design - n_strata_design)

    V_score = np.zeros((p, p), dtype=np.float64)
    n_lonely = 0
    for psu_map in stratum_to_psu_totals.values():
        n_h = len(psu_map)
        if n_h < 2:
            n_lonely += 1
            continue
        Z_h = np.vstack(list(psu_map.values()))  # (n_h, p)
        z_bar = np.mean(Z_h, axis=0)
        centered = Z_h - z_bar[None, :]
        V_score += (float(n_h) / float(n_h - 1)) * (centered.T @ centered)

    if n_lonely > 0:
        warns.append(
            f"Encountered {n_lonely} singleton survey stratum/strata (n_h < 2); "
            "omitted from Binder V_score sum per n_h >= 2 convention."
        )

    cov_tsl = inv_info @ V_score @ inv_info
    cov_tsl = 0.5 * (cov_tsl + cov_tsl.T)

    # Lin-Wei (1989) observation-level unclustered sandwich: I^{-1} (U^T U) I^{-1}.
    B_linwei = U.T @ U
    cov_linwei = inv_info @ B_linwei @ inv_info
    cov_linwei = 0.5 * (cov_linwei + cov_linwei.T)

    return {
        "cov_tsl": cov_tsl,
        "cov_linwei": cov_linwei,
        "V_score": V_score,
        "n_strata_design": int(n_strata_design),
        "n_psu_design": int(n_psu_design),
        "df": df,
        "warnings": warns,
    }


def _invert_observed_information(
    hess: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Compute ``cov_model = (-hess)^{-1}`` with singularity check and symmetry enforcement."""
    info = -0.5 * (hess + hess.T)
    warns: list[str] = []
    p = info.shape[0]
    try:
        cond = float(np.linalg.cond(info))
        if not np.isfinite(cond) or cond > 1e14:
            warns.append(
                f"Observed information matrix is ill-conditioned (cond={cond:.3e}); using pinv."
            )
            cov = linalg.pinv(info)
        else:
            cov = linalg.solve(info, np.eye(p, dtype=np.float64), assume_a="sym")
    except linalg.LinAlgError:
        warns.append("Observed information matrix is singular; using pinv.")
        cov = linalg.pinv(info)
    cov = 0.5 * (cov + cov.T)
    return cov, warns


def _safe_se_from_cov(
    cov: np.ndarray, label: str, warns: list[str]
) -> np.ndarray:
    diag = np.diag(cov)
    if np.any(diag < -1e-12):
        warns.append(
            f"{label} covariance has negative diagonal entry (min={float(np.min(diag)):.3e}); clamped to 0."
        )
    return np.sqrt(np.maximum(diag, 0.0))


def _assemble_result_dict(
    coef: np.ndarray,
    cov_model: np.ndarray,
    score_residuals_full: np.ndarray,
    survey_strata: np.ndarray | None,
    survey_psu: np.ndarray | None,
    n_design: int,
    n_domain: int,
    n_events: int,
    loglik: float,
    loglik_null: float,
    converged: bool,
    n_iter: int,
    max_grad: float,
    ties: str,
    backend_used: str,
    warns: list[str],
    return_score_residuals: bool,
) -> dict[str, Any]:
    """Assemble standardized public output dictionary with TSL, Lin-Wei, and inference."""
    all_warnings = list(warns)

    binder = compute_binder_tsl_variance(
        score_residuals_full=score_residuals_full,
        cov_model=cov_model,
        survey_strata=survey_strata,
        survey_psu=survey_psu,
    )
    all_warnings.extend(binder["warnings"])

    cov_tsl = binder["cov_tsl"]
    cov_linwei = binder["cov_linwei"]
    df = int(binder["df"])

    se_model = _safe_se_from_cov(cov_model, "cov_model", all_warnings)
    se_linwei = _safe_se_from_cov(cov_linwei, "cov_linwei", all_warnings)
    se_tsl = _safe_se_from_cov(cov_tsl, "cov_tsl", all_warnings)

    hr = np.exp(coef)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se_tsl > 0.0, coef / se_tsl, np.nan)

    z_crit = float(stats.norm.ppf(0.975))
    p_value_z = 2.0 * stats.norm.sf(np.abs(t_stat))
    ci95_low_hr_z = np.exp(coef - z_crit * se_tsl)
    ci95_high_hr_z = np.exp(coef + z_crit * se_tsl)

    if df > 0:
        t_crit = float(stats.t.ppf(0.975, df=df))
        p_value_t = 2.0 * stats.t.sf(np.abs(t_stat), df=df)
        ci95_low_hr_t = np.exp(coef - t_crit * se_tsl)
        ci95_high_hr_t = np.exp(coef + t_crit * se_tsl)
    else:
        all_warnings.append(f"Non-positive design df={df}; Student-t inference set to NaN.")
        nan_vec = np.full_like(coef, np.nan)
        p_value_t = nan_vec.copy()
        ci95_low_hr_t = nan_vec.copy()
        ci95_high_hr_t = nan_vec.copy()

    result: dict[str, Any] = {
        "coef": coef,
        "hr": hr,
        "se_model": se_model,
        "se_linwei": se_linwei,
        "se_tsl": se_tsl,
        "cov_model": cov_model,
        "cov_linwei": cov_linwei,
        "cov_tsl": cov_tsl,
        "t_stat": t_stat,
        "p_value_t": p_value_t,
        "p_value_z": p_value_z,
        "ci95_low_hr_t": ci95_low_hr_t,
        "ci95_high_hr_t": ci95_high_hr_t,
        "ci95_low_hr_z": ci95_low_hr_z,
        "ci95_high_hr_z": ci95_high_hr_z,
        "df": df,
        "n_design": int(n_design),
        "n_domain": int(n_domain),
        "n_events": int(n_events),
        "n_strata_design": int(binder["n_strata_design"]),
        "n_psu_design": int(binder["n_psu_design"]),
        "loglik": float(loglik),
        "loglik_null": float(loglik_null),
        "converged": bool(converged),
        "n_iter": int(n_iter),
        "max_grad": float(max_grad),
        "warnings": all_warnings,
        "ties": ties,
        "backend_used": backend_used,
    }
    if return_score_residuals:
        result["score_residuals"] = score_residuals_full
    return result


def _entry_coincides_with_event_time(
    strata_list: list[_StratumData],
) -> bool:
    """Return True if any active observation has ``entry_j == uft[k]`` in its stratum.

    ``statsmodels.PHReg`` uses closed-left ``entry_j <= t <= T_j`` risk sets, whereas
    counting-process Cox uses open-left ``entry_j < t <= T_j``. They agree identically
    whenever no ``entry_j`` equals a failure time ``uft[k]`` in the same stratum.
    """
    for st in strata_list:
        if st.entry is None:
            continue
        idx = np.searchsorted(st.uft, st.entry)
        valid = idx < len(st.uft)
        if np.any(valid) and np.any(st.uft[idx[valid]] == st.entry[valid]):
            return True
    return False


def fit_cox_statsmodels_unweighted(
    time: np.ndarray,
    event: np.ndarray,
    X: np.ndarray,
    survey_strata: np.ndarray | None = None,
    survey_psu: np.ndarray | None = None,
    cox_strata: np.ndarray | None = None,
    entry: np.ndarray | None = None,
    domain: np.ndarray | None = None,
    ties: str = "efron",
    max_iter: int = 100,
    tol: float = 1e-11,
    return_score_residuals: bool = False,
) -> dict[str, Any]:
    """Fit an unweighted Cox PH model directly via ``statsmodels.PHReg`` + Binder TSL."""
    prep = _prepare_inputs(
        time=time,
        event=event,
        X=X,
        weights=None,
        survey_strata=survey_strata,
        survey_psu=survey_psu,
        cox_strata=cox_strata,
        entry=entry,
        domain=domain,
        ties=ties,
    )
    warns: list[str] = []

    time_a = prep["time_a"]
    event_a = prep["event_a"]
    X_a = prep["X_a"]
    entry_a = prep["entry_a"]
    cox_strata_a = prep["cox_strata_a"]
    ties_norm = prep["ties"]

    if cox_strata_a is not None:
        _, strata_codes = np.unique(cox_strata_a, return_inverse=True)
    else:
        strata_codes = None

    model = PHReg(
        endog=time_a,
        exog=X_a,
        status=event_a,
        entry=entry_a,
        strata=strata_codes,
        ties=ties_norm,
    )

    # Track Newton iterations without altering PHReg behavior.
    eval_counter = {"hess": 0}
    orig_hess = model.hessian

    def _counted_hess(params: np.ndarray) -> np.ndarray:
        eval_counter["hess"] += 1
        return orig_hess(params)

    model.hessian = _counted_hess  # type: ignore[method-assign]
    fit_tol = min(float(tol), 1e-12)
    res = model.fit(method="newton", tol=fit_tol, maxiter=int(max_iter), disp=False)
    model.hessian = orig_hess  # type: ignore[method-assign]

    coef = np.asarray(res.params, dtype=np.float64)
    p = prep["p"]
    loglik = float(model.loglike(coef))
    loglik_null = float(model.loglike(np.zeros(p, dtype=np.float64)))
    grad = np.asarray(model.score(coef), dtype=np.float64)
    hess = np.asarray(model.hessian(coef), dtype=np.float64)
    max_grad = float(np.max(np.abs(grad)))
    n_iter = max(1, eval_counter["hess"] - 1)

    cov_model, inv_warns = _invert_observed_information(hess)
    warns.extend(inv_warns)

    # Upstream statsmodels 0.15.0 PHReg.score_residuals has two known limitations:
    # (1) It uses the Breslow score formula even when ties='efron' (nonzero sum on ties).
    # (2) When entry is not None, PHReg's backward set update permanently retains any
    #     censored subject lying strictly between two event times (uft[k] < entry <= time < uft[k+1]),
    #     causing non-zero score residuals for zero-risk-set subjects and sum(U_i) != 0.
    # (3) Subjects outside all risk sets are marked NaN instead of 0.0.
    strata_list = _build_strata_structures(
        time_a, event_a, X_a, prep["w_a"], entry_a, cox_strata_a
    )
    has_any_ties = any(st.has_ties for st in strata_list)

    if entry_a is not None:
        warns.append(
            "Left-truncation (entry) active: retaining statsmodels.PHReg MLE/Hessian and "
            "computing exact counting-process score residuals via compute_weighted_score_residuals "
            "to avoid upstream statsmodels 0.15.0 PHReg.score_residuals left-truncation bug."
        )
        score_residuals_full = compute_weighted_score_residuals(
            beta=coef,
            time=time,
            event=event,
            X=X,
            weights=None,
            cox_strata=cox_strata,
            entry=entry,
            domain=prep["active"],
            ties=ties_norm,
        )
        backend_used = f"statsmodels_phreg_{ties_norm}_exact_scores"
    elif ties_norm == "breslow" or not has_any_ties:
        sr_active = np.asarray(res.score_residuals, dtype=np.float64)
        sr_active = np.nan_to_num(sr_active, nan=0.0)
        score_residuals_full = np.zeros((prep["n_design"], p), dtype=np.float64)
        score_residuals_full[prep["active"]] = sr_active
        backend_used = f"statsmodels_phreg_{ties_norm}"
    else:
        # Exact Efron score residuals at PHReg's exact Efron MLE (satisfying sum U_i = 0).
        score_residuals_full = compute_weighted_score_residuals(
            beta=coef,
            time=time,
            event=event,
            X=X,
            weights=None,
            cox_strata=cox_strata,
            entry=None,
            domain=prep["active"],
            ties="efron",
        )
        backend_used = "statsmodels_phreg_efron_exact_scores"

    scale_denom = max(1.0, float(prep["n_events"]))
    converged = bool(np.all(np.isfinite(coef)) and (max_grad / scale_denom <= max(tol, 1e-9)))
    if not converged:
        warns.append(
            f"statsmodels PHReg did not satisfy gradient tolerance (max_grad={max_grad:.3e})."
        )

    return _assemble_result_dict(
        coef=coef,
        cov_model=cov_model,
        score_residuals_full=score_residuals_full,
        survey_strata=prep["survey_strata"],
        survey_psu=prep["survey_psu"],
        n_design=prep["n_design"],
        n_domain=prep["n_domain"],
        n_events=prep["n_events"],
        loglik=loglik,
        loglik_null=loglik_null,
        converged=converged,
        n_iter=n_iter,
        max_grad=max_grad,
        ties=ties_norm,
        backend_used=backend_used,
        warns=warns,
        return_score_residuals=return_score_residuals,
    )


def fit_cox_statsmodels_freq_expanded(
    time: np.ndarray,
    event: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray,
    survey_strata: np.ndarray | None = None,
    survey_psu: np.ndarray | None = None,
    cox_strata: np.ndarray | None = None,
    entry: np.ndarray | None = None,
    domain: np.ndarray | None = None,
    ties: str = "breslow",
    max_iter: int = 100,
    tol: float = 1e-11,
    return_score_residuals: bool = False,
) -> dict[str, Any]:
    """Cross-check weighted Breslow Cox via integer frequency expansion into ``PHReg``."""
    if str(ties).strip().lower() != "breslow":
        raise ValueError(
            "Frequency expansion equivalence into statsmodels.PHReg holds for ties='breslow' only."
        )
    prep = _prepare_inputs(
        time=time,
        event=event,
        X=X,
        weights=weights,
        survey_strata=survey_strata,
        survey_psu=survey_psu,
        cox_strata=cox_strata,
        entry=entry,
        domain=domain,
        ties="breslow",
    )
    w_a = prep["w_a"]
    w_int = np.rint(w_a).astype(np.int64)
    if not np.allclose(w_a, w_int, rtol=0.0, atol=1e-12) or np.any(w_int < 1):
        raise ValueError(
            "fit_cox_statsmodels_freq_expanded requires positive integer weights on active rows."
        )

    time_exp = np.repeat(prep["time_a"], w_int)
    event_exp = np.repeat(prep["event_a"], w_int)
    X_exp = np.repeat(prep["X_a"], w_int, axis=0)
    entry_exp = None if prep["entry_a"] is None else np.repeat(prep["entry_a"], w_int)
    if prep["cox_strata_a"] is not None:
        _, strata_codes = np.unique(prep["cox_strata_a"], return_inverse=True)
        strata_exp = np.repeat(strata_codes, w_int)
    else:
        strata_exp = None

    model = PHReg(
        endog=time_exp,
        exog=X_exp,
        status=event_exp,
        entry=entry_exp,
        strata=strata_exp,
        ties="breslow",
    )
    res = model.fit(method="newton", tol=min(float(tol), 1e-12), maxiter=int(max_iter), disp=False)

    coef = np.asarray(res.params, dtype=np.float64)
    p = prep["p"]
    loglik = float(model.loglike(coef))
    loglik_null = float(model.loglike(np.zeros(p, dtype=np.float64)))
    grad = np.asarray(model.score(coef), dtype=np.float64)
    hess = np.asarray(model.hessian(coef), dtype=np.float64)
    max_grad = float(np.max(np.abs(grad)))

    cov_model, warns = _invert_observed_information(hess)

    if prep["entry_a"] is not None:
        warns.append(
            "Left-truncation (entry) active: retaining freq-expanded statsmodels.PHReg MLE/Hessian "
            "and computing exact counting-process score residuals via compute_weighted_score_residuals "
            "to avoid upstream statsmodels 0.15.0 PHReg.score_residuals left-truncation bug."
        )
        score_residuals_full = compute_weighted_score_residuals(
            beta=coef,
            time=time,
            event=event,
            X=X,
            weights=weights,
            cox_strata=cox_strata,
            entry=entry,
            domain=prep["active"],
            ties="breslow",
        )
    else:
        # Collapse expanded score residuals back to each original active observation.
        sr_exp = np.nan_to_num(np.asarray(res.score_residuals, dtype=np.float64), nan=0.0)
        orig_ids = np.repeat(np.arange(prep["n_domain"], dtype=np.int64), w_int)
        sr_active = np.zeros((prep["n_domain"], p), dtype=np.float64)
        np.add.at(sr_active, orig_ids, sr_exp)

        score_residuals_full = np.zeros((prep["n_design"], p), dtype=np.float64)
        score_residuals_full[prep["active"]] = sr_active

    total_w = float(np.sum(w_a))
    converged = bool(np.all(np.isfinite(coef)) and (max_grad / max(1.0, total_w) <= max(tol, 1e-9)))

    return _assemble_result_dict(
        coef=coef,
        cov_model=cov_model,
        score_residuals_full=score_residuals_full,
        survey_strata=prep["survey_strata"],
        survey_psu=prep["survey_psu"],
        n_design=prep["n_design"],
        n_domain=prep["n_domain"],
        n_events=prep["n_events"],
        loglik=loglik,
        loglik_null=loglik_null,
        converged=converged,
        n_iter=-1,
        max_grad=max_grad,
        ties="breslow",
        backend_used="statsmodels_phreg_freq_expanded_breslow",
        warns=warns,
        return_score_residuals=return_score_residuals,
    )


def _fit_cox_scipy_weighted(
    prep: dict[str, Any],
    max_iter: int,
    tol: float,
    return_score_residuals: bool,
    extra_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Independent weighted Cox solver via ``scipy.optimize.minimize`` on textbook likelihood."""
    warns = list(extra_warnings or [])
    ties_norm = prep["ties"]
    p = prep["p"]

    time_a = prep["time_a"]
    event_a = prep["event_a"]
    X_a = prep["X_a"]
    w_a = prep["w_a"]
    entry_a = prep["entry_a"]
    cox_strata_a = prep["cox_strata_a"]

    # Standardize covariates and normalize weights ONLY during optimization for
    # numerical conditioning; final likelihood, Hessian, and score residuals are
    # evaluated directly on the original unscaled X and weights.
    w_mean = float(np.mean(w_a))
    w_norm = w_a / w_mean
    w_sum_norm = float(np.sum(w_norm))

    x_mean = (w_norm @ X_a) / w_sum_norm
    X_centered = X_a - x_mean[None, :]
    x_var = (w_norm @ (X_centered ** 2)) / w_sum_norm
    x_std = np.sqrt(np.maximum(x_var, 0.0))
    x_scale = np.where(x_std > 1e-12, x_std, 1.0)
    X_scaled = X_centered / x_scale[None, :]

    strata_scaled = _build_strata_structures(
        time_a, event_a, X_scaled, w_norm, entry_a, cox_strata_a
    )
    if not strata_scaled:
        raise ValueError("No informative strata with events remain after stratification.")

    obj_scale = max(1.0, float(np.sum(w_norm[event_a == 1])))

    def neg_ll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        out = _eval_strata_cox_terms(
            beta=theta,
            strata_list=strata_scaled,
            ties=ties_norm,
            need_grad=True,
            need_hess=False,
            need_scores=False,
        )
        return -out["loglik"] / obj_scale, -out["grad"] / obj_scale

    def neg_hess(theta: np.ndarray) -> np.ndarray:
        out = _eval_strata_cox_terms(
            beta=theta,
            strata_list=strata_scaled,
            ties=ties_norm,
            need_grad=False,
            need_hess=True,
            need_scores=False,
        )
        return -out["hess"] / obj_scale

    theta0 = np.zeros(p, dtype=np.float64)
    gtol_opt = min(float(tol), 1e-12)

    opt_res = optimize.minimize(
        fun=neg_ll_and_grad,
        x0=theta0,
        method="trust-ncg",
        jac=True,
        hess=neg_hess,
        options={"gtol": gtol_opt, "maxiter": int(max_iter)},
    )
    theta_hat = np.asarray(opt_res.x, dtype=np.float64)
    n_iter = int(getattr(opt_res, "nit", 0))

    # Check normalized gradient; if trust-ncg stopped early, polish via BFGS.
    _, g_scaled = neg_ll_and_grad(theta_hat)
    if not np.isfinite(g_scaled).all() or float(np.max(np.abs(g_scaled))) > max(tol, 1e-11):
        opt_bfgs = optimize.minimize(
            fun=neg_ll_and_grad,
            x0=theta_hat if np.all(np.isfinite(theta_hat)) else theta0,
            method="BFGS",
            jac=True,
            options={"gtol": gtol_opt, "maxiter": int(max_iter)},
        )
        theta_bfgs = np.asarray(opt_bfgs.x, dtype=np.float64)
        _, g_bfgs = neg_ll_and_grad(theta_bfgs)
        if np.all(np.isfinite(g_bfgs)) and (
            not np.all(np.isfinite(g_scaled))
            or float(np.max(np.abs(g_bfgs))) < float(np.max(np.abs(g_scaled)))
        ):
            theta_hat = theta_bfgs
            g_scaled = g_bfgs
            n_iter += int(getattr(opt_bfgs, "nit", 0))

    # One or two exact safeguarded Newton polish steps if gradient is still > tol.
    for _ in range(5):
        if float(np.max(np.abs(g_scaled))) <= gtol_opt:
            break
        H_sc = neg_hess(theta_hat)
        try:
            step = linalg.solve(H_sc, -g_scaled, assume_a="sym")
        except linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        cur_f, _ = neg_ll_and_grad(theta_hat)
        alpha = 1.0
        accepted = False
        while alpha >= 1.0 / 1024.0:
            cand = theta_hat + alpha * step
            try:
                cand_f, cand_g = neg_ll_and_grad(cand)
            except FloatingPointError:
                alpha *= 0.5
                continue
            if np.isfinite(cand_f) and (
                cand_f <= cur_f + 1e-15 or float(np.max(np.abs(cand_g))) < float(np.max(np.abs(g_scaled)))
            ):
                theta_hat = cand
                g_scaled = cand_g
                n_iter += 1
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    # Transform parameters back to original covariate scale.
    coef = theta_hat / x_scale

    # Evaluate final exact quantities on original unscaled X and weights.
    strata_raw = _build_strata_structures(
        time_a, event_a, X_a, w_a, entry_a, cox_strata_a
    )
    null_out = _eval_strata_cox_terms(
        beta=np.zeros(p, dtype=np.float64),
        strata_list=strata_raw,
        ties=ties_norm,
        need_grad=False,
        need_hess=False,
        need_scores=False,
    )
    final_out = _eval_strata_cox_terms(
        beta=coef,
        strata_list=strata_raw,
        ties=ties_norm,
        need_grad=True,
        need_hess=True,
        need_scores=True,
        n_active=prep["n_domain"],
    )

    loglik = float(final_out["loglik"])
    loglik_null = float(null_out["loglik"])
    grad_raw = final_out["grad"]
    hess_raw = final_out["hess"]
    max_grad = float(np.max(np.abs(grad_raw)))

    cov_model, inv_warns = _invert_observed_information(hess_raw)
    warns.extend(inv_warns)

    score_residuals_full = np.zeros((prep["n_design"], p), dtype=np.float64)
    score_residuals_full[prep["active"]] = final_out["score_residuals"]

    # Scale-invariant convergence check (handles NHANES weights ~1e5 cleanly).
    norm_grad_inf = float(np.max(np.abs(g_scaled)))
    converged = bool(np.all(np.isfinite(coef)) and norm_grad_inf <= max(tol, 1e-9))
    if not converged:
        warns.append(
            f"Weighted Cox optimization did not satisfy tolerance "
            f"(normalized max_grad={norm_grad_inf:.3e}, raw max_grad={max_grad:.3e})."
        )

    return _assemble_result_dict(
        coef=coef,
        cov_model=cov_model,
        score_residuals_full=score_residuals_full,
        survey_strata=prep["survey_strata"],
        survey_psu=prep["survey_psu"],
        n_design=prep["n_design"],
        n_domain=prep["n_domain"],
        n_events=prep["n_events"],
        loglik=loglik,
        loglik_null=loglik_null,
        converged=converged,
        n_iter=n_iter,
        max_grad=max_grad,
        ties=ties_norm,
        backend_used=f"scipy_weighted_{ties_norm}",
        warns=warns,
        return_score_residuals=return_score_residuals,
    )


def fit_cox_reference(
    time: np.ndarray,
    event: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray | None = None,
    survey_strata: np.ndarray | None = None,
    survey_psu: np.ndarray | None = None,
    cox_strata: np.ndarray | None = None,
    entry: np.ndarray | None = None,
    domain: np.ndarray | None = None,
    ties: str = "efron",
    use_statsmodels_when_unweighted: bool = True,
    max_iter: int = 100,
    tol: float = 1e-11,
    return_score_residuals: bool = False,
) -> dict[str, Any]:
    """Fit complex-survey Cox PH model using independent reference backends.

    Dispatches to ``statsmodels.PHReg`` when unweighted (all active weights == 1)
    and ``use_statsmodels_when_unweighted=True`` (provided ``PHReg``'s non-negative
    time and closed/open entry boundary assumptions agree identically with
    ``(entry, time]``). Otherwise uses the independent textbook weighted
    partial-likelihood backend with ``scipy.optimize.minimize``.
    """
    prep = _prepare_inputs(
        time=time,
        event=event,
        X=X,
        weights=weights,
        survey_strata=survey_strata,
        survey_psu=survey_psu,
        cox_strata=cox_strata,
        entry=entry,
        domain=domain,
        ties=ties,
    )

    is_unweighted = (not prep["weights_provided"]) or bool(
        np.allclose(prep["w_a"], 1.0, rtol=0.0, atol=1e-15)
    )

    fallback_warnings: list[str] = []
    if use_statsmodels_when_unweighted and is_unweighted:
        can_use_phreg = True
        if np.any(prep["time_a"] < 0.0):
            can_use_phreg = False
            fallback_warnings.append(
                "Negative survival times detected; falling back from statsmodels.PHReg "
                "to exact scipy backend."
            )
        elif prep["entry_a"] is not None:
            if np.any(prep["entry_a"] < 0.0):
                can_use_phreg = False
                fallback_warnings.append(
                    "Negative entry times detected; falling back from statsmodels.PHReg "
                    "to exact scipy backend."
                )
            else:
                strata_check = _build_strata_structures(
                    prep["time_a"],
                    prep["event_a"],
                    prep["X_a"],
                    prep["w_a"],
                    prep["entry_a"],
                    prep["cox_strata_a"],
                )
                if _entry_coincides_with_event_time(strata_check):
                    can_use_phreg = False
                    fallback_warnings.append(
                        "Entry time coincides with an observed failure time in the same stratum; "
                        "falling back from statsmodels.PHReg (entry <= t) to exact scipy backend "
                        "for counting-process (entry < t <= time) risk sets."
                    )

        if can_use_phreg:
            return fit_cox_statsmodels_unweighted(
                time=time,
                event=event,
                X=X,
                survey_strata=survey_strata,
                survey_psu=survey_psu,
                cox_strata=cox_strata,
                entry=entry,
                domain=prep["active"],
                ties=prep["ties"],
                max_iter=max_iter,
                tol=tol,
                return_score_residuals=return_score_residuals,
            )

    return _fit_cox_scipy_weighted(
        prep=prep,
        max_iter=max_iter,
        tol=tol,
        return_score_residuals=return_score_residuals,
        extra_warnings=fallback_warnings,
    )
