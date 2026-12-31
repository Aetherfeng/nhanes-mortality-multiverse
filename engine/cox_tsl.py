"""Fast vectorized complex-survey Cox Proportional Hazards engine with TSL variance.

Implements weighted Breslow and Efron partial likelihood estimation with optional
Cox baseline-hazard stratification and left-truncation (age-as-timescale), paired
with exact Binder (1992) / Lin & Wei (1989) Taylor Series Linearization (TSL)
PSU-clustered complex-survey variance estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg, special, stats


_Z_CRIT_95 = float(stats.norm.ppf(0.975))


@dataclass
class _StratumData:
    """Precomputed vectorized structures for a single Cox baseline stratum."""

    orig_idx: np.ndarray          # (n_s,) indices into 0..N_design-1
    Z: np.ndarray                 # (n_s, p) standardized covariates (C-contiguous)
    w: np.ndarray                 # (n_s,) normalized positive weights
    idx_end: np.ndarray           # (n_s,) number of unique event times <= time
    idx_start: np.ndarray | None  # (n_s,) number of unique event times <= entry (or None)
    n_unique_events: int          # K
    W_t: np.ndarray               # (K,) sum of normalized event weights at each s_k
    W_total: float                # sum(W_t)
    sum_wZ_ev: np.ndarray         # (p,) sum_{i in events} w_i * Z_i
    ev_idx: np.ndarray            # (M,) event row indices (sorted by k_ev)
    k_ev: np.ndarray              # (M,) event time index in 0..K-1 for each event
    ev_splits: np.ndarray         # (K,) start offsets into ev_idx for reduceat
    m_counts: np.ndarray          # (K,) event multiplicities at each s_k
    use_efron: bool               # True iff ties == "efron" and any m_counts > 1
    # Contiguous active slice for B_end reduceat (stratum rows sorted by active/idx_end)
    act_start: int                # start index of active rows in stratum arrays
    end_u: np.ndarray             # unique bucket indices in 0..K-1 for B_end
    end_splits: np.ndarray        # reduceat splits within [act_start:] for B_end
    # Left-truncation subtraction grouping (only when idx_start is not None)
    start_order: np.ndarray | None
    start_u: np.ndarray | None
    start_splits: np.ndarray | None
    # Efron precomputed 1D fractional arrays (only when use_efron; NO (M, p) arrays!)
    ev_time_idx: np.ndarray | None
    w_bar_rep: np.ndarray | None
    frac: np.ndarray | None
    one_minus_frac: np.ndarray | None
    one_minus_frac_sq: np.ndarray | None
    # Reusable (n_s, p) scratch buffer to avoid repeated mmap/page-fault allocations
    work_buf: np.ndarray


@dataclass
class _StratumEvalCache:
    """Cached final-iteration intermediates for zero-recomputation score residuals."""

    r: np.ndarray
    A_eff: np.ndarray
    # Breslow fields (when not use_efron)
    c_S: np.ndarray | None = None
    Xbar: np.ndarray | None = None
    # Efron fields (when use_efron; all (K,) or (K, p) — never (M, p)!)
    S0: np.ndarray | None = None
    R1_bar: np.ndarray | None = None
    D1_bar: np.ndarray | None = None
    q0: np.ndarray | None = None
    q1: np.ndarray | None = None
    p0: np.ndarray | None = None
    p1: np.ndarray | None = None
    p2: np.ndarray | None = None


def _sorted_unique_splits(sorted_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find unique values and first-occurrence indices in a non-decreasing 1D array in O(N)."""
    n = int(sorted_arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=sorted_arr.dtype), np.empty(0, dtype=np.intp)
    chg = np.flatnonzero(sorted_arr[1:] != sorted_arr[:-1]) + 1
    splits = np.empty(chg.shape[0] + 1, dtype=np.intp)
    splits[0] = 0
    splits[1:] = chg
    return sorted_arr[splits], splits


def _fast_encode_1d(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Map 1D array values to contiguous integer codes 0..n_unique-1.

    Uses an O(N) lookup table for bounded integer arrays (typical NHANES strata/PSUs)
    and falls back to `np.unique(..., return_inverse=True)` otherwise.
    """
    if arr.size == 0:
        return np.empty(0, dtype=np.int64), 0
    if np.issubdtype(arr.dtype, np.integer):
        a_min = int(arr.min())
        a_max = int(arr.max())
        span = a_max - a_min + 1
        if span <= 131072:
            shifted = arr - a_min
            present = np.zeros(span, dtype=bool)
            present[shifted] = True
            n_unique = int(present.sum())
            lut = np.empty(span, dtype=np.int64)
            lut[present] = np.arange(n_unique, dtype=np.int64)
            return lut[shifted], n_unique
    u, inv = np.unique(arr, return_inverse=True)
    return inv.astype(np.int64, copy=False), int(u.shape[0])


def _build_stratum_data(
    orig_idx: np.ndarray,
    time_s: np.ndarray,
    event_s: np.ndarray,
    Z_s: np.ndarray,
    w_s: np.ndarray,
    entry_s: np.ndarray | None,
    ties: str,
) -> _StratumData | None:
    """Precompute sorting and grouping arrays for one Cox stratum.

    Returns None if the stratum has zero events.
    """
    ev_mask = event_s
    if not np.any(ev_mask):
        return None

    s_times = np.unique(time_s[ev_mask])
    K = int(s_times.shape[0])

    idx_end = np.searchsorted(s_times, time_s, side="right")
    has_entry = entry_s is not None
    idx_start = np.searchsorted(s_times, entry_s, side="right") if has_entry else None

    if not has_entry:
        order = np.argsort(idx_end, kind="mergesort")
        orig_idx = orig_idx[order]
        Z_s = np.ascontiguousarray(Z_s[order], dtype=np.float64)
        w_s = np.ascontiguousarray(w_s[order], dtype=np.float64)
        ev_mask = ev_mask[order]
        idx_end = idx_end[order]

        act_start = int(np.searchsorted(idx_end, 1, side="left"))
        active_buckets = idx_end[act_start:] - 1
        end_u, end_splits = _sorted_unique_splits(active_buckets)
        start_order = None
        start_u = None
        start_splits = None
    else:
        act_flag = idx_end > idx_start
        sort_key = np.where(act_flag, idx_end, 0)
        order = np.argsort(sort_key, kind="mergesort")
        orig_idx = orig_idx[order]
        Z_s = np.ascontiguousarray(Z_s[order], dtype=np.float64)
        w_s = np.ascontiguousarray(w_s[order], dtype=np.float64)
        ev_mask = ev_mask[order]
        idx_end = idx_end[order]
        idx_start = idx_start[order]
        sort_key = sort_key[order]

        act_start = int(np.searchsorted(sort_key, 1, side="left"))
        active_buckets = idx_end[act_start:] - 1
        end_u, end_splits = _sorted_unique_splits(active_buckets)

        sub_rel = np.flatnonzero(idx_start[act_start:] > 0)
        if sub_rel.size > 0:
            sub_rows = sub_rel + act_start
            start_b = idx_start[sub_rows] - 1
            so = np.argsort(start_b, kind="mergesort")
            start_order = sub_rows[so]
            start_u, start_splits = _sorted_unique_splits(start_b[so])
        else:
            start_order = np.empty(0, dtype=np.intp)
            start_u = np.empty(0, dtype=np.intp)
            start_splits = np.empty(0, dtype=np.intp)

    # Event indices are ALREADY sorted by idx_end (hence k_ev)
    ev_idx = np.flatnonzero(ev_mask)
    k_ev = idx_end[ev_idx] - 1
    _, ev_splits = _sorted_unique_splits(k_ev)
    m_counts = np.empty(K, dtype=np.intp)
    if K > 1:
        m_counts[:-1] = ev_splits[1:] - ev_splits[:-1]
    m_counts[-1] = k_ev.shape[0] - ev_splits[-1]

    W_t = np.add.reduceat(w_s[ev_idx], ev_splits)
    W_total = float(np.sum(W_t))
    sum_wZ_ev = w_s[ev_idx] @ Z_s[ev_idx]

    use_efron = (ties == "efron") and bool(np.any(m_counts > 1))
    if use_efron:
        M = int(ev_idx.shape[0])
        ev_time_idx = np.repeat(np.arange(K, dtype=np.intp), m_counts)
        w_bar = W_t / m_counts
        w_bar_rep = np.repeat(w_bar, m_counts)
        starts = ev_splits
        ell = np.arange(M, dtype=np.float64) - np.repeat(starts, m_counts)
        frac = ell / np.repeat(m_counts, m_counts)
        one_minus_frac = 1.0 - frac
        one_minus_frac_sq = one_minus_frac * one_minus_frac
    else:
        ev_time_idx = None
        w_bar_rep = None
        frac = None
        one_minus_frac = None
        one_minus_frac_sq = None

    work_buf = np.empty_like(Z_s)

    return _StratumData(
        orig_idx=orig_idx,
        Z=Z_s,
        w=w_s,
        idx_end=idx_end,
        idx_start=idx_start,
        n_unique_events=K,
        W_t=W_t,
        W_total=W_total,
        sum_wZ_ev=sum_wZ_ev,
        ev_idx=ev_idx,
        k_ev=k_ev,
        ev_splits=ev_splits,
        m_counts=m_counts,
        use_efron=use_efron,
        act_start=act_start,
        end_u=end_u,
        end_splits=end_splits,
        start_order=start_order,
        start_u=start_u,
        start_splits=start_splits,
        ev_time_idx=ev_time_idx,
        w_bar_rep=w_bar_rep,
        frac=frac,
        one_minus_frac=one_minus_frac,
        one_minus_frac_sq=one_minus_frac_sq,
        work_buf=work_buf,
    )


def _compute_risk_sums(
    st: _StratumData,
    r: np.ndarray,
    rZ: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute S0 (K,) and optionally S1 (K, p) for a single Cox stratum."""
    K = st.n_unique_events
    need_s1 = rZ is not None
    p = rZ.shape[1] if need_s1 else 0

    B_end0 = np.zeros(K, dtype=np.float64)
    B_end0[st.end_u] = np.add.reduceat(r[st.act_start :], st.end_splits)

    if st.idx_start is None:
        S0 = np.cumsum(B_end0[::-1])[::-1]
        if not need_s1:
            return S0, None
        B_end1 = np.zeros((K, p), dtype=np.float64)
        B_end1[st.end_u] = np.add.reduceat(rZ[st.act_start :], st.end_splits, axis=0)
        S1 = np.cumsum(B_end1[::-1], axis=0)[::-1]
        return S0, S1

    # Left-truncated counting-process risk-set sums with cancellation safeguard
    B_sub0 = np.zeros(K, dtype=np.float64)
    if st.start_order is not None and st.start_order.size > 0:
        B_sub0[st.start_u] = np.add.reduceat(r[st.start_order], st.start_splits)

    diff0 = B_end0 - B_sub0
    S0 = np.cumsum(diff0[::-1])[::-1]
    cum_add0 = np.cumsum(B_end0[::-1])[::-1]

    if need_s1:
        B_end1 = np.zeros((K, p), dtype=np.float64)
        B_end1[st.end_u] = np.add.reduceat(rZ[st.act_start :], st.end_splits, axis=0)
        B_sub1 = np.zeros((K, p), dtype=np.float64)
        if st.start_order is not None and st.start_order.size > 0:
            B_sub1[st.start_u] = np.add.reduceat(rZ[st.start_order], st.start_splits, axis=0)
        diff1 = B_end1 - B_sub1
        S1 = np.cumsum(diff1[::-1], axis=0)[::-1]
    else:
        S1 = None

    # Exact recalibration pass if reverse difference sweep loses precision
    if np.any(S0 < 1e-5 * cum_add0):
        cur0 = 0.0
        peak0 = 0.0
        cur1 = np.zeros(p, dtype=np.float64) if need_s1 else None
        for k in range(K - 1, -1, -1):
            cur0 += diff0[k]
            if need_s1:
                cur1 += diff1[k]
            if cur0 > peak0:
                peak0 = cur0
            if peak0 > 0.0 and cur0 < 1e-5 * peak0:
                active_k = (st.idx_start <= k) & (k < st.idx_end)
                cur0 = float(np.sum(r[active_k]))
                peak0 = cur0
                if need_s1:
                    cur1 = np.sum(rZ[active_k], axis=0)
            S0[k] = cur0
            if need_s1:
                S1[k] = cur1

    return S0, S1


def _eval_stratum(
    st: _StratumData,
    theta: np.ndarray,
    need_grad_hess: bool = True,
    is_zero_theta: bool = False,
) -> tuple[bool, float, np.ndarray | None, np.ndarray | None, _StratumEvalCache | None]:
    """Evaluate partial log-likelihood, gradient, negative Hessian, and cache."""
    K = st.n_unique_events

    if is_zero_theta:
        eta_shift = 0.0
        r = st.w
    else:
        eta = st.Z @ theta
        eta_min = float(np.min(eta))
        eta_max = float(np.max(eta))
        eta_shift = 0.5 * (eta_min + eta_max)
        if (eta_max - eta_shift) > 500.0 or (eta_min - eta_shift) < -500.0:
            return False, -np.inf, None, None, None
        r = st.w * np.exp(eta - eta_shift)

    if need_grad_hess:
        rZ = np.multiply(st.Z, r[:, None], out=st.work_buf)
    else:
        rZ = None

    S0, S1 = _compute_risk_sums(st, r, rZ)

    if not st.use_efron:
        if np.any(S0 <= 0.0):
            return False, -np.inf, None, None, None

        ll = float(
            np.dot(theta, st.sum_wZ_ev)
            - st.W_total * eta_shift
            - np.dot(st.W_t, np.log(S0))
        )
        if not np.isfinite(ll):
            return False, -np.inf, None, None, None
        if not need_grad_hess:
            return True, ll, None, None, None

        Xbar = S1 / S0[:, None]
        grad = st.sum_wZ_ev - (st.W_t @ Xbar)

        c_S = st.W_t / S0
        A_cum = np.empty(K + 1, dtype=np.float64)
        A_cum[0] = 0.0
        np.cumsum(c_S, out=A_cum[1:])

        A_eff = A_cum[st.idx_end]
        if st.idx_start is not None:
            A_eff -= A_cum[st.idx_start]

        # Reuse st.work_buf in-place for H1 = (Z * (r * A_eff)[:, None]).T @ Z
        rZ *= A_eff[:, None]
        H = rZ.T @ st.Z - (Xbar * st.W_t[:, None]).T @ Xbar

        cache = _StratumEvalCache(r=r, A_eff=A_eff, c_S=c_S, Xbar=Xbar)
        return True, ll, grad, H, cache

    # Efron path (with tied event times) — ZERO (M, p) arrays!
    # Exploit Xbar_ell(k) = alpha_ell * R1_bar(k) + (alpha_ell * (1 - f_ell)) * D1_bar(k)
    # where R1_bar = (S1 - D1)/S0, D1_bar = D1/S0, alpha_ell = S0(k) / S0_ell(k) >= 1.
    D0 = np.add.reduceat(r[st.ev_idx], st.ev_splits)
    S0_rep = S0[st.ev_time_idx]
    S0_ell = S0_rep - st.frac * D0[st.ev_time_idx]
    if np.any(S0_ell <= 0.0):
        return False, -np.inf, None, None, None

    ll = float(
        np.dot(theta, st.sum_wZ_ev)
        - st.W_total * eta_shift
        - np.dot(st.w_bar_rep, np.log(S0_ell))
    )
    if not np.isfinite(ll):
        return False, -np.inf, None, None, None
    if not need_grad_hess:
        return True, ll, None, None, None

    D1 = np.add.reduceat(rZ[st.ev_idx], st.ev_splits, axis=0)
    inv_S0 = 1.0 / S0
    R1_bar = (S1 - D1) * inv_S0[:, None]
    D1_bar = D1 * inv_S0[:, None]

    # Five 1D scalar reductions from M -> K (strictly positive, zero cancellation!)
    alpha = S0_rep / S0_ell
    w_a = st.w_bar_rep * alpha
    w_a2 = w_a * alpha

    q0 = np.add.reduceat(w_a, st.ev_splits)
    q1 = np.add.reduceat(w_a * st.one_minus_frac, st.ev_splits)
    q_diff = np.add.reduceat(w_a * st.frac, st.ev_splits)
    p0 = np.add.reduceat(w_a2, st.ev_splits)
    p1 = np.add.reduceat(w_a2 * st.one_minus_frac, st.ev_splits)
    p2 = np.add.reduceat(w_a2 * st.one_minus_frac_sq, st.ev_splits)

    grad = st.sum_wZ_ev - (q0 @ R1_bar + q1 @ D1_bar)

    c_S = q0 * inv_S0
    c_D = q_diff * inv_S0

    A_cum = np.empty(K + 1, dtype=np.float64)
    A_cum[0] = 0.0
    np.cumsum(c_S, out=A_cum[1:])

    A_eff = A_cum[st.idx_end]
    if st.idx_start is not None:
        A_eff -= A_cum[st.idx_start]
    A_eff[st.ev_idx] -= c_D[st.k_ev]

    # Reuse st.work_buf in-place for H1 = (Z * (r * A_eff)[:, None]).T @ Z
    rZ *= A_eff[:, None]
    H1 = rZ.T @ st.Z

    # H2 computed purely in (K, p) space (K << M for discrete ties!)
    M_RD = (R1_bar * p1[:, None]).T @ D1_bar
    H2 = (
        (R1_bar * p0[:, None]).T @ R1_bar
        + M_RD
        + M_RD.T
        + (D1_bar * p2[:, None]).T @ D1_bar
    )
    H = H1 - H2

    cache = _StratumEvalCache(
        r=r,
        A_eff=A_eff,
        S0=S0,
        R1_bar=R1_bar,
        D1_bar=D1_bar,
        q0=q0,
        q1=q1,
        p0=p0,
        p1=p1,
        p2=p2,
    )
    return True, ll, grad, H, cache


def _score_residuals_from_cache(
    st: _StratumData,
    cache: _StratumEvalCache,
) -> np.ndarray:
    """Compute exact per-subject score residuals U_i in O(N p) from final eval cache."""
    K = st.n_unique_events
    p = st.Z.shape[1]
    B_cum = np.zeros((K + 1, p), dtype=np.float64)

    # Reuse st.work_buf as the U output buffer (zero extra (N, p) mmap!)
    U = np.multiply(st.Z, cache.A_eff[:, None], out=st.work_buf)

    if not st.use_efron:
        b_full = cache.c_S[:, None] * cache.Xbar
        np.cumsum(b_full, axis=0, out=B_cum[1:])

        U -= B_cum[st.idx_end]
        if st.idx_start is not None:
            U += B_cum[st.idx_start]
        U *= (-cache.r)[:, None]
        U[st.ev_idx] += st.w[st.ev_idx, None] * (st.Z[st.ev_idx] - cache.Xbar[st.k_ev])
        return U

    inv_S0 = (1.0 / cache.S0)[:, None]
    b_full = (cache.p0[:, None] * cache.R1_bar + cache.p1[:, None] * cache.D1_bar) * inv_S0
    b_damped = (cache.p1[:, None] * cache.R1_bar + cache.p2[:, None] * cache.D1_bar) * inv_S0
    b_diff = b_full - b_damped
    Xbar_ev = (
        cache.q0[:, None] * cache.R1_bar + cache.q1[:, None] * cache.D1_bar
    ) / st.W_t[:, None]

    np.cumsum(b_full, axis=0, out=B_cum[1:])

    U -= B_cum[st.idx_end]
    if st.idx_start is not None:
        U += B_cum[st.idx_start]
    U[st.ev_idx] += b_diff[st.k_ev]
    U *= (-cache.r)[:, None]
    U[st.ev_idx] += st.w[st.ev_idx, None] * (st.Z[st.ev_idx] - Xbar_ev[st.k_ev])
    return U


def _eval_objective(
    strata_list: list[_StratumData],
    theta: np.ndarray,
    need_grad_hess: bool = True,
    is_zero_theta: bool = False,
) -> tuple[
    bool,
    float,
    np.ndarray | None,
    np.ndarray | None,
    list[_StratumEvalCache] | None,
]:
    """Sum partial log-likelihood, gradient, and negative Hessian across Cox strata."""
    p = theta.shape[0]
    ll_total = 0.0
    grad_total = np.zeros(p, dtype=np.float64) if need_grad_hess else None
    H_total = np.zeros((p, p), dtype=np.float64) if need_grad_hess else None
    caches: list[_StratumEvalCache] | None = [] if need_grad_hess else None

    for st in strata_list:
        ok, ll_s, g_s, H_s, cache_s = _eval_stratum(
            st, theta, need_grad_hess=need_grad_hess, is_zero_theta=is_zero_theta
        )
        if not ok:
            return False, -np.inf, None, None, None
        ll_total += ll_s
        if need_grad_hess:
            grad_total += g_s
            H_total += H_s
            caches.append(cache_s)

    if need_grad_hess:
        H_total = 0.5 * (H_total + H_total.T)

    return True, ll_total, grad_total, H_total, caches


def _solve_newton_step(
    H: np.ndarray,
    g: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Solve H @ delta = g with Cholesky fast path and ridge/eigenvector safeguard."""
    p = g.shape[0]
    try:
        c, lower = linalg.cho_factor(H, lower=True, check_finite=False)
        diag_c = np.diag(c)
        c_max = float(np.max(diag_c))
        c_min = float(np.min(diag_c))
        if c_max > 0.0 and c_min > 1e-7 * c_max:
            delta = linalg.cho_solve((c, lower), g, check_finite=False)
            if np.all(np.isfinite(delta)) and float(np.dot(g, delta)) > 0.0:
                return delta, False
    except linalg.LinAlgError:
        pass

    eigvals, eigvecs = linalg.eigh(H, check_finite=False)
    max_ev = float(np.max(eigvals))
    if max_ev <= 0.0:
        return np.zeros(p, dtype=np.float64), True

    floor = max(1e-10 * max_ev, 1e-12)
    inv_ev = np.divide(1.0, eigvals, out=np.zeros_like(eigvals), where=eigvals > floor)
    delta = eigvecs @ (inv_ev * (eigvecs.T @ g))
    if float(np.dot(g, delta)) <= 0.0:
        reg = max(1e-6 * max_ev, 1e-8)
        inv_ev_reg = 1.0 / (np.maximum(eigvals, 0.0) + reg)
        delta = eigvecs @ (inv_ev_reg * (eigvecs.T @ g))
    return delta, True


def _invert_information(
    H: np.ndarray,
    warnings_list: list[str],
) -> np.ndarray:
    """Invert symmetric observed Fisher information with condition check & pinv fallback."""
    H_sym = 0.5 * (H + H.T)
    eigvals, eigvecs = linalg.eigh(H_sym, check_finite=False)
    max_ev = float(np.max(eigvals))
    min_ev = float(np.min(eigvals))

    if max_ev <= 0.0:
        if "singular_hessian" not in warnings_list:
            warnings_list.append("singular_hessian")
        return np.full_like(H_sym, np.nan)

    thresh = 1e-12 * max_ev
    if min_ev <= thresh:
        if "singular_hessian" not in warnings_list:
            warnings_list.append("singular_hessian")
        inv_ev = np.divide(
            1.0, eigvals, out=np.zeros_like(eigvals), where=eigvals > thresh
        )
        inv_H = (eigvecs * inv_ev[None, :]) @ eigvecs.T
        return 0.5 * (inv_H + inv_H.T)

    cond = max_ev / min_ev
    if cond > 1e10 and "near_singular_hessian" not in warnings_list:
        warnings_list.append("near_singular_hessian")

    inv_H = (eigvecs * (1.0 / eigvals)[None, :]) @ eigvecs.T
    return 0.5 * (inv_H + inv_H.T)


def _compute_tsl_score_variance(
    U_valid: np.ndarray,
    valid_idx: np.ndarray,
    n_design: int,
    survey_strata: np.ndarray | None,
    survey_psu: np.ndarray | None,
    warnings_list: list[str],
) -> tuple[np.ndarray, int, int, int]:
    """Compute exact domain-preserving stratified PSU-clustered score variance V_score.

    Returns (V_score, df, n_strata_design, n_psu_design).
    """
    p = U_valid.shape[1]

    if survey_strata is None:
        h_codes = np.zeros(n_design, dtype=np.int64)
        n_strata_design = 1
    else:
        h_codes, n_strata_design = _fast_encode_1d(survey_strata)

    if survey_psu is None:
        psu_codes = np.arange(n_design, dtype=np.int64)
        n_psu_unique_raw = n_design
    else:
        psu_codes, n_psu_unique_raw = _fast_encode_1d(survey_psu)

    stride = max(n_psu_unique_raw, 1)
    pair_key = h_codes * stride + psu_codes
    max_key = n_strata_design * stride

    if max_key > 0 and max_key <= 131072:
        present = np.zeros(max_key, dtype=bool)
        present[pair_key] = True
        u_keys = np.flatnonzero(present)
        n_psu_design = int(u_keys.shape[0])
        lut = np.empty(max_key, dtype=np.int64)
        lut[u_keys] = np.arange(n_psu_design, dtype=np.int64)
        pair_valid = lut[pair_key[valid_idx]]
    else:
        u_keys, pair_id = np.unique(pair_key, return_inverse=True)
        n_psu_design = int(u_keys.shape[0])
        pair_valid = pair_id[valid_idx]

    pair_stratum = u_keys // stride

    # Transpose U_valid once to contiguous (p, n_valid) for cache-friendly bincount
    U_T = np.ascontiguousarray(U_valid.T)
    Z_psu = np.empty((n_psu_design, p), dtype=np.float64)
    for j in range(p):
        Z_psu[:, j] = np.bincount(pair_valid, weights=U_T[j], minlength=n_psu_design)

    n_h = np.bincount(pair_stratum, minlength=n_strata_design)
    if np.any(n_h < 2) and "lonely_psu_stratum" not in warnings_list:
        warnings_list.append("lonely_psu_stratum")

    Z_bar = np.empty((n_strata_design, p), dtype=np.float64)
    denom_h = np.maximum(n_h, 1).astype(np.float64)
    for j in range(p):
        Z_bar[:, j] = (
            np.bincount(pair_stratum, weights=Z_psu[:, j], minlength=n_strata_design) / denom_h
        )

    Z_centered = Z_psu - Z_bar[pair_stratum]
    scale_h = np.where(n_h >= 2, n_h / np.maximum(n_h - 1, 1), 0.0)
    w_psu = scale_h[pair_stratum]

    V_score = (Z_centered * w_psu[:, None]).T @ Z_centered
    V_score = 0.5 * (V_score + V_score.T)
    df = int(n_psu_design - n_strata_design)
    return V_score, df, n_strata_design, n_psu_design


def fit_cox_tsl(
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
    max_iter: int = 50,
    tol: float = 1e-10,
    return_score_residuals: bool = False,
) -> dict[str, Any]:
    """Fit weighted Cox PH model with exact complex-survey TSL PSU-clustered variance.

    Parameters
    ----------
    time : array-like of shape (N_design,)
        Event or censoring follow-up time (exit time if `entry` is provided).
    event : array-like of shape (N_design,)
        Binary event indicator (1 = event, 0 = censored).
    X : array-like of shape (N_design, p) or (N_design,)
        Design matrix of covariates.
    weights : array-like of shape (N_design,), optional
        Non-negative survey/sampling weights. Defaults to ones.
    survey_strata : array-like of shape (N_design,), optional
        Complex survey design strata (e.g., NHANES `SDMVSTRA`).
    survey_psu : array-like of shape (N_design,), optional
        Complex survey primary sampling units nested within strata (e.g., `SDMVPSU`).
    cox_strata : array-like of shape (N_design,), optional
        Cox baseline-hazard stratification variable.
    entry : array-like of shape (N_design,), optional
        Left-truncation entry time for `(entry, time]` risk sets (e.g., age-as-timescale).
    domain : array-like of shape (N_design,), optional
        Boolean subpopulation/domain indicator. Out-of-domain rows receive score
        residual 0 while preserving full-design survey strata and PSUs for TSL variance.
    ties : {"efron", "breslow"}, default="efron"
        Tie-handling method for partial likelihood, Hessian, and exact score residuals.
    max_iter : int, default=50
        Maximum Newton-Raphson iterations.
    tol : float, default=1e-10
        Convergence tolerance on standardized step size and normalized score.
    return_score_residuals : bool, default=False
        If True, include `(N_design, p)` matrix of exact per-subject score residuals
        under key `"score_residuals"`.

    Returns
    -------
    dict[str, Any]
        Model estimates, model-based / Lin-Wei / TSL covariances and SEs, Wald t and z
        p-values and 95% HR confidence intervals, design metadata, and diagnostics.
    """
    if ties not in ("efron", "breslow"):
        raise ValueError(f"ties must be 'efron' or 'breslow', got {ties!r}")

    time_arr = np.asarray(time, dtype=np.float64)
    if time_arr.ndim != 1:
        raise ValueError("time must be a 1D array")
    n_design = int(time_arr.shape[0])

    event_arr = np.asarray(event)
    if event_arr.ndim != 1 or event_arr.shape[0] != n_design:
        raise ValueError("event must be a 1D array with same length as time")

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if X_arr.ndim != 2 or X_arr.shape[0] != n_design:
        raise ValueError("X must be 2D with same number of rows as time")
    p = int(X_arr.shape[1])
    if p == 0:
        raise ValueError("X must have at least one covariate column")

    if weights is None:
        w_arr = np.ones(n_design, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape[0] != n_design:
            raise ValueError("weights must be a 1D array with same length as time")

    entry_arr: np.ndarray | None = None
    if entry is not None:
        entry_arr = np.asarray(entry, dtype=np.float64)
        if entry_arr.ndim != 1 or entry_arr.shape[0] != n_design:
            raise ValueError("entry must be a 1D array with same length as time")

    if domain is None:
        domain_mask = np.ones(n_design, dtype=bool)
    else:
        domain_mask = np.asarray(domain, dtype=bool)
        if domain_mask.ndim != 1 or domain_mask.shape[0] != n_design:
            raise ValueError("domain must be a 1D boolean array with same length as time")

    if survey_strata is not None:
        survey_strata_arr = np.asarray(survey_strata)
        if survey_strata_arr.ndim != 1 or survey_strata_arr.shape[0] != n_design:
            raise ValueError("survey_strata must have same length as time")
    else:
        survey_strata_arr = None

    if survey_psu is not None:
        survey_psu_arr = np.asarray(survey_psu)
        if survey_psu_arr.ndim != 1 or survey_psu_arr.shape[0] != n_design:
            raise ValueError("survey_psu must have same length as time")
    else:
        survey_psu_arr = None

    if cox_strata is not None:
        cox_strata_arr = np.asarray(cox_strata)
        if cox_strata_arr.ndim != 1 or cox_strata_arr.shape[0] != n_design:
            raise ValueError("cox_strata must have same length as time")
    else:
        cox_strata_arr = None

    warnings_list: list[str] = []

    w_pos = np.isfinite(w_arr) & (w_arr > 0.0)
    if np.any(domain_mask & np.isfinite(w_arr) & (w_arr < 0.0)):
        raise ValueError("weights must be non-negative")

    if entry_arr is not None:
        time_valid = np.isfinite(time_arr) & np.isfinite(entry_arr) & (time_arr > entry_arr)
    else:
        time_valid = np.isfinite(time_arr) & (time_arr >= 0.0)

    cand_mask = domain_mask & w_pos
    if np.any(cand_mask & ~time_valid):
        if entry_arr is not None:
            has_nan_t = np.any(cand_mask & (~np.isfinite(time_arr) | ~np.isfinite(entry_arr)))
        else:
            has_nan_t = np.any(cand_mask & ~np.isfinite(time_arr))
        if has_nan_t:
            raise ValueError("Non-finite values in time/entry for in-domain positive-weight rows")
        warnings_list.append("excluded_invalid_followup_rows")

    valid_mask = cand_mask & time_valid
    all_valid = bool(np.all(valid_mask))
    if all_valid:
        valid_idx = np.arange(n_design, dtype=np.intp)
        n_domain = n_design
        X_val = X_arr
        ev_val_raw = event_arr
        w_val_raw = w_arr
        time_val = time_arr
        entry_val = entry_arr
    else:
        valid_idx = np.flatnonzero(valid_mask)
        n_domain = int(valid_idx.shape[0])
        X_val = X_arr[valid_idx] if n_domain > 0 else np.empty((0, p), dtype=np.float64)
        ev_val_raw = event_arr[valid_idx] if n_domain > 0 else np.empty(0, dtype=bool)
        w_val_raw = w_arr[valid_idx] if n_domain > 0 else np.empty(0, dtype=np.float64)
        time_val = time_arr[valid_idx] if n_domain > 0 else np.empty(0, dtype=np.float64)
        entry_val = entry_arr[valid_idx] if (entry_arr is not None and n_domain > 0) else None

    if n_domain > 0:
        if not np.all(np.isfinite(X_val)):
            raise ValueError("Non-finite values in X for in-domain positive-weight rows")
        if ev_val_raw.dtype == bool:
            ev_val = ev_val_raw
        elif np.issubdtype(ev_val_raw.dtype, np.integer):
            if np.any((ev_val_raw != 0) & (ev_val_raw != 1)):
                raise ValueError("event must be binary (0/1 or bool) on valid in-domain rows")
            ev_val = ev_val_raw == 1
        else:
            ev_num = np.asarray(ev_val_raw, dtype=np.float64)
            if not np.all(np.isfinite(ev_num)) or not np.all((ev_num == 0.0) | (ev_num == 1.0)):
                raise ValueError("event must be binary (0/1 or bool) on valid in-domain rows")
            ev_val = ev_num == 1.0
        n_events = int(np.sum(ev_val))
    else:
        ev_val = np.empty(0, dtype=bool)
        n_events = 0

    if n_domain == 0 or n_events == 0:
        warnings_list.append("no_events")
        if survey_strata_arr is None and survey_psu_arr is None:
            n_strata_design = 0
            n_psu_design = 0
            df = int(n_domain - p)
        else:
            _, df, n_strata_design, n_psu_design = _compute_tsl_score_variance(
                np.zeros((0, p), dtype=np.float64),
                np.empty(0, dtype=np.intp),
                n_design,
                survey_strata_arr,
                survey_psu_arr,
                warnings_list,
            )
        nan_vec = np.full(p, np.nan, dtype=np.float64)
        nan_mat = np.full((p, p), np.nan, dtype=np.float64)
        res: dict[str, Any] = {
            "coef": np.zeros(p, dtype=np.float64),
            "hr": np.ones(p, dtype=np.float64),
            "se_model": nan_vec.copy(),
            "se_linwei": nan_vec.copy(),
            "se_tsl": nan_vec.copy(),
            "cov_model": nan_mat.copy(),
            "cov_linwei": nan_mat.copy(),
            "cov_tsl": nan_mat.copy(),
            "t_stat": nan_vec.copy(),
            "p_value_t": nan_vec.copy(),
            "p_value_z": nan_vec.copy(),
            "ci95_low_hr_t": nan_vec.copy(),
            "ci95_high_hr_t": nan_vec.copy(),
            "ci95_low_hr_z": nan_vec.copy(),
            "ci95_high_hr_z": nan_vec.copy(),
            "df": df,
            "n_design": n_design,
            "n_domain": n_domain,
            "n_events": n_events,
            "n_strata_design": n_strata_design,
            "n_psu_design": n_psu_design,
            "loglik": 0.0,
            "loglik_null": 0.0,
            "converged": False,
            "n_iter": 0,
            "max_grad": 0.0,
            "warnings": warnings_list,
            "ties": ties,
        }
        if return_score_residuals:
            res["score_residuals"] = np.zeros((n_design, p), dtype=np.float64)
        return res

    # Normalize weights internally so mean weight = 1.0 (exact scale restoration at end)
    w_sum_raw = float(np.sum(w_val_raw))
    w_scale = w_sum_raw / float(n_domain)
    w_val = w_val_raw / w_scale
    w_events_raw = float(np.sum(w_val_raw[ev_val]))

    # Standardize covariates using weighted mean & SD on valid domain rows
    w_norm_prob = w_val / float(n_domain)
    x_mean = w_norm_prob @ X_val
    Z_val = X_val - x_mean[None, :]
    x_var = np.einsum("i,ij,ij->j", w_norm_prob, Z_val, Z_val)
    x_sd = np.sqrt(np.maximum(x_var, 0.0))

    const_mask = x_sd <= 1e-12 * np.maximum(1.0, np.abs(x_mean))
    if np.any(const_mask):
        warnings_list.append("constant_covariate")
        x_sd = np.where(const_mask, 1.0, x_sd)

    Z_val /= x_sd[None, :]
    if np.any(const_mask):
        Z_val[:, const_mask] = 0.0

    # Partition valid rows by cox_strata
    strata_list: list[_StratumData] = []
    if cox_strata_arr is None:
        st = _build_stratum_data(
            valid_idx, time_val, ev_val, Z_val, w_val, entry_val, ties
        )
        if st is not None:
            strata_list.append(st)
    else:
        cs_val = cox_strata_arr if all_valid else cox_strata_arr[valid_idx]
        cs_codes, _ = _fast_encode_1d(cs_val)
        cs_order = np.argsort(cs_codes, kind="mergesort")
        cs_sorted = cs_codes[cs_order]
        _, cs_splits = _sorted_unique_splits(cs_sorted)
        cs_ends = np.append(cs_splits[1:], n_domain)
        for s_start, s_end in zip(cs_splits, cs_ends):
            idx_s = cs_order[s_start:s_end]
            st = _build_stratum_data(
                valid_idx[idx_s],
                time_val[idx_s],
                ev_val[idx_s],
                Z_val[idx_s],
                w_val[idx_s],
                entry_val[idx_s] if entry_val is not None else None,
                ties,
            )
            if st is not None:
                strata_list.append(st)

    # Newton-Raphson with backtracking line search
    theta = np.zeros(p, dtype=np.float64)
    ok, ll_cur, g_cur, H_cur, caches_cur = _eval_objective(
        strata_list, theta, need_grad_hess=True, is_zero_theta=True
    )
    if not ok:
        raise RuntimeError("Failed to evaluate partial likelihood at beta = 0")
    ll_null_norm = ll_cur

    w_events_norm = sum(st.W_total for st in strata_list)
    grad_scale = max(1.0, w_events_norm)

    converged = False
    n_iter = 0
    used_fallback_ever = False

    if float(np.max(np.abs(g_cur))) <= tol * 0.01:
        converged = True

    while not converged and n_iter < max_iter:
        n_iter += 1
        delta, used_fb = _solve_newton_step(H_cur, g_cur)
        if used_fb:
            used_fallback_ever = True

        max_delta = float(np.max(np.abs(delta)))
        if max_delta == 0.0:
            converged = float(np.max(np.abs(g_cur))) <= tol * grad_scale
            break

        if max_delta > 5.0:
            delta = delta * (5.0 / max_delta)

        alpha = 1.0
        theta_try = theta + delta
        ok_try, ll_try, g_try, H_try, caches_try = _eval_objective(
            strata_list, theta_try, need_grad_hess=True
        )
        ll_tol = 1e-13 * (1.0 + abs(ll_cur))

        if ok_try and (ll_try >= ll_cur - ll_tol):
            step_norm = float(np.max(np.abs(delta)))
            ll_diff = abs(ll_try - ll_cur)
            theta = theta_try
            ll_cur, g_cur, H_cur, caches_cur = ll_try, g_try, H_try, caches_try
        else:
            found = False
            for _ in range(30):
                alpha *= 0.5
                theta_try = theta + alpha * delta
                ok_bt, ll_bt, _, _, _ = _eval_objective(
                    strata_list, theta_try, need_grad_hess=False
                )
                if ok_bt and (ll_bt >= ll_cur - ll_tol):
                    found = True
                    break
            if not found:
                warnings_list.append("line_search_failed")
                break

            ok_acc, ll_acc, g_acc, H_acc, caches_acc = _eval_objective(
                strata_list, theta_try, need_grad_hess=True
            )
            if not ok_acc:
                warnings_list.append("line_search_failed")
                break
            step_norm = float(np.max(np.abs(alpha * delta)))
            ll_diff = abs(ll_acc - ll_cur)
            theta = theta_try
            ll_cur, g_cur, H_cur, caches_cur = ll_acc, g_acc, H_acc, caches_acc

        g_max_norm = float(np.max(np.abs(g_cur)))
        rel_ll = ll_diff / (1.0 + abs(ll_cur))

        if (step_norm < tol and g_max_norm < tol * grad_scale) or (
            g_max_norm < tol * 0.01 and step_norm < 1e-8
        ):
            converged = True
            break

        if float(np.max(np.abs(theta))) > 25.0 and rel_ll < 1e-12:
            break

    if float(np.max(np.abs(theta))) > 15.0:
        warnings_list.append("possible_separation_or_monotone_likelihood")
    if not converged:
        warnings_list.append("did_not_converge")
    if used_fallback_ever and "newton_ridge_fallback" not in warnings_list:
        warnings_list.append("newton_ridge_fallback")

    # Compute exact per-subject score residuals directly from final-iteration cache
    if len(strata_list) == 1:
        st0 = strata_list[0]
        U_std_for_var = _score_residuals_from_cache(st0, caches_cur[0])
        valid_idx_for_var = st0.orig_idx
    else:
        U_std_valid = np.zeros((n_domain, p), dtype=np.float64)
        pos_map = np.empty(n_design, dtype=np.intp)
        pos_map[valid_idx] = np.arange(n_domain, dtype=np.intp)
        for st, cache_s in zip(strata_list, caches_cur):
            U_std_valid[pos_map[st.orig_idx]] = _score_residuals_from_cache(st, cache_s)
        U_std_for_var = U_std_valid
        valid_idx_for_var = valid_idx

    # Invert observed Fisher information in well-conditioned standardized space
    I_std_inv = _invert_information(H_cur, warnings_list)

    # Unclustered robust Lin-Wei sandwich covariance (in standardized space)
    V_linwei_std = U_std_for_var.T @ U_std_for_var
    V_linwei_std = 0.5 * (V_linwei_std + V_linwei_std.T)
    cov_linwei_std = I_std_inv @ V_linwei_std @ I_std_inv
    cov_linwei_std = 0.5 * (cov_linwei_std + cov_linwei_std.T)

    # Complex-survey TSL PSU-clustered sandwich covariance (in standardized space)
    if survey_strata_arr is None and survey_psu_arr is None:
        cov_tsl_std = cov_linwei_std.copy()
        df = int(n_domain - p)
        n_strata_design = 0
        n_psu_design = 0
    else:
        V_tsl_std, df, n_strata_design, n_psu_design = _compute_tsl_score_variance(
            U_std_for_var,
            valid_idx_for_var,
            n_design,
            survey_strata_arr,
            survey_psu_arr,
            warnings_list,
        )
        cov_tsl_std = I_std_inv @ V_tsl_std @ I_std_inv
        cov_tsl_std = 0.5 * (cov_tsl_std + cov_tsl_std.T)

    # Transform back from standardized coordinates and normalized weights to raw scale
    inv_sd = 1.0 / x_sd
    inv_sd_outer = np.outer(inv_sd, inv_sd)

    coef = theta * inv_sd
    cov_model = (I_std_inv * inv_sd_outer) / w_scale
    cov_model = 0.5 * (cov_model + cov_model.T)
    cov_linwei = cov_linwei_std * inv_sd_outer
    cov_linwei = 0.5 * (cov_linwei + cov_linwei.T)
    cov_tsl = cov_tsl_std * inv_sd_outer
    cov_tsl = 0.5 * (cov_tsl + cov_tsl.T)

    se_model = np.sqrt(np.maximum(np.diag(cov_model), 0.0))
    se_linwei = np.sqrt(np.maximum(np.diag(cov_linwei), 0.0))
    se_tsl = np.sqrt(np.maximum(np.diag(cov_tsl), 0.0))

    # Restore exact raw-weight log-likelihoods
    ll_shift_w = w_events_raw * float(np.log(w_scale)) if w_scale != 1.0 else 0.0
    loglik = w_scale * ll_cur - ll_shift_w
    loglik_null = w_scale * ll_null_norm - ll_shift_w

    g_raw = (g_cur * x_sd) * w_scale
    max_grad = float(np.max(np.abs(g_raw)))

    # Inference (Wald t with design df and asymptotic Wald z)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        hr = np.exp(coef)
        t_stat = np.where(se_tsl > 0.0, coef / se_tsl, np.nan)
        abs_t = np.abs(t_stat)

        p_value_z = np.where(
            np.isfinite(abs_t), special.erfc(abs_t / np.sqrt(2.0)), np.nan
        )

        if df > 0:
            t_crit = float(special.stdtrit(df, 0.975))
            p_value_t = np.where(
                np.isfinite(abs_t),
                special.betainc(0.5 * df, 0.5, df / (df + abs_t * abs_t)),
                np.nan,
            )
            ci95_low_hr_t = np.exp(coef - t_crit * se_tsl)
            ci95_high_hr_t = np.exp(coef + t_crit * se_tsl)
        else:
            p_value_t = np.full(p, np.nan, dtype=np.float64)
            ci95_low_hr_t = np.full(p, np.nan, dtype=np.float64)
            ci95_high_hr_t = np.full(p, np.nan, dtype=np.float64)

        ci95_low_hr_z = np.exp(coef - _Z_CRIT_95 * se_tsl)
        ci95_high_hr_z = np.exp(coef + _Z_CRIT_95 * se_tsl)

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
        "n_design": n_design,
        "n_domain": n_domain,
        "n_events": n_events,
        "n_strata_design": n_strata_design,
        "n_psu_design": n_psu_design,
        "loglik": float(loglik),
        "loglik_null": float(loglik_null),
        "converged": converged,
        "n_iter": n_iter,
        "max_grad": max_grad,
        "warnings": warnings_list,
        "ties": ties,
    }

    if return_score_residuals:
        score_res_full = np.zeros((n_design, p), dtype=np.float64)
        score_res_full[valid_idx_for_var] = (U_std_for_var * x_sd[None, :]) * w_scale
        result["score_residuals"] = score_res_full

    return result
