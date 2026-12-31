"""Independent Auditor B complex-survey Cox proportional hazards reference package."""

from .ref_cox_reference import (
    compute_binder_tsl_variance,
    compute_weighted_cox_terms,
    compute_weighted_score_residuals,
    finite_difference_hessian,
    fit_cox_reference,
    fit_cox_statsmodels_freq_expanded,
    fit_cox_statsmodels_unweighted,
)

__all__ = [
    "compute_binder_tsl_variance",
    "compute_weighted_cox_terms",
    "compute_weighted_score_residuals",
    "finite_difference_hessian",
    "fit_cox_reference",
    "fit_cox_statsmodels_freq_expanded",
    "fit_cox_statsmodels_unweighted",
]
