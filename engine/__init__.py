"""Production statistical engine for NHANES mortality multiverse analysis."""

from .cox_tsl import fit_cox_tsl

__all__ = ["fit_cox_tsl"]
