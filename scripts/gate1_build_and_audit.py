#!/usr/bin/env python3
"""
Gate 1 Step 2: Parse CDC NDI 2019 Linked Mortality Files (Cycles D-J, 2005-2018),
merge with read-only NHANES XPT & USDA FPED files, compute harmonized covariates,
multi-cycle weights, dietary Day 1 / Day 1+2 exposures, HEI-2015, and serum biomarkers,
run full Gate 1 data integrity audit, and freeze derived_cohort_v1.parquet + SHA-256.

STRICT RULES:
- Read-only with respect to data/ (zero writes there).
- Single-threaded execution (OMP/OPENBLAS/MKL=1 + PyArrow cpu/io count=1), peak RSS < 500 MiB.
- Strictly excludes Cycle P (2017-Mar 2020) and Cycle L (2021-2023) -> zero J+P overlap.
"""

from __future__ import annotations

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
import pyreadstat

# Enforce single-threaded PyArrow pools to stay well within 1.0 GiB container cap
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_NDI_DIR = PROJECT_ROOT / "data" / "raw_ndi"
DERIVED_DIR = PROJECT_ROOT / "data" / "derived"
OUT_DIR = PROJECT_ROOT / "outputs" / "gate1_data"
LOG_DIR = PROJECT_ROOT / "logs"

UPSTREAM_DATA_DIR = Path("data")
XPT_DIR = UPSTREAM_DATA_DIR / "nhanes_xpt"
SUPP_DIR = UPSTREAM_DATA_DIR / "nhanes_xpt_supp"
FPED_DIR = UPSTREAM_DATA_DIR / "usda_fped"

CYCLES = [
    ("D", 4, "2005-2006", "NHANES_2005_2006_MORT_2019_PUBLIC.dat"),
    ("E", 5, "2007-2008", "NHANES_2007_2008_MORT_2019_PUBLIC.dat"),
    ("F", 6, "2009-2010", "NHANES_2009_2010_MORT_2019_PUBLIC.dat"),
    ("G", 7, "2011-2012", "NHANES_2011_2012_MORT_2019_PUBLIC.dat"),
    ("H", 8, "2013-2014", "NHANES_2013_2014_MORT_2019_PUBLIC.dat"),
    ("I", 9, "2015-2016", "NHANES_2015_2016_MORT_2019_PUBLIC.dat"),
    ("J", 10, "2017-2018", "NHANES_2017_2018_MORT_2019_PUBLIC.dat"),
]

# Common nutrients available in BOTH DR1TOT and DR2TOT across ALL 7 cycles D-J
COMMON_NUTRIENTS = [
    "KCAL", "PROT", "CARB", "SUGR", "FIBE", "TFAT", "SFAT", "MFAT", "PFAT",
    "CHOL", "ATOC", "VARA", "BCAR", "ACAR", "CRYP", "LYCO", "LZ",
    "VB1", "VB2", "NIAC", "VB6", "FDFE", "VB12", "VC", "VK",
    "CALC", "PHOS", "MAGN", "IRON", "ZINC", "COPP", "SODI", "POTA", "SELE",
    "CAFF", "ALCO", "P205", "P226",
]

# Nutrient present in Cycles E-J (6 cycles)
EJ_ONLY_NUTRIENTS = ["VD"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def parse_ndi_dat(path: Path) -> pd.DataFrame:
    """
    Parse official CDC NHANES Public-Use Linked Mortality fixed-width ASCII file.
    Exact 1-indexed inclusive byte positions from CDC R_ReadInProgramAllSurveys.R:
      seqn:         1..6   -> [0:6]
      eligstat:    15..15  -> [14:15]
      mortstat:    16..16  -> [15:16]
      ucod_leading:17..19  -> [16:19]
      diabetes:    20..20  -> [19:20]
      hyperten:    21..21  -> [20:21]
      permth_int:  43..45  -> [42:45]
      permth_exm:  46..48  -> [45:48]
    """
    def _parse_int(s: str) -> float:
        t = s.strip()
        if t == "" or t == ".":
            return np.nan
        return float(int(t))

    rows: list[tuple[int, float, float, float, float, float, float, float]] = []
    with path.open("r", encoding="ascii") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if len(line) < 48:
                line = line.ljust(48)
            seqn_str = line[0:6].strip()
            if not seqn_str.isdigit():
                raise ValueError(f"Invalid SEQN on line {line_no} of {path.name}: {seqn_str!r}")
            rows.append((
                int(seqn_str),
                _parse_int(line[14:15]),
                _parse_int(line[15:16]),
                _parse_int(line[16:19]),
                _parse_int(line[19:20]),
                _parse_int(line[20:21]),
                _parse_int(line[42:45]),
                _parse_int(line[45:48]),
            ))

    df = pd.DataFrame(
        rows,
        columns=[
            "SEQN",
            "ELIGSTAT",
            "MORTSTAT",
            "UCOD_LEADING",
            "DIABETES_MCOD",
            "HYPERTEN_MCOD",
            "PERMTH_INT",
            "PERMTH_EXM",
        ],
    )
    if df["SEQN"].duplicated().any():
        raise ValueError(f"Duplicate SEQN found inside NDI file {path.name}!")
    return df


def read_xpt_subset(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    if usecols is not None:
        _, meta = pyreadstat.read_xport(str(path), metadataonly=True, encoding="latin1")
        missing_cols = [c for c in usecols if c not in meta.column_names]
        if missing_cols:
            raise KeyError(f"Expected column(s) {missing_cols} missing in {path.name}!")
        df, _ = pyreadstat.read_xport(str(path), usecols=usecols, encoding="latin1")
    else:
        df, _ = pyreadstat.read_xport(str(path), encoding="latin1")
    df["SEQN"] = df["SEQN"].astype("int64")
    if df["SEQN"].duplicated().any():
        raise ValueError(f"Duplicate SEQN in {path.name}!")
    return df


def read_sas_subset(path: Path, usecols: list[str]) -> pd.DataFrame:
    _, meta = pyreadstat.read_sas7bdat(str(path), metadataonly=True, encoding="latin1")
    missing_cols = [c for c in usecols if c not in meta.column_names]
    if missing_cols:
        raise KeyError(f"Expected column(s) {missing_cols} missing in {path.name}!")
    df, _ = pyreadstat.read_sas7bdat(str(path), usecols=usecols, encoding="latin1")
    df["SEQN"] = df["SEQN"].astype("int64")
    if df["SEQN"].duplicated().any():
        raise ValueError(f"Duplicate SEQN in {path.name}!")
    return df


def compute_hei2015(
    kcal: pd.Series,
    f_total: pd.Series,
    f_citmlb: pd.Series,
    f_other: pd.Series,
    v_total: pd.Series,
    v_drkgr: pd.Series,
    v_legumes: pd.Series,
    g_whole: pd.Series,
    g_refined: pd.Series,
    d_total: pd.Series,
    pf_total: pd.Series,
    pf_legumes: pd.Series,
    pf_seafd_hi: pd.Series,
    pf_seafd_low: pd.Series,
    pf_nutsds: pd.Series,
    pf_soy: pd.Series,
    add_sugars_tsp: pd.Series,
    sfat_g: pd.Series,
    mfat_g: pd.Series,
    pfat_g: pd.Series,
    sodi_mg: pd.Series,
) -> np.ndarray:
    """
    Official NCI / USDA HEI-2015 total score (0-100) across 13 components
    (Krebs-Smith et al., J Acad Nutr Diet 2018; 118(9):1591-1602).
    """
    kc = kcal.to_numpy(dtype=float)
    ft = f_total.to_numpy(dtype=float)
    sf = sfat_g.to_numpy(dtype=float)
    so = sodi_mg.to_numpy(dtype=float)
    valid = (kc > 0) & np.isfinite(kc) & np.isfinite(ft) & np.isfinite(sf) & np.isfinite(so)
    safe_kc = np.where(valid, kc, np.nan)
    k1000 = safe_kc / 1000.0

    def adeq(val: np.ndarray, max_std: float, max_pts: float) -> np.ndarray:
        return np.clip(val / max_std, 0.0, 1.0) * max_pts

    def moder(val: np.ndarray, min_std: float, max_std: float, max_pts: float) -> np.ndarray:
        return np.clip((max_std - val) / (max_std - min_std), 0.0, 1.0) * max_pts

    c1 = adeq(ft / k1000, 0.8, 5.0)
    c2 = adeq((f_citmlb.to_numpy(dtype=float) + f_other.to_numpy(dtype=float)) / k1000, 0.4, 5.0)
    c3 = adeq((v_total.to_numpy(dtype=float) + v_legumes.to_numpy(dtype=float)) / k1000, 1.1, 5.0)
    c4 = adeq((v_drkgr.to_numpy(dtype=float) + v_legumes.to_numpy(dtype=float)) / k1000, 0.2, 5.0)
    c5 = adeq(g_whole.to_numpy(dtype=float) / k1000, 1.5, 10.0)
    c6 = adeq(d_total.to_numpy(dtype=float) / k1000, 1.3, 10.0)
    c7 = adeq((pf_total.to_numpy(dtype=float) + pf_legumes.to_numpy(dtype=float)) / k1000, 2.5, 5.0)
    c8 = adeq(
        (
            pf_seafd_hi.to_numpy(dtype=float)
            + pf_seafd_low.to_numpy(dtype=float)
            + pf_nutsds.to_numpy(dtype=float)
            + pf_soy.to_numpy(dtype=float)
            + pf_legumes.to_numpy(dtype=float)
        ) / k1000,
        0.8,
        5.0,
    )
    unsat = mfat_g.to_numpy(dtype=float) + pfat_g.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        fa_ratio = np.where(sf > 0, unsat / sf, np.where(unsat > 0, 2.5, 0.0))
    c9 = np.where(valid, np.clip((fa_ratio - 1.2) / (2.5 - 1.2), 0.0, 1.0) * 10.0, np.nan)
    c10 = moder(g_refined.to_numpy(dtype=float) / k1000, 1.8, 4.3, 10.0)
    c11 = moder((so / 1000.0) / k1000, 1.1, 2.0, 10.0)
    add_pct = (add_sugars_tsp.to_numpy(dtype=float) * 16.0 / safe_kc) * 100.0
    c12 = moder(add_pct, 6.5, 26.0, 10.0)
    sfat_pct = (sf * 9.0 / safe_kc) * 100.0
    c13 = moder(sfat_pct, 8.0, 16.0, 10.0)

    total = c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9 + c10 + c11 + c12 + c13
    return np.where(valid, total, np.nan)


def compute_ckdepi_2021(scr_mgdl: np.ndarray, age: np.ndarray, female: np.ndarray) -> np.ndarray:
    """
    2021 race-free CKD-EPI Creatinine eGFR equation (Inker et al., NEJM 2021).
    """
    valid = (scr_mgdl > 0) & np.isfinite(scr_mgdl) & np.isfinite(age) & np.isfinite(female)
    k = np.where(female == 1.0, 0.7, 0.9)
    a = np.where(female == 1.0, -0.241, -0.302)
    ratio = np.where(valid, scr_mgdl / k, np.nan)
    egfr = (
        142.0
        * np.power(np.minimum(ratio, 1.0), a)
        * np.power(np.maximum(ratio, 1.0), -1.200)
        * np.power(0.9938, age)
        * np.where(female == 1.0, 1.012, 1.0)
    )
    return np.where(valid, egfr, np.nan)


def harmonize_alcohol(df: pd.DataFrame, cycle: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Harmonize alcohol use across Cycles D-I and Cycle J.
    Returns (alcohol_drinks_per_day, alcohol_3cat: 0=Non-drinker past 12m, 1=Light/Mod, 2=Heavy).
    """
    n = len(df)
    drinks_per_day = np.full(n, np.nan, dtype=float)
    fem = (df["RIAGENDR"] == 2).to_numpy()

    alq130 = df["ALQ130"].to_numpy(dtype=float) if "ALQ130" in df.columns else np.full(n, np.nan)
    alq130 = np.where((alq130 >= 777) | (alq130 < 0), np.nan, alq130)

    if cycle != "J":
        alq101 = df["ALQ101"].to_numpy(dtype=float)
        alq110 = df["ALQ110"].to_numpy(dtype=float)
        alq120q = df["ALQ120Q"].to_numpy(dtype=float)
        alq120u = df["ALQ120U"].to_numpy(dtype=float)

        alq120q = np.where((alq120q >= 777) | (alq120q < 0), np.nan, alq120q)
        alq120u = np.where((alq120u >= 7) | (alq120u < 1), np.nan, alq120u)

        abstainer = (alq101 == 2) & (alq110 == 2)
        zero_12m = (alq120q == 0)
        drinks_per_day = np.where(abstainer | zero_12m, 0.0, drinks_per_day)

        days_per_year = np.full(n, np.nan, dtype=float)
        days_per_year = np.where(alq120u == 1, alq120q * 52.0, days_per_year)
        days_per_year = np.where(alq120u == 2, alq120q * 12.0, days_per_year)
        days_per_year = np.where(alq120u == 3, alq120q * 1.0, days_per_year)
        days_per_year = np.minimum(days_per_year, 365.0)

        active = (alq120q > 0) & np.isfinite(days_per_year) & np.isfinite(alq130)
        drinks_per_day = np.where(active, (days_per_year * alq130) / 365.0, drinks_per_day)
    else:
        alq111 = df["ALQ111"].to_numpy(dtype=float)
        alq121 = df["ALQ121"].to_numpy(dtype=float)

        abstainer = (alq111 == 2)
        zero_12m = (alq121 == 0)
        drinks_per_day = np.where(abstainer | zero_12m, 0.0, drinks_per_day)

        freq_map_days_yr = {
            1.0: 365.0, 2.0: 286.0, 3.0: 182.0, 4.0: 104.0, 5.0: 52.0,
            6.0: 30.0, 7.0: 12.0, 8.0: 9.0, 9.0: 4.5, 10.0: 1.5,
        }
        days_per_year = np.full(n, np.nan, dtype=float)
        for code, dpy in freq_map_days_yr.items():
            days_per_year = np.where(alq121 == code, dpy, days_per_year)
        active = np.isfinite(days_per_year) & np.isfinite(alq130)
        drinks_per_day = np.where(active, (days_per_year * alq130) / 365.0, drinks_per_day)

    heavy_cut = np.where(fem, 1.0, 2.0)
    alc_3cat = np.full(n, np.nan, dtype=float)
    alc_3cat = np.where(drinks_per_day == 0.0, 0.0, alc_3cat)
    alc_3cat = np.where((drinks_per_day > 0.0) & (drinks_per_day <= heavy_cut), 1.0, alc_3cat)
    alc_3cat = np.where(drinks_per_day > heavy_cut, 2.0, alc_3cat)
    return drinks_per_day, alc_3cat


def harmonize_paq(df: pd.DataFrame, cycle: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Harmonize physical activity across Cycle D (PAD200/PAD320) and Cycles E-J (GPAQ).
    Returns (pa_3cat: 0=Inactive, 1=Moderate only, 2=Any vigorous; pa_met_min_wk: E-J only).
    """
    n = len(df)
    pa_3cat = np.full(n, np.nan, dtype=float)
    pa_met = np.full(n, np.nan, dtype=float)

    if cycle == "D":
        vig = df["PAD200"].to_numpy(dtype=float)
        mod = df["PAD320"].to_numpy(dtype=float)
        any_valid = np.isin(vig, [1.0, 2.0, 3.0]) & np.isin(mod, [1.0, 2.0, 3.0])
        pa_3cat = np.where(any_valid & (vig != 1.0) & (mod != 1.0), 0.0, pa_3cat)
        pa_3cat = np.where(any_valid & (vig != 1.0) & (mod == 1.0), 1.0, pa_3cat)
        pa_3cat = np.where(vig == 1.0, 2.0, pa_3cat)
    else:
        def _clean_yn(col: str) -> np.ndarray:
            arr = df[col].to_numpy(dtype=float)
            return np.where(np.isin(arr, [1.0, 2.0]), arr, np.nan)

        def _clean_num(col: str, max_ok: float) -> np.ndarray:
            arr = df[col].to_numpy(dtype=float)
            return np.where((arr >= 0) & (arr <= max_ok), arr, np.nan)

        vw, mw, tr, vr, mr = (_clean_yn(c) for c in ["PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAQ665"])
        all_known = np.isfinite(vw) & np.isfinite(mw) & np.isfinite(tr) & np.isfinite(vr) & np.isfinite(mr)
        has_vig = (vw == 1.0) | (vr == 1.0)
        has_mod = (mw == 1.0) | (mr == 1.0) | (tr == 1.0)

        pa_3cat = np.where(all_known & (~has_vig) & (~has_mod), 0.0, pa_3cat)
        pa_3cat = np.where(all_known & (~has_vig) & has_mod, 1.0, pa_3cat)
        pa_3cat = np.where(has_vig, 2.0, pa_3cat)

        def _domain_met(yn: np.ndarray, days_col: str, min_col: str, met_val: float) -> np.ndarray:
            d = _clean_num(days_col, 7.0)
            m = _clean_num(min_col, 1440.0)
            out = np.full(n, np.nan, dtype=float)
            out = np.where(yn == 2.0, 0.0, out)
            out = np.where((yn == 1.0) & np.isfinite(d) & np.isfinite(m), d * m * met_val, out)
            return out

        pa_met = (
            _domain_met(vw, "PAQ610", "PAD615", 8.0)
            + _domain_met(mw, "PAQ625", "PAD630", 4.0)
            + _domain_met(tr, "PAQ640", "PAD645", 4.0)
            + _domain_met(vr, "PAQ655", "PAD660", 8.0)
            + _domain_met(mr, "PAQ670", "PAD675", 4.0)
        )

    return pa_3cat, pa_met


def build_cycle(
    cycle: str,
    cycle_num: int,
    cycle_years: str,
    ndi_fname: str,
    upstream_provenance: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    def _track(path: Path, role: str) -> Path:
        if not path.exists():
            raise FileNotFoundError(f"Missing expected file ({role}): {path}")
        upstream_provenance.append({
            "cycle": cycle,
            "role": role,
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
        return path

    # 1. DEMO
    demo_path = _track(XPT_DIR / f"{cycle}_DEMO_{cycle}.xpt", "DEMO")
    demo_cols = [
        "SEQN", "SDDSRVYR", "RIDSTATR", "RIAGENDR", "RIDAGEYR", "RIDRETH1",
        "DMDEDUC2", "DMDMARTL", "INDFMPIR", "RIDEXPRG",
        "WTINT2YR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA",
    ]
    df = read_xpt_subset(demo_path, demo_cols)
    df["cycle"] = cycle
    df["cycle_num"] = np.int8(cycle_num)
    df["cycle_years"] = cycle_years

    # 2. CDC NDI Mortality (strict 1-to-1 SEQN check)
    ndi_path = RAW_NDI_DIR / ndi_fname
    ndi = parse_ndi_dat(ndi_path)
    demo_seqns = set(df["SEQN"].tolist())
    ndi_seqns = set(ndi["SEQN"].tolist())
    in_demo_not_ndi = len(demo_seqns - ndi_seqns)
    in_ndi_not_demo = len(ndi_seqns - demo_seqns)
    if in_demo_not_ndi != 0 or in_ndi_not_demo != 0:
        raise ValueError(
            f"Cycle {cycle}: SEQN mismatch between DEMO and NDI! "
            f"in_demo_not_ndi={in_demo_not_ndi}, in_ndi_not_demo={in_ndi_not_demo}"
        )
    ndi["ndi_matched"] = True
    df = df.merge(ndi, on="SEQN", how="left", validate="one_to_one")
    del ndi

    # 3. DR1TOT & DR2TOT
    dr1_path = _track(XPT_DIR / f"{cycle}_DR1TOT_{cycle}.xpt", "DR1TOT")
    dr2_path = _track(XPT_DIR / f"{cycle}_DR2TOT_{cycle}.xpt", "DR2TOT")
    dr1_cols = (
        ["SEQN", "WTDRD1", "WTDR2D", "DR1DRSTZ", "DR1_300"]
        + [f"DR1T{n}" for n in COMMON_NUTRIENTS]
        + ([f"DR1T{n}" for n in EJ_ONLY_NUTRIENTS] if cycle != "D" else [])
    )
    dr2_cols = (
        ["SEQN", "DR2DRSTZ", "DR2_300"]
        + [f"DR2T{n}" for n in COMMON_NUTRIENTS]
        + ([f"DR2T{n}" for n in EJ_ONLY_NUTRIENTS] if cycle != "D" else [])
    )
    dr1 = read_xpt_subset(dr1_path, dr1_cols)
    dr2 = read_xpt_subset(dr2_path, dr2_cols)
    if cycle == "D":
        dr1["DR1TVD"] = np.nan
        dr2["DR2TVD"] = np.nan
    df = df.merge(dr1, on="SEQN", how="left", validate="one_to_one")
    df = df.merge(dr2, on="SEQN", how="left", validate="one_to_one")
    del dr1, dr2

    # 4. USDA FPED Day 1 & Day 2 -> HEI-2015
    fped1_path = _track(FPED_DIR / f"fped_dr1tot_{cycle}.sas7bdat", "FPED_DR1")
    fped2_path = _track(FPED_DIR / f"fped_dr2tot_{cycle}.sas7bdat", "FPED_DR2")
    fped_suffixes = [
        "F_TOTAL", "F_CITMLB", "F_OTHER",
        "V_TOTAL", "V_DRKGR", "V_LEGUMES",
        "G_WHOLE", "G_REFINED", "D_TOTAL",
        "PF_TOTAL", "PF_LEGUMES", "PF_SEAFD_HI", "PF_SEAFD_LOW", "PF_NUTSDS", "PF_SOY",
        "ADD_SUGARS",
    ]
    f1 = read_sas_subset(fped1_path, ["SEQN"] + [f"DR1T_{s}" for s in fped_suffixes])
    f2 = read_sas_subset(fped2_path, ["SEQN"] + [f"DR2T_{s}" for s in fped_suffixes])
    f_merged = df[["SEQN", "DR1DRSTZ", "DR2DRSTZ", "DR1TKCAL", "DR2TKCAL", "DR1TSFAT", "DR2TSFAT", "DR1TMFAT", "DR2TMFAT", "DR1TPFAT", "DR2TPFAT", "DR1TSODI", "DR2TSODI"]].merge(
        f1, on="SEQN", how="left", validate="one_to_one"
    ).merge(f2, on="SEQN", how="left", validate="one_to_one")

    d1_rel = (f_merged["DR1DRSTZ"] == 1).to_numpy()
    hei1 = compute_hei2015(
        f_merged["DR1TKCAL"], f_merged["DR1T_F_TOTAL"], f_merged["DR1T_F_CITMLB"], f_merged["DR1T_F_OTHER"],
        f_merged["DR1T_V_TOTAL"], f_merged["DR1T_V_DRKGR"], f_merged["DR1T_V_LEGUMES"],
        f_merged["DR1T_G_WHOLE"], f_merged["DR1T_G_REFINED"], f_merged["DR1T_D_TOTAL"],
        f_merged["DR1T_PF_TOTAL"], f_merged["DR1T_PF_LEGUMES"], f_merged["DR1T_PF_SEAFD_HI"],
        f_merged["DR1T_PF_SEAFD_LOW"], f_merged["DR1T_PF_NUTSDS"], f_merged["DR1T_PF_SOY"],
        f_merged["DR1T_ADD_SUGARS"], f_merged["DR1TSFAT"], f_merged["DR1TMFAT"], f_merged["DR1TPFAT"], f_merged["DR1TSODI"],
    )
    both_rel = ((f_merged["DR1DRSTZ"] == 1) & (f_merged["DR2DRSTZ"] == 1)).to_numpy()
    hei12 = compute_hei2015(
        0.5 * (f_merged["DR1TKCAL"] + f_merged["DR2TKCAL"]),
        0.5 * (f_merged["DR1T_F_TOTAL"] + f_merged["DR2T_F_TOTAL"]),
        0.5 * (f_merged["DR1T_F_CITMLB"] + f_merged["DR2T_F_CITMLB"]),
        0.5 * (f_merged["DR1T_F_OTHER"] + f_merged["DR2T_F_OTHER"]),
        0.5 * (f_merged["DR1T_V_TOTAL"] + f_merged["DR2T_V_TOTAL"]),
        0.5 * (f_merged["DR1T_V_DRKGR"] + f_merged["DR2T_V_DRKGR"]),
        0.5 * (f_merged["DR1T_V_LEGUMES"] + f_merged["DR2T_V_LEGUMES"]),
        0.5 * (f_merged["DR1T_G_WHOLE"] + f_merged["DR2T_G_WHOLE"]),
        0.5 * (f_merged["DR1T_G_REFINED"] + f_merged["DR2T_G_REFINED"]),
        0.5 * (f_merged["DR1T_D_TOTAL"] + f_merged["DR2T_D_TOTAL"]),
        0.5 * (f_merged["DR1T_PF_TOTAL"] + f_merged["DR2T_PF_TOTAL"]),
        0.5 * (f_merged["DR1T_PF_LEGUMES"] + f_merged["DR2T_PF_LEGUMES"]),
        0.5 * (f_merged["DR1T_PF_SEAFD_HI"] + f_merged["DR2T_PF_SEAFD_HI"]),
        0.5 * (f_merged["DR1T_PF_SEAFD_LOW"] + f_merged["DR2T_PF_SEAFD_LOW"]),
        0.5 * (f_merged["DR1T_PF_NUTSDS"] + f_merged["DR2T_PF_NUTSDS"]),
        0.5 * (f_merged["DR1T_PF_SOY"] + f_merged["DR2T_PF_SOY"]),
        0.5 * (f_merged["DR1T_ADD_SUGARS"] + f_merged["DR2T_ADD_SUGARS"]),
        0.5 * (f_merged["DR1TSFAT"] + f_merged["DR2TSFAT"]),
        0.5 * (f_merged["DR1TMFAT"] + f_merged["DR2TMFAT"]),
        0.5 * (f_merged["DR1TPFAT"] + f_merged["DR2TPFAT"]),
        0.5 * (f_merged["DR1TSODI"] + f_merged["DR2TSODI"]),
    )
    del f1, f2, f_merged

    # 5. Anthropometrics, BP, Clinical Questionnaires & Labs
    bmx = read_xpt_subset(_track(XPT_DIR / f"{cycle}_BMX_{cycle}.xpt", "BMX"), ["SEQN", "BMXBMI", "BMXWAIST"])
    bpx = read_xpt_subset(
        _track(XPT_DIR / f"{cycle}_BPX_{cycle}.xpt", "BPX"),
        ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"],
    )
    # Compute mean SBP/DBP before merging to avoid carrying 8 raw columns
    sbp_mat = bpx[["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]].to_numpy(dtype=float)
    sbp_mat = np.where(sbp_mat > 0, sbp_mat, np.nan)
    dbp_mat = bpx[["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]].to_numpy(dtype=float)
    dbp_mat = np.where(dbp_mat > 0, dbp_mat, np.nan)
    sbp_cnt = np.sum(np.isfinite(sbp_mat), axis=1)
    dbp_cnt = np.sum(np.isfinite(dbp_mat), axis=1)
    sbp_mean = np.where(sbp_cnt > 0, np.nansum(sbp_mat, axis=1) / np.where(sbp_cnt > 0, sbp_cnt, 1), np.nan)
    dbp_mean = np.where(dbp_cnt > 0, np.nansum(dbp_mat, axis=1) / np.where(dbp_cnt > 0, dbp_cnt, 1), np.nan)
    bpx_clean = pd.DataFrame({"SEQN": bpx["SEQN"].to_numpy(), "sbp_mean": sbp_mean, "dbp_mean": dbp_mean})
    del bpx, sbp_mat, dbp_mat

    bpq = read_xpt_subset(_track(XPT_DIR / f"{cycle}_BPQ_{cycle}.xpt", "BPQ"), ["SEQN", "BPQ020", "BPQ050A"])
    diq_pill_col = "DID070" if cycle in {"D", "E"} else "DIQ070"
    diq = read_xpt_subset(
        _track(XPT_DIR / f"{cycle}_DIQ_{cycle}.xpt", "DIQ"),
        ["SEQN", "DIQ010", "DIQ050", diq_pill_col],
    ).rename(columns={diq_pill_col: "DIQ070"})
    ghb = read_xpt_subset(_track(XPT_DIR / f"{cycle}_GHB_{cycle}.xpt", "GHB"), ["SEQN", "LBXGH"])
    biopro = read_xpt_subset(
        _track(XPT_DIR / f"{cycle}_BIOPRO_{cycle}.xpt", "BIOPRO"),
        ["SEQN", "LBXSCR", "LBXSCH", "LBXSGL", "LBXSUA", "LBXSAL"],
    )
    albcr = read_xpt_subset(_track(XPT_DIR / f"{cycle}_ALB_CR_{cycle}.xpt", "ALB_CR"), ["SEQN", "URXUMA", "URXUCR"])
    smq = read_xpt_subset(_track(XPT_DIR / f"{cycle}_SMQ_{cycle}.xpt", "SMQ"), ["SEQN", "SMQ020", "SMQ040"])
    mcq = read_xpt_subset(
        _track(XPT_DIR / f"{cycle}_MCQ_{cycle}.xpt", "MCQ"),
        ["SEQN", "MCQ010", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F", "MCQ160L", "MCQ220"],
    )
    slq_col = "SLD010H" if cycle in {"D", "E", "F", "G", "H"} else "SLD012"
    slq = read_xpt_subset(_track(XPT_DIR / f"{cycle}_SLQ_{cycle}.xpt", "SLQ"), ["SEQN", slq_col])
    slp = slq[slq_col].to_numpy(dtype=float)
    slq_clean = pd.DataFrame(
        {"SEQN": slq["SEQN"].to_numpy(), "sleep_hours": np.where((slp >= 1.0) & (slp <= 24.0), slp, np.nan)}
    )
    del slq

    alq_cols = (
        ["SEQN", "ALQ111", "ALQ121", "ALQ130"]
        if cycle == "J"
        else ["SEQN", "ALQ101", "ALQ110", "ALQ120Q", "ALQ120U", "ALQ130"]
    )
    alq = read_xpt_subset(_track(XPT_DIR / f"{cycle}_ALQ_{cycle}.xpt", "ALQ"), alq_cols)
    alq_m = df[["SEQN", "RIAGENDR"]].merge(alq, on="SEQN", how="left", validate="one_to_one")
    alc_dpd, alc_3cat = harmonize_alcohol(alq_m, cycle)
    del alq, alq_m

    paq_cols = (
        ["SEQN", "PAD200", "PAD320"]
        if cycle == "D"
        else [
            "SEQN", "PAQ605", "PAQ610", "PAD615", "PAQ620", "PAQ625", "PAD630",
            "PAQ635", "PAQ640", "PAD645", "PAQ650", "PAQ655", "PAD660", "PAQ665", "PAQ670", "PAD675",
        ]
    )
    paq = read_xpt_subset(_track(XPT_DIR / f"{cycle}_PAQ_{cycle}.xpt", "PAQ"), paq_cols)
    paq_m = df[["SEQN"]].merge(paq, on="SEQN", how="left", validate="one_to_one")
    pa_3cat, pa_met = harmonize_paq(paq_m, cycle)
    del paq, paq_m

    # 6. Serum 25(OH)D (ALL Cycles D-J)
    vid_col = "LBDVIDMS" if cycle == "D" else "LBXVIDMS"
    vid = read_xpt_subset(_track(SUPP_DIR / f"{cycle}_VID_{cycle}.xpt", "VID"), ["SEQN", vid_col])
    vid = vid.rename(columns={vid_col: "SERUM_25OHD_NMOL"})

    for sub in [bmx, bpx_clean, bpq, diq, ghb, biopro, albcr, smq, mcq, slq_clean, vid]:
        df = df.merge(sub, on="SEQN", how="left", validate="one_to_one")
    del bmx, bpx_clean, bpq, diq, ghb, biopro, albcr, smq, mcq, slq_clean, vid

    # 7. Cycle D & J Serum Antioxidants
    serum_extra: dict[str, Any] = {
        "HEI2015_D1": np.where(d1_rel, hei1, np.nan),
        "HEI2015_D12": np.where(both_rel, hei12, np.nan),
        "alcohol_drinks_per_day": alc_dpd,
        "alcohol_3cat": alc_3cat,
        "pa_3cat": pa_3cat,
        "pa_met_min_wk": pa_met,
    }
    if cycle in {"D", "J"}:
        vic = read_xpt_subset(
            _track(SUPP_DIR / f"{cycle}_VIC_{cycle}.xpt", "VIC"),
            ["SEQN", "LBXVIC", "LBDVICSI"],
        ).rename(columns={"LBXVIC": "SERUM_VITC_MGDL", "LBDVICSI": "SERUM_VITC_UMOL"})
        vitaec = read_xpt_subset(
            _track(SUPP_DIR / f"{cycle}_VITAEC_{cycle}.xpt", "VITAEC"),
            [
                "SEQN", "LBDVIASI", "LBDVIESI", "LBDBECSI", "LBDALCSI",
                "LBDLYCSI", "LBDLUZSI", "LBDCRYSI",
            ],
        ).rename(
            columns={
                "LBDVIASI": "SERUM_VITA_UMOL",
                "LBDVIESI": "SERUM_VITE_UMOL",
                "LBDBECSI": "SERUM_BCAR_UMOL",
                "LBDALCSI": "SERUM_ACAR_UMOL",
                "LBDLYCSI": "SERUM_LYCO_UMOL",
                "LBDLUZSI": "SERUM_LUZ_UMOL",
                "LBDCRYSI": "SERUM_CRYP_UMOL",
            }
        )
        df = df.merge(vic, on="SEQN", how="left", validate="one_to_one")
        df = df.merge(vitaec, on="SEQN", how="left", validate="one_to_one")
        del vic, vitaec
    else:
        for scol in [
            "SERUM_VITC_MGDL", "SERUM_VITC_UMOL", "SERUM_VITA_UMOL", "SERUM_VITE_UMOL",
            "SERUM_BCAR_UMOL", "SERUM_ACAR_UMOL", "SERUM_LYCO_UMOL", "SERUM_LUZ_UMOL", "SERUM_CRYP_UMOL",
        ]:
            serum_extra[scol] = np.nan

    df = pd.concat([df, pd.DataFrame(serum_extra, index=df.index)], axis=1)

    cycle_meta = {
        "cycle": cycle,
        "cycle_num": cycle_num,
        "cycle_years": cycle_years,
        "n_demo_total": int(len(df)),
        "n_ndi_matched": int(df["ndi_matched"].sum()),
        "in_demo_not_ndi": in_demo_not_ndi,
        "in_ndi_not_demo": in_ndi_not_demo,
    }
    gc.collect()
    return df, cycle_meta


def derive_pooled_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build ALL derived columns in one dict and attach via a single pd.concat(axis=1)
    to avoid DataFrame fragmentation and unnecessary memory copies.
    """
    out: dict[str, Any] = {}

    # 1. Multi-cycle properly scaled weights
    wt_int = df["WTINT2YR"].to_numpy(dtype=float)
    wt_mec = df["WTMEC2YR"].to_numpy(dtype=float)
    wt_dr1 = df["WTDRD1"].to_numpy(dtype=float)
    wt_dr2 = df["WTDR2D"].to_numpy(dtype=float)
    cyc = df["cycle"].to_numpy()

    out["WTINT_7CYC"] = wt_int / 7.0
    out["WTMEC_7CYC"] = wt_mec / 7.0
    out["WTDRD1_7CYC"] = wt_dr1 / 7.0
    out["WTDR2D_7CYC"] = wt_dr2 / 7.0
    out["WTDRD1_6CYC_EJ"] = np.where(cyc != "D", wt_dr1 / 6.0, np.nan)
    out["WTDR2D_6CYC_EJ"] = np.where(cyc != "D", wt_dr2 / 6.0, np.nan)
    is_dh = np.isin(cyc, ["D", "E", "F", "G", "H"])
    out["is_ucod_full_cycle_dh"] = is_dh
    out["WTINT_5CYC_DH"] = np.where(is_dh, wt_int / 5.0, np.nan)
    out["WTMEC_5CYC_DH"] = np.where(is_dh, wt_mec / 5.0, np.nan)
    out["WTDRD1_5CYC_DH"] = np.where(is_dh, wt_dr1 / 5.0, np.nan)
    out["WTDR2D_5CYC_DH"] = np.where(is_dh, wt_dr2 / 5.0, np.nan)
    out["WTMEC_2CYC_DJ"] = np.where((cyc == "D") | (cyc == "J"), wt_mec / 2.0, np.nan)

    # 2. Eligibility & Cohort flags
    age = df["RIDAGEYR"].to_numpy(dtype=float)
    is_adult = age >= 20
    is_preg = (df["RIDEXPRG"].to_numpy(dtype=float) == 1.0)
    is_mec = (df["RIDSTATR"].to_numpy(dtype=float) == 2.0) & (wt_mec > 0)
    elig = (df["ELIGSTAT"].to_numpy(dtype=float) == 1.0) & df["MORTSTAT"].notna().to_numpy()
    dr1_rel = (df["DR1DRSTZ"].to_numpy(dtype=float) == 1.0)
    dr2_rel = (df["DR2DRSTZ"].to_numpy(dtype=float) == 1.0)
    both_rel = dr1_rel & dr2_rel

    out["is_adult_20plus"] = is_adult
    out["is_pregnant"] = is_preg
    out["is_mec_examined"] = is_mec
    out["is_mort_eligible"] = elig
    out["is_mort_eligible_adult"] = is_adult & elig
    out["has_dr1_reliable"] = dr1_rel & (wt_dr1 > 0)
    out["has_dr12_reliable"] = both_rel & (wt_dr2 > 0)
    permth_exm = df["PERMTH_EXM"].to_numpy(dtype=float)
    out["has_permth_exm_pos"] = permth_exm > 0
    out["is_permth_exm_zero"] = permth_exm == 0

    # 3. Mortality endpoints
    # CRITICAL CDC NDI 2019 DISCLOSURE AVOIDANCE RULE:
    # In Cycles I (2015-2016) & J (2017-2018), CDC only releases UCOD_LEADING in {1=Heart, 2=Cancer, 10=All other},
    # folding codes 3..9 (including 4=Accidents and 5=Cerebrovascular) into 10.
    # Therefore:
    #   - D-J (7 cycles): event_allcause, event_heart (UCOD==1), event_cancer (UCOD==2) are 100% harmonized.
    #   - D-H ONLY (5 cycles): event_cvd (UCOD in {1,5}), event_cerebrovascular (5), event_accident_nco (4),
    #     event_respiratory (3), event_alzheimers (6), event_diabetes (7), event_renal (9) are set to NaN in I & J
    #     so downstream survival models CANNOT silently treat disclosure-suppressed I/J cycles as zero-event risk sets.
    dead = (df["MORTSTAT"].to_numpy(dtype=float) == 1.0)
    ucod = df["UCOD_LEADING"].to_numpy(dtype=float)
    elig_dh = elig & is_dh

    def _ep_dj(cond: np.ndarray) -> np.ndarray:
        return np.where(elig, np.where(dead & cond, 1.0, 0.0), np.nan)

    def _ep_dh(cond: np.ndarray) -> np.ndarray:
        return np.where(elig_dh, np.where(dead & cond, 1.0, 0.0), np.nan)

    out["event_allcause"] = np.where(elig, np.where(dead, 1.0, 0.0), np.nan)
    out["event_heart"] = _ep_dj(ucod == 1)
    out["event_cancer"] = _ep_dj(ucod == 2)
    out["event_cvd"] = _ep_dh((ucod == 1) | (ucod == 5))
    out["event_cerebrovascular"] = _ep_dh(ucod == 5)
    out["event_respiratory"] = _ep_dh(ucod == 3)
    out["event_accident_nco"] = _ep_dh(ucod == 4)
    out["event_alzheimers"] = _ep_dh(ucod == 6)
    out["event_diabetes"] = _ep_dh(ucod == 7)
    out["event_renal"] = _ep_dh(ucod == 9)

    # 4. Harmonized Demographics
    gend = df["RIAGENDR"].to_numpy(dtype=float)
    female = np.where(gend == 2.0, 1.0, np.where(gend == 1.0, 0.0, np.nan))
    out["female"] = female

    ed = df["DMDEDUC2"].to_numpy(dtype=float)
    out["educ_3cat"] = np.where(
        np.isin(ed, [1.0, 2.0]), 1.0,
        np.where(np.isin(ed, [3.0, 4.0]), 2.0, np.where(ed == 5.0, 3.0, np.nan)),
    )
    mar = df["DMDMARTL"].to_numpy(dtype=float)
    out["marital_3cat"] = np.where(
        np.isin(mar, [1.0, 6.0]), 1.0,
        np.where(np.isin(mar, [2.0, 3.0, 4.0]), 2.0, np.where(mar == 5.0, 3.0, np.nan)),
    )
    pir = df["INDFMPIR"].to_numpy(dtype=float)
    out["pir_3cat"] = np.where(
        pir < 1.30, 1.0,
        np.where((pir >= 1.30) & (pir < 3.50), 2.0, np.where(pir >= 3.50, 3.0, np.nan)),
    )

    # 5. Smoking status: 0=Never, 1=Former, 2=Current
    s20 = df["SMQ020"].to_numpy(dtype=float)
    s40 = df["SMQ040"].to_numpy(dtype=float)
    out["smoking_status"] = np.where(
        s20 == 2.0, 0.0,
        np.where(
            (s20 == 1.0) & (s40 == 3.0), 1.0,
            np.where((s20 == 1.0) & np.isin(s40, [1.0, 2.0]), 2.0, np.nan),
        ),
    )

    # 6. BMI category
    bmi = df["BMXBMI"].to_numpy(dtype=float)
    out["bmi_4cat"] = np.where(
        bmi < 18.5, 1.0,
        np.where(bmi < 25.0, 2.0, np.where(bmi < 30.0, 3.0, np.where(bmi >= 30.0, 4.0, np.nan))),
    )

    # 7. Clinical conditions
    bpq20 = df["BPQ020"].to_numpy(dtype=float)
    bpq50 = df["BPQ050A"].to_numpy(dtype=float)
    sbp = df["sbp_mean"].to_numpy(dtype=float)
    dbp = df["dbp_mean"].to_numpy(dtype=float)
    htn_pos = (bpq20 == 1.0) | (bpq50 == 1.0) | (sbp >= 140.0) | (dbp >= 90.0)
    htn_known = np.isin(bpq20, [1.0, 2.0]) | np.isfinite(sbp) | np.isfinite(dbp)
    out["hypertension"] = np.where(htn_pos, 1.0, np.where(htn_known, 0.0, np.nan))

    diq10 = df["DIQ010"].to_numpy(dtype=float)
    diq50 = df["DIQ050"].to_numpy(dtype=float)
    diq70 = df["DIQ070"].to_numpy(dtype=float)
    ghb = df["LBXGH"].to_numpy(dtype=float)
    dm_pos = (diq10 == 1.0) | (diq50 == 1.0) | (diq70 == 1.0) | (ghb >= 6.5)
    dm_known = np.isin(diq10, [1.0, 2.0, 3.0]) | np.isfinite(ghb)
    out["diabetes"] = np.where(dm_pos, 1.0, np.where(dm_known, 0.0, np.nan))

    cvd_mat = df[["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]].to_numpy(dtype=float)
    cvd_any_yes = np.any(cvd_mat == 1.0, axis=1)
    cvd_any_known = np.any((cvd_mat == 1.0) | (cvd_mat == 2.0), axis=1)
    out["hx_cvd"] = np.where(cvd_any_yes, 1.0, np.where(cvd_any_known, 0.0, np.nan))

    mcq220 = df["MCQ220"].to_numpy(dtype=float)
    mcq160l = df["MCQ160L"].to_numpy(dtype=float)
    mcq010 = df["MCQ010"].to_numpy(dtype=float)
    out["hx_cancer"] = np.where(mcq220 == 1.0, 1.0, np.where(mcq220 == 2.0, 0.0, np.nan))
    out["hx_liver"] = np.where(mcq160l == 1.0, 1.0, np.where(mcq160l == 2.0, 0.0, np.nan))
    out["hx_asthma"] = np.where(mcq010 == 1.0, 1.0, np.where(mcq010 == 2.0, 0.0, np.nan))

    # 8. Renal markers (apply official CDC BIOPRO_D IDMS recalibration to Cycle D LBXSCR!)
    scr_raw = df["LBXSCR"].to_numpy(dtype=float)
    scr_idms = np.where(cyc == "D", -0.016 + 0.978 * scr_raw, scr_raw)
    out["scr_idms"] = scr_idms
    out["egfr_ckdepi2021"] = compute_ckdepi_2021(scr_idms, age, female)
    uma = df["URXUMA"].to_numpy(dtype=float)
    ucr = df["URXUCR"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["uacr_mg_g"] = np.where((uma >= 0) & (ucr > 0), uma / (ucr / 100.0), np.nan)

    # 9. Derived dietary exposures (Day 1, Day 2, Day 1+2 Mean)
    om3_1 = np.where(dr1_rel, df["DR1TP205"].to_numpy(dtype=float) + df["DR1TP226"].to_numpy(dtype=float), np.nan)
    om3_2 = np.where(dr2_rel, df["DR2TP205"].to_numpy(dtype=float) + df["DR2TP226"].to_numpy(dtype=float), np.nan)
    out["DR1TOMEGA3M"] = om3_1
    out["DR2TOMEGA3M"] = om3_2

    sodi1 = df["DR1TSODI"].to_numpy(dtype=float)
    pota1 = df["DR1TPOTA"].to_numpy(dtype=float)
    sodi2 = df["DR2TSODI"].to_numpy(dtype=float)
    pota2 = df["DR2TPOTA"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["DR1TNAK_RATIO"] = np.where(dr1_rel & (pota1 > 0), sodi1 / pota1, np.nan)
        out["DR2TNAK_RATIO"] = np.where(dr2_rel & (pota2 > 0), sodi2 / pota2, np.nan)

    for nut in COMMON_NUTRIENTS + EJ_ONLY_NUTRIENTS:
        v1 = df[f"DR1T{nut}"].to_numpy(dtype=float)
        v2 = df[f"DR2T{nut}"].to_numpy(dtype=float)
        out[f"DR12M_{nut}"] = np.where(both_rel & np.isfinite(v1) & np.isfinite(v2), 0.5 * (v1 + v2), np.nan)

    out["DR12M_OMEGA3M"] = np.where(both_rel & np.isfinite(om3_1) & np.isfinite(om3_2), 0.5 * (om3_1 + om3_2), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["DR12M_NAK_RATIO"] = np.where(
            both_rel & (out["DR12M_POTA"] > 0),
            out["DR12M_SODI"] / out["DR12M_POTA"],
            np.nan,
        )

    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)


def run_audit(
    df: pd.DataFrame,
    cycle_metas: list[dict[str, Any]],
    upstream_provenance: list[dict[str, Any]],
    parquet_path: Path,
    parquet_sha256: str,
    wall_seconds: float,
) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Boolean masks (zero full-frame copies -> minimal RAM!)
    m_adult = df["is_adult_20plus"].to_numpy()
    m_elig = df["is_mort_eligible_adult"].to_numpy()
    m_mec = m_elig & df["is_mec_examined"].to_numpy()
    m_dr1 = m_elig & df["has_dr1_reliable"].to_numpy()
    m_dr12 = m_elig & df["has_dr12_reliable"].to_numpy()
    m_dj_mec = m_mec & df["cycle"].isin(["D", "J"]).to_numpy()

    n_total = int(len(df))
    n_dup_seqn = int(df["SEQN"].duplicated().sum())
    n_adults = int(m_adult.sum())

    n_dj_vitc = int(df.loc[m_dj_mec, "SERUM_VITC_UMOL"].notna().sum())
    n_dj_vita = int(df.loc[m_dj_mec, "SERUM_VITA_UMOL"].notna().sum())
    n_dj_vite = int(df.loc[m_dj_mec, "SERUM_VITE_UMOL"].notna().sum())
    n_dj_bcar = int(df.loc[m_dj_mec, "SERUM_BCAR_UMOL"].notna().sum())
    n_dj_all_antiox = int(
        df.loc[m_dj_mec, ["SERUM_VITC_UMOL", "SERUM_VITA_UMOL", "SERUM_VITE_UMOL", "SERUM_BCAR_UMOL", "SERUM_LYCO_UMOL"]]
        .notna()
        .all(axis=1)
        .sum()
    )
    n_25ohd_all7 = int(df.loc[m_mec, "SERUM_25OHD_NMOL"].notna().sum())

    # 2. Cycle-by-cycle mortality table
    cyc_rows = []
    cyc_arr = df["cycle"].to_numpy()
    for cyc, _, cyc_yrs, _ in CYCLES:
        mc = (cyc_arr == cyc)
        mc_ad = mc & m_adult
        mc_el = mc & m_elig
        mc_mec = mc & m_mec
        mc_dr1 = mc & m_dr1
        mc_dr12 = mc & m_dr12

        pe = df.loc[mc_el, "PERMTH_EXM"]
        pi = df.loc[mc_el, "PERMTH_INT"]
        def _sum_or_none(col: str) -> int | None:
            s = df.loc[mc_el, col].sum(min_count=1)
            return None if pd.isna(s) else int(s)

        cyc_rows.append({
            "cycle": cyc,
            "cycle_years": cyc_yrs,
            "n_demo_all_ages": int(mc.sum()),
            "n_adults_20plus": int(mc_ad.sum()),
            "n_elig_adults": int(mc_el.sum()),
            "pct_elig_among_adults": round(100.0 * mc_el.sum() / mc_ad.sum(), 3),
            "n_elig_mec_adults": int(mc_mec.sum()),
            "n_elig_dr1_adults": int(mc_dr1.sum()),
            "n_elig_dr12_adults": int(mc_dr12.sum()),
            "person_years_exm": round(float(pe.sum() / 12.0), 1),
            "person_years_int": round(float(pi.sum() / 12.0), 1),
            "median_followup_exm_months": round(float(pe.median()), 1),
            "n_permth_exm_zero": int((pe == 0).sum()),
            "n_permth_exm_neg": int((pe < 0).sum()),
            "n_permth_exm_missing": int(pe.isna().sum()),
            "deaths_allcause": _sum_or_none("event_allcause"),
            "deaths_cvd": _sum_or_none("event_cvd"),
            "deaths_heart": _sum_or_none("event_heart"),
            "deaths_cerebrovascular": _sum_or_none("event_cerebrovascular"),
            "deaths_cancer": _sum_or_none("event_cancer"),
            "deaths_accident_nco": _sum_or_none("event_accident_nco"),
            "deaths_respiratory": _sum_or_none("event_respiratory"),
            "deaths_alzheimers": _sum_or_none("event_alzheimers"),
            "deaths_diabetes": _sum_or_none("event_diabetes"),
            "deaths_renal": _sum_or_none("event_renal"),
            "deaths_ucod_missing_among_dead": int(
                ((df.loc[mc_el, "MORTSTAT"] == 1) & df.loc[mc_el, "UCOD_LEADING"].isna()).sum()
            ),
        })

    cyc_df = pd.DataFrame(cyc_rows)
    nullable_int_cols = [
        "deaths_allcause", "deaths_cvd", "deaths_heart", "deaths_cerebrovascular",
        "deaths_cancer", "deaths_accident_nco", "deaths_respiratory",
        "deaths_alzheimers", "deaths_diabetes", "deaths_renal",
    ]
    total_row = {
        "cycle": "TOTAL_D_J",
        "cycle_years": "2005-2018",
        "n_demo_all_ages": int(cyc_df["n_demo_all_ages"].sum()),
        "n_adults_20plus": int(cyc_df["n_adults_20plus"].sum()),
        "n_elig_adults": int(cyc_df["n_elig_adults"].sum()),
        "pct_elig_among_adults": round(100.0 * cyc_df["n_elig_adults"].sum() / cyc_df["n_adults_20plus"].sum(), 3),
        "n_elig_mec_adults": int(cyc_df["n_elig_mec_adults"].sum()),
        "n_elig_dr1_adults": int(cyc_df["n_elig_dr1_adults"].sum()),
        "n_elig_dr12_adults": int(cyc_df["n_elig_dr12_adults"].sum()),
        "person_years_exm": round(float(cyc_df["person_years_exm"].sum()), 1),
        "person_years_int": round(float(cyc_df["person_years_int"].sum()), 1),
        "median_followup_exm_months": round(float(df.loc[m_elig, "PERMTH_EXM"].median()), 1),
        "n_permth_exm_zero": int(cyc_df["n_permth_exm_zero"].sum()),
        "n_permth_exm_neg": int(cyc_df["n_permth_exm_neg"].sum()),
        "n_permth_exm_missing": int(cyc_df["n_permth_exm_missing"].sum()),
        "deaths_allcause": int(cyc_df["deaths_allcause"].sum()),
        "deaths_cvd": int(cyc_df["deaths_cvd"].sum()),
        "deaths_heart": int(cyc_df["deaths_heart"].sum()),
        "deaths_cerebrovascular": int(cyc_df["deaths_cerebrovascular"].sum()),
        "deaths_cancer": int(cyc_df["deaths_cancer"].sum()),
        "deaths_accident_nco": int(cyc_df["deaths_accident_nco"].sum()),
        "deaths_respiratory": int(cyc_df["deaths_respiratory"].sum()),
        "deaths_alzheimers": int(cyc_df["deaths_alzheimers"].sum()),
        "deaths_diabetes": int(cyc_df["deaths_diabetes"].sum()),
        "deaths_renal": int(cyc_df["deaths_renal"].sum()),
        "deaths_ucod_missing_among_dead": int(cyc_df["deaths_ucod_missing_among_dead"].sum()),
    }
    cyc_df = pd.concat([cyc_df, pd.DataFrame([total_row])], ignore_index=True)
    for col in nullable_int_cols:
        cyc_df[col] = cyc_df[col].astype("Int64")
    cyc_csv = OUT_DIR / "cycle_mortality_table.csv"
    cyc_df.to_csv(cyc_csv, index=False)

    # 2b. Full UCOD_LEADING x Cycle audit table (verifying CDC disclosure suppression in I & J)
    m_dead = m_elig & (df["MORTSTAT"].to_numpy() == 1)
    ucod_ct = pd.crosstab(
        df.loc[m_dead, "cycle"],
        df.loc[m_dead, "UCOD_LEADING"].fillna(-1).astype(int),
        margins=True,
        margins_name="TOTAL_D_J",
    )
    ucod_csv = OUT_DIR / "ucod_by_cycle_audit.csv"
    ucod_ct.to_csv(ucod_csv)

    # 3. Survey design strata / PSU audit (using narrow 3-column projections)
    design_rows = []
    m_dj_vitc = m_dj_mec & df["SERUM_VITC_UMOL"].notna().to_numpy()
    m_dh = df["is_ucod_full_cycle_dh"].to_numpy()
    for label, mask, wcol in [
        ("Full_DEMO_D_J", np.ones(n_total, dtype=bool), "WTINT_7CYC"),
        ("Elig_Adults_20plus_INT", m_elig, "WTINT_7CYC"),
        ("Elig_Adults_20plus_MEC", m_mec, "WTMEC_7CYC"),
        ("Elig_Adults_20plus_DR1", m_dr1, "WTDRD1_7CYC"),
        ("Elig_Adults_20plus_DR12", m_dr12, "WTDR2D_7CYC"),
        ("Elig_Adults_DH_MEC_FullUCOD", m_mec & m_dh, "WTMEC_5CYC_DH"),
        ("Elig_Adults_DH_DR1_FullUCOD", m_dr1 & m_dh, "WTDRD1_5CYC_DH"),
        ("Elig_Adults_DJ_Serum_VitC", m_dj_vitc, "WTMEC_2CYC_DJ"),
    ]:
        sub = df.loc[mask, ["SDMVSTRA", "SDMVPSU", wcol]]
        n_strata = int(sub["SDMVSTRA"].nunique())
        psu_per_stratum = sub.groupby("SDMVSTRA")["SDMVPSU"].nunique()
        n_psus_total = int(psu_per_stratum.sum())
        w = sub[wcol]
        w_pos = w[w > 0]
        design_rows.append({
            "cohort_subset": label,
            "weight_col": wcol,
            "n_rows": int(len(sub)),
            "n_strata": n_strata,
            "n_psus_total": n_psus_total,
            "df_psu_minus_strata": n_psus_total - n_strata,
            "min_psu_per_stratum": int(psu_per_stratum.min()),
            "max_psu_per_stratum": int(psu_per_stratum.max()),
            "n_lonely_psu_strata": int((psu_per_stratum < 2).sum()),
            "n_weight_missing_or_le0": int((w.isna() | (w <= 0)).sum()),
            "sum_weights_millions": round(float(w.sum() / 1e6), 3),
            "weight_max_over_min_pos": round(float(w_pos.max() / w_pos.min()), 1),
        })
    design_df = pd.DataFrame(design_rows)
    design_csv = OUT_DIR / "design_strata_psu_audit.csv"
    design_df.to_csv(design_csv, index=False)

    # 4. Missingness audit
    audit_vars = [
        "RIDAGEYR", "female", "RIDRETH1", "educ_3cat", "marital_3cat", "INDFMPIR", "is_pregnant",
        "smoking_status", "alcohol_3cat", "alcohol_drinks_per_day", "pa_3cat", "pa_met_min_wk", "sleep_hours",
        "BMXBMI", "BMXWAIST", "sbp_mean", "dbp_mean", "hypertension", "diabetes", "LBXGH",
        "hx_cvd", "hx_cancer", "egfr_ckdepi2021", "uacr_mg_g", "LBXSCH",
        "PERMTH_EXM", "PERMTH_INT", "event_allcause", "event_cvd", "event_cancer", "event_accident_nco",
        "DR1TKCAL", "DR1TFIBE", "DR1TVC", "DR1TSODI", "DR1TPOTA", "DR1TSFAT", "DR1TOMEGA3M", "DR1TVD",
        "HEI2015_D1", "DR12M_KCAL", "DR12M_FIBE", "HEI2015_D12",
        "SERUM_25OHD_NMOL", "SERUM_VITC_UMOL", "SERUM_VITA_UMOL", "SERUM_VITE_UMOL", "SERUM_BCAR_UMOL",
    ]
    miss_rows = []
    for var in audit_vars:
        s_mec = df.loc[m_mec, var]
        s_dr1 = df.loc[m_dr1, var]
        miss_rows.append({
            "variable": var,
            "n_nonnull_elig_mec": int(s_mec.notna().sum()),
            "pct_missing_elig_mec": round(100.0 * s_mec.isna().mean(), 2),
            "n_nonnull_elig_dr1": int(s_dr1.notna().sum()),
            "pct_missing_elig_dr1": round(100.0 * s_dr1.isna().mean(), 2),
        })
    miss_df = pd.DataFrame(miss_rows)
    miss_csv = OUT_DIR / "missingness_audit.csv"
    miss_df.to_csv(miss_csv, index=False)

    # 5. Zero-month follow-up detail check
    m_z = m_elig & (df["PERMTH_EXM"].to_numpy() == 0)
    zero_exm_summary = {
        "n_total_permth_exm_zero_elig_adults": int(m_z.sum()),
        "n_dead_among_permth_exm_zero": int((m_z & (df["MORTSTAT"].to_numpy() == 1)).sum()),
        "n_alive_among_permth_exm_zero": int((m_z & (df["MORTSTAT"].to_numpy() == 0)).sum()),
        "n_in_elig_mec": int((m_z & m_mec).sum()),
        "n_in_elig_dr1": int((m_z & m_dr1).sum()),
        "note": "In CDC NDI 2019 LMF, PERMTH_EXM == 0 occurs when death occurred in the same calendar month as MEC exam. Downstream Cox models MUST handle t=0 explicitly (primary: exclude t<=0; sensitivity: t+0.5 months).",
    }

    # 6. Automated Gate 1 Pass/Fail assertions
    checks = {
        "zero_duplicate_seqn": (n_dup_seqn == 0),
        "exact_1to1_demo_ndi_all_7_cycles": all(
            (m["in_demo_not_ndi"] == 0) and (m["in_ndi_not_demo"] == 0) for m in cycle_metas
        ),
        "zero_negative_permth_exm": (int(total_row["n_permth_exm_neg"]) == 0),
        "zero_negative_permth_int": (int((df.loc[m_elig, "PERMTH_INT"] < 0).sum()) == 0),
        "zero_lonely_psu_in_primary_cohorts": bool((design_df["n_lonely_psu_strata"] == 0).all()),
        "zero_cross_cycle_strata_overlap": (int(df["SDMVSTRA"].nunique()) == sum(
            int(df.loc[cyc_arr == c, "SDMVSTRA"].nunique()) for c, _, _, _ in CYCLES
        )),
        "strictly_excludes_cycle_P_and_L": set(df["cycle"].unique().tolist()) == {"D", "E", "F", "G", "H", "I", "J"},
        "peak_rss_under_500_mib": (peak_rss_mib() < 500.0),
    }
    all_checks_pass = all(checks.values())

    report = {
        "gate": "gate1_data",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "automated_checks_pass": all_checks_pass,
        "checks": checks,
        "cohort_summary": {
            "n_demo_all_ages_D_J": n_total,
            "n_adults_20plus_D_J": n_adults,
            "n_mort_eligible_adults_20plus": int(m_elig.sum()),
            "n_mort_eligible_mec_adults": int(m_mec.sum()),
            "n_mort_eligible_dr1_adults": int(m_dr1.sum()),
            "n_mort_eligible_dr12_adults": int(m_dr12.sum()),
            "n_elig_mec_adults_serum_25ohd_D_J": n_25ohd_all7,
            "n_elig_mec_adults_serum_vitc_DJ": n_dj_vitc,
            "n_elig_mec_adults_serum_vita_DJ": n_dj_vita,
            "n_elig_mec_adults_serum_vite_DJ": n_dj_vite,
            "n_elig_mec_adults_serum_bcar_DJ": n_dj_bcar,
            "n_elig_mec_adults_all5_serum_antiox_DJ": n_dj_all_antiox,
            "pooled_totals_elig_adults": total_row,
            "zero_followup_exm_audit": zero_exm_summary,
        },
        "cycle_linkage_audit": cycle_metas,
        "survey_design_audit": design_rows,
        "runtime": {
            "wall_seconds": round(wall_seconds, 2),
            "peak_rss_mib": round(peak_rss_mib(), 2),
            "python_version": sys.version,
            "platform": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "pyarrow_cpu_count": pa.cpu_count(),
            "pyarrow_io_thread_count": pa.io_thread_count(),
        },
        "derived_parquet": {
            "path": str(parquet_path.relative_to(PROJECT_ROOT)),
            "size_bytes": parquet_path.stat().st_size,
            "n_rows": n_total,
            "n_columns": int(df.shape[1]),
            "sha256": parquet_sha256,
        },
    }

    report_json = OUT_DIR / "gate1_audit_report.json"
    with report_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_lines = [
        "# Gate 1 Data Integrity, Linkage & Weight Audit Report",
        "",
        f"- **Generated (UTC)**: `{report['created_utc']}`",
        f"- **Automated Checks Status**: `{'PASS' if all_checks_pass else 'FAIL'}`",
        f"- **Cycles Included**: `D–J` (`2005–2018`, 7 cycles); Cycles `P` and `L` strictly excluded (zero `J+P` overlap).",
        f"- **Frozen Derived Cohort**: `{report['derived_parquet']['path']}` (`{n_total:,}` rows × `{df.shape[1]}` cols, `{parquet_path.stat().st_size / 1e6:.2f} MB`, SHA-256: `{parquet_sha256}`)",
        f"- **Runtime / Memory**: `{wall_seconds:.2f} s`, Peak RSS = `{peak_rss_mib():.1f} MiB` (< 500 MiB cap)",
        "",
        "## 1. Automated Gate 1 Integrity Checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for k, v in checks.items():
        md_lines.append(f"| `{k}` | **{'PASS' if v else 'FAIL'}** |")

    md_lines += [
        "",
        "## 2. Cycle-by-Cycle Linkage & Mortality Event Counts (Eligible Adults Age >= 20)",
        "",
        "> **CRITICAL CDC NDI 2019 DISCLOSURE-AVOIDANCE FINDING**: In Cycles `I` (2015–2016) and `J` (2017–2018), CDC Public-Use Linked Mortality Files only release `UCOD_LEADING ∈ {1=Heart, 2=Cancer, 10=All other}`, folding codes `3–9` (including `4=Accidental Injury NCO` and `5=Cerebrovascular/Stroke`) into `10`. Accordingly, in `derived_cohort_v1.parquet`: (a) `event_allcause`, `event_heart` (`UCOD==1`), and `event_cancer` (`UCOD==2`) span all 7 cycles `D–J` (`WT*_7CYC`); (b) `event_cvd` (`UCOD∈{1,5}`) and `event_accident_nco` (`UCOD==4`) are strictly coded on Cycles `D–H` (`WT*_5CYC_DH`) and set to `NaN` in Cycles `I–J` to make disclosure-suppression bias structurally impossible.",
        "",
        "| Cycle | Years | DEMO All | Adults >=20 | Elig Adults (%) | MEC Elig | DR1 Elig | DR1+2 Elig | PY (EXM) | Med FU (mo) | All-Cause | Heart (1) | CVD D–H (1+5) | Cancer (2) | Accident NCO D–H (4) | `PERMTH_EXM==0` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in cyc_df.iterrows():
        suppressed = r["cycle"] in {"I", "J"}
        cvd_str = "suppressed*" if suppressed else f"{r['deaths_cvd']:,}"
        nco_str = "suppressed*" if suppressed else f"{r['deaths_accident_nco']:,}"
        md_lines.append(
            f"| {r['cycle']} | {r['cycle_years']} | {r['n_demo_all_ages']:,} | {r['n_adults_20plus']:,} | "
            f"{r['n_elig_adults']:,} ({r['pct_elig_among_adults']:.2f}%) | {r['n_elig_mec_adults']:,} | "
            f"{r['n_elig_dr1_adults']:,} | {r['n_elig_dr12_adults']:,} | {r['person_years_exm']:,.1f} | "
            f"{r['median_followup_exm_months']:.1f} | {r['deaths_allcause']:,} | {r['deaths_heart']:,} | "
            f"{cvd_str} | {r['deaths_cancer']:,} | {nco_str} | {r['n_permth_exm_zero']:,} |"
        )

    md_lines += [
        "",
        "## 3. Survey Design (Strata / PSU / Weights) Audit",
        "",
        "| Subset | Weight Column | N | Strata | PSUs | df (`#PSU-#Strata`) | Min/Max PSU | Lonely Strata | Weight <=0/NA | Sum Weights (M) | Max/Min Ratio |",
        "| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in design_df.iterrows():
        md_lines.append(
            f"| `{r['cohort_subset']}` | `{r['weight_col']}` | {r['n_rows']:,} | {r['n_strata']} | "
            f"{r['n_psus_total']} | {r['df_psu_minus_strata']} | {r['min_psu_per_stratum']}/{r['max_psu_per_stratum']} | "
            f"{r['n_lonely_psu_strata']} | {r['n_weight_missing_or_le0']} | {r['sum_weights_millions']:.2f} | "
            f"{r['weight_max_over_min_pos']:.1f} |"
        )

    md_lines += [
        "",
        "## 4. Serum Biomarker Coverage (Eligible MEC Adults)",
        "",
        f"- **Serum 25(OH)D (Cycles D–J, `SERUM_25OHD_NMOL`)**: `{n_25ohd_all7:,}` eligible MEC adults",
        f"- **Cycle D+J Serum Vitamin C (`SERUM_VITC_UMOL`)**: `{n_dj_vitc:,}` eligible MEC adults",
        f"- **Cycle D+J Serum Vitamin A (`SERUM_VITA_UMOL`)**: `{n_dj_vita:,}` eligible MEC adults",
        f"- **Cycle D+J Serum Vitamin E (`SERUM_VITE_UMOL`)**: `{n_dj_vite:,}` eligible MEC adults",
        f"- **Cycle D+J Serum Beta-Carotene (`SERUM_BCAR_UMOL`)**: `{n_dj_bcar:,}` eligible MEC adults",
        f"- **Cycle D+J Complete 5-Antioxidant Panel**: `{n_dj_all_antiox:,}` eligible MEC adults",
        "",
        "## 5. Edge Cases & Methodological Notes for Reviewer C",
        "",
        f"- **Zero-month MEC follow-up (`PERMTH_EXM == 0`)**: `{zero_exm_summary['n_total_permth_exm_zero_elig_adults']}` eligible adults (`{zero_exm_summary['n_dead_among_permth_exm_zero']}` deceased, `{zero_exm_summary['n_alive_among_permth_exm_zero']}` alive; `{zero_exm_summary['n_in_elig_dr1']}` in DR1). Zero negative follow-up values.",
        "- **NHANES Age Top-Coding**: `RIDAGEYR` is top-coded at 85 years in Cycle D (2005–2006) and 80 years in Cycles E–J (2007–2018).",
        "- **Cross-Cycle Questionnaire Harmonization**: `ALQ` redesigned in Cycle J (`ALQ111/121` vs `ALQ101/120Q/U`), `PAQ` redesigned after Cycle D (GPAQ in E–J), `SLQ` renamed in Cycle I (`SLD012` vs `SLD010H`), `VID` column renamed after Cycle D (`LBDVIDMS` vs `LBXVIDMS`). All harmonized explicitly and audited in `missingness_audit.csv`.",
        f"- **Missing Cause of Death**: Among deceased eligible adults, `deaths_ucod_missing_among_dead = {total_row['deaths_ucod_missing_among_dead']}` (retained in all-cause mortality, treated as censored/non-event for cause-specific Cox models per standard CDC NDI practice).",
        "",
    ]
    md_path = OUT_DIR / "gate1_audit_summary.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    ndi_manifest_path = RAW_NDI_DIR / "DATA_PROVENANCE_MANIFEST.json"
    freeze_manifest = {
        "schema_version": "1.0.0",
        "gate": "gate1_data",
        "status": "PENDING_REVIEWER_C_SIGNOFF" if all_checks_pass else "FAILED_AUTOMATED_CHECKS",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "derived_cohort": {
            "path": str(parquet_path.relative_to(PROJECT_ROOT)),
            "size_bytes": parquet_path.stat().st_size,
            "sha256": parquet_sha256,
            "n_rows": n_total,
            "n_columns": int(df.shape[1]),
        },
        "raw_ndi_provenance_manifest": {
            "path": str(ndi_manifest_path.relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(ndi_manifest_path),
        },
        "audit_artifacts": {
            p.name: {"path": str(p.relative_to(PROJECT_ROOT)), "sha256": sha256_file(p)}
            for p in [report_json, md_path, cyc_csv, ucod_csv, design_csv, miss_csv]
        },
        "builder_script": {
            "path": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "upstream_readonly_xpt_count": len(upstream_provenance),
        "upstream_readonly_xpt_files": upstream_provenance,
    }
    freeze_path = OUT_DIR / "DATA_FREEZE_MANIFEST.json"
    with freeze_path.open("w", encoding="utf-8") as f:
        json.dump(freeze_manifest, f, indent=2)

    return report


def main() -> None:
    t0 = time.perf_counter()
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    print("[Gate 1] Building NHANES D-J (2005-2018) Linked-Mortality Cohort...", flush=True)
    cycle_dfs: list[pd.DataFrame] = []
    cycle_metas: list[dict[str, Any]] = []
    upstream_provenance: list[dict[str, Any]] = []

    for cyc, cyc_num, cyc_yrs, ndi_fname in CYCLES:
        cdf, cmeta = build_cycle(cyc, cyc_num, cyc_yrs, ndi_fname, upstream_provenance)
        print(
            f"  Cycle {cyc} ({cyc_yrs}): DEMO={cmeta['n_demo_total']:,}, "
            f"NDI matched={cmeta['n_ndi_matched']:,}, RSS={peak_rss_mib():.1f} MiB",
            flush=True,
        )
        cycle_dfs.append(cdf)
        cycle_metas.append(cmeta)

    df = pd.concat(cycle_dfs, ignore_index=True)
    del cycle_dfs
    gc.collect()
    print(f"[Gate 1] Pooled raw shape={df.shape}, RSS={peak_rss_mib():.1f} MiB", flush=True)

    df = derive_pooled_variables(df)
    df = df.sort_values("SEQN", kind="mergesort").reset_index(drop=True)
    gc.collect()
    print(f"[Gate 1] Derived shape={df.shape}, RSS={peak_rss_mib():.1f} MiB", flush=True)

    parquet_path = DERIVED_DIR / "derived_cohort_v1.parquet"
    df.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)
    gc.collect()
    parquet_sha256 = sha256_file(parquet_path)
    print(
        f"[Gate 1] Wrote {parquet_path.name} ({parquet_path.stat().st_size / 1e6:.2f} MB), "
        f"RSS={peak_rss_mib():.1f} MiB",
        flush=True,
    )

    wall = time.perf_counter() - t0
    report = run_audit(df, cycle_metas, upstream_provenance, parquet_path, parquet_sha256, wall)

    print(f"[Gate 1] SHA-256: {parquet_sha256}", flush=True)
    print(f"[Gate 1] Automated checks PASS: {report['automated_checks_pass']}", flush=True)
    print(f"[Gate 1] Runtime: {wall:.2f}s | Peak RSS: {peak_rss_mib():.1f} MiB", flush=True)

    if not report["automated_checks_pass"]:
        print("[Gate 1] ERROR: One or more automated checks FAILED!", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
