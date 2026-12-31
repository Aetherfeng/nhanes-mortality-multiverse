#!/usr/bin/env python3
"""
Independent Gate 1 Audit Verification Script — Research Reviewer C.
Strictly READ-ONLY outside reviewer_c/.
Single-threaded, column-projected, memory-safe (<250 MiB).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

PROJECT_ROOT = Path(".")
UPSTREAM_ROOT = Path(".")
RAW_NDI_DIR = PROJECT_ROOT / "data" / "raw_ndi"
DERIVED_PARQUET = PROJECT_ROOT / "data" / "derived" / "derived_cohort_v1.parquet"
OUT_GATE1 = PROJECT_ROOT / "outputs" / "gate1_data"
REVIEWER_DIR = PROJECT_ROOT / "reviewer_c"

CYCLES = [
    ("D", 4, "2005-2006", "NHANES_2005_2006_MORT_2019_PUBLIC.dat"),
    ("E", 5, "2007-2008", "NHANES_2007_2008_MORT_2019_PUBLIC.dat"),
    ("F", 6, "2009-2010", "NHANES_2009_2010_MORT_2019_PUBLIC.dat"),
    ("G", 7, "2011-2012", "NHANES_2011_2012_MORT_2019_PUBLIC.dat"),
    ("H", 8, "2013-2014", "NHANES_2013_2014_MORT_2019_PUBLIC.dat"),
    ("I", 9, "2015-2016", "NHANES_2015_2016_MORT_2019_PUBLIC.dat"),
    ("J", 10, "2017-2018", "NHANES_2017_2018_MORT_2019_PUBLIC.dat"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    t0 = time.perf_counter()
    results: dict = {}

    # =========================================================================
    # CHECK 1: Cryptographic & Provenance Integrity
    # =========================================================================
    print("=== CHECK 1: Cryptographic & Provenance Integrity ===", flush=True)
    prov = json.loads((RAW_NDI_DIR / "DATA_PROVENANCE_MANIFEST.json").read_text())
    freeze = json.loads((OUT_GATE1 / "DATA_FREEZE_MANIFEST.json").read_text())
    audit_rep = json.loads((OUT_GATE1 / "gate1_audit_report.json").read_text())

    parquet_sha_actual = sha256_file(DERIVED_PARQUET)
    parquet_size_actual = DERIVED_PARQUET.stat().st_size
    pf = pq.ParquetFile(DERIVED_PARQUET)
    n_rows_pq = pf.metadata.num_rows
    n_cols_pq = pf.metadata.num_columns
    all_pq_cols = pf.schema_arrow.names
    parquet_sha_ok = (
        parquet_sha_actual == freeze["derived_cohort"]["sha256"]
        and parquet_sha_actual == audit_rep["derived_parquet"]["sha256"]
        and parquet_size_actual == freeze["derived_cohort"]["size_bytes"]
        and n_rows_pq == freeze["derived_cohort"]["n_rows"]
        and n_cols_pq == freeze["derived_cohort"]["n_columns"]
    )
    print(f"derived_cohort_v1.parquet SHA-256/shape match: {parquet_sha_ok} ({n_rows_pq}x{n_cols_pq}, {parquet_sha_actual})")

    ndi_hash_checks = []
    for entry in prov["ndi_files"] + prov["cdc_reference_readin_files"]:
        p = PROJECT_ROOT / entry["local_path"]
        actual_sha = sha256_file(p)
        actual_size = p.stat().st_size
        with p.open("rb") as fh:
            actual_lines = sum(1 for _ in fh)
        ok = (actual_sha == entry["sha256"]) and (actual_size == entry["size_bytes"]) and (actual_lines == entry["line_count"])
        ndi_hash_checks.append({"file": entry["filename"], "ok": ok})
    print(f"All 7 NDI .dat + 2 CDC readin files hash/size/lines match: {all(x['ok'] for x in ndi_hash_checks)}")

    artifact_checks = [sha256_file(PROJECT_ROOT / info["path"]) == info["sha256"] for info in freeze["audit_artifacts"].values()]
    prov_manifest_ok = sha256_file(PROJECT_ROOT / freeze["raw_ndi_provenance_manifest"]["path"]) == freeze["raw_ndi_provenance_manifest"]["sha256"]
    builder_ok = sha256_file(PROJECT_ROOT / freeze["builder_script"]["path"]) == freeze["builder_script"]["sha256"]
    print(f"Audit artifacts SHA-256 match: {all(artifact_checks)} | prov_manifest: {prov_manifest_ok} | builder: {builder_ok}")

    upstream_hash_mismatches = 0
    for u in freeze["upstream_readonly_xpt_files"]:
        p = Path(u["path"])
        if not p.exists() or p.stat().st_size != u["size_bytes"] or sha256_file(p) != u["sha256"]:
            upstream_hash_mismatches += 1
    proj_start_ts = (PROJECT_ROOT / "PROJECT_CHARTER_AND_5GATES.md").stat().st_mtime - 600
    recent_upstream = []
    for root, dirs, files in os.walk(UPSTREAM_ROOT):
        if ".venv" in Path(root).parts:
            continue
        for fn in files:
            fp = Path(root) / fn
            try:
                if fp.stat().st_mtime > proj_start_ts:
                    recent_upstream.append(str(fp))
            except OSError:
                pass
    print(f"Upstream 130 XPT/SAS SHA-256 mismatches: {upstream_hash_mismatches} | Modified files in nhanes_replication_v1: {len(recent_upstream)}")

    results["check1_integrity"] = {
        "parquet_sha256_actual": parquet_sha_actual,
        "parquet_sha_ok": parquet_sha_ok,
        "n_rows": n_rows_pq,
        "n_cols": n_cols_pq,
        "ndi_files_all_ok": all(x["ok"] for x in ndi_hash_checks),
        "audit_artifacts_all_ok": all(artifact_checks) and prov_manifest_ok and builder_ok,
        "upstream_xpt_count": len(freeze["upstream_readonly_xpt_files"]),
        "upstream_hash_mismatches": upstream_hash_mismatches,
        "recent_upstream_modifications": recent_upstream,
    }

    # =========================================================================
    # CHECK 2: Official CDC Fixed-Width Parsing Verification & Spot-Check
    # =========================================================================
    print(f"\n=== CHECK 2: CDC Fixed-Width Parsing & Spot-Check (RSS={peak_rss_mib():.1f} MiB) ===", flush=True)
    ndi_cols = [
        "SEQN", "cycle", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING",
        "DIABETES_MCOD", "HYPERTEN_MCOD", "PERMTH_INT", "PERMTH_EXM",
        "is_mort_eligible_adult", "is_mec_examined", "has_dr1_reliable", "RIDAGEYR", "female", "WTMEC_7CYC",
    ]
    df_ndi = pd.read_parquet(DERIVED_PARQUET, columns=ndi_cols)

    nonblank_outside = 0
    raw_lines_by_seqn: dict[int, tuple[str, str]] = {}
    for cyc, _, _, fname in CYCLES:
        p = RAW_NDI_DIR / fname
        lengths = set()
        with p.open("r", encoding="ascii") as f:
            for raw in f:
                line = raw.rstrip("\r\n")
                lengths.add(len(line))
                if line[6:14].strip() or line[21:42].strip() or line[48:].strip():
                    nonblank_outside += 1
                seqn = int(line[0:6].strip())
                raw_lines_by_seqn[seqn] = (cyc, line)
        print(f"  {fname}: line lengths={sorted(lengths)}")
    print(f"  Non-blank chars outside NHANES byte slices: {nonblank_outside}")

    rng = random.Random(20261215)
    pool_dead_dh = df_ndi.loc[(df_ndi["MORTSTAT"] == 1) & df_ndi["cycle"].isin(["D", "E", "F", "G", "H"]), "SEQN"].tolist()
    pool_dead_ij = df_ndi.loc[(df_ndi["MORTSTAT"] == 1) & df_ndi["cycle"].isin(["I", "J"]), "SEQN"].tolist()
    pool_alive = df_ndi.loc[(df_ndi["MORTSTAT"] == 0), "SEQN"].tolist()
    pool_inelig2 = df_ndi.loc[(df_ndi["ELIGSTAT"] == 2), "SEQN"].tolist()
    pool_inelig3 = df_ndi.loc[(df_ndi["ELIGSTAT"] == 3), "SEQN"].tolist()
    pool_zero = df_ndi.loc[df_ndi["is_mort_eligible_adult"] & (df_ndi["PERMTH_EXM"] == 0), "SEQN"].tolist()

    spot_seqns = (
        rng.sample(pool_dead_dh, 8)
        + rng.sample(pool_dead_ij, 4)
        + rng.sample(pool_alive, 6)
        + rng.sample(pool_inelig2, 3)
        + rng.sample(pool_inelig3, 4)
        + pool_zero
    )
    sub_spot = df_ndi.loc[df_ndi["SEQN"].isin(spot_seqns)].set_index("SEQN")

    def _p(s: str):
        t = s.strip()
        return np.nan if (t == "" or t == ".") else float(int(t))

    spot_mismatches = 0
    spot_records = []
    for seqn in spot_seqns:
        cyc, line = raw_lines_by_seqn[seqn]
        line_pad = line.ljust(48)
        row = sub_spot.loc[seqn]
        expected = {
            "ELIGSTAT": _p(line_pad[14:15]),
            "MORTSTAT": _p(line_pad[15:16]),
            "UCOD_LEADING": _p(line_pad[16:19]),
            "DIABETES_MCOD": _p(line_pad[19:20]),
            "HYPERTEN_MCOD": _p(line_pad[20:21]),
            "PERMTH_INT": _p(line_pad[42:45]),
            "PERMTH_EXM": _p(line_pad[45:48]),
        }
        ok = True
        for k, v in expected.items():
            actual = row[k]
            if pd.isna(v) and pd.isna(actual):
                continue
            if pd.isna(v) != pd.isna(actual) or float(v) != float(actual):
                ok = False
        if not ok:
            spot_mismatches += 1
        spot_records.append({
            "SEQN": int(seqn), "cycle": cyc, "ok": ok,
            "ELIGSTAT": expected["ELIGSTAT"], "MORTSTAT": expected["MORTSTAT"],
            "UCOD": expected["UCOD_LEADING"], "PERMTH_EXM": expected["PERMTH_EXM"],
        })
    print(f"  Spot-checked {len(spot_seqns)} records (25 random + 8 zero-month): mismatches={spot_mismatches}")

    z_df = df_ndi.loc[df_ndi["is_mort_eligible_adult"] & (df_ndi["PERMTH_EXM"] == 0)]
    print("  All PERMTH_EXM == 0 eligible adult records:")
    print(z_df[["SEQN", "cycle", "RIDAGEYR", "female", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "PERMTH_INT", "PERMTH_EXM", "is_mec_examined", "has_dr1_reliable"]].to_string(index=False))

    # Also check if any eligible adult has MORTSTAT==1 and UCOD_LEADING missing, or PERMTH_EXM < 0
    dead_ucod_na_elig = int((df_ndi["is_mort_eligible_adult"] & (df_ndi["MORTSTAT"] == 1) & df_ndi["UCOD_LEADING"].isna()).sum())
    dead_ucod_na_all = int(((df_ndi["ELIGSTAT"] == 1) & (df_ndi["MORTSTAT"] == 1) & df_ndi["UCOD_LEADING"].isna()).sum())
    print(f"  Deceased with missing UCOD_LEADING: elig_adults={dead_ucod_na_elig}, all_elig_18plus={dead_ucod_na_all}")

    results["check2_ndi_parsing"] = {
        "n_raw_lines_parsed": len(raw_lines_by_seqn),
        "nonblank_outside_slices": nonblank_outside,
        "spot_check_total": len(spot_seqns),
        "spot_check_mismatches": spot_mismatches,
        "dead_ucod_na_elig_adults": dead_ucod_na_elig,
        "dead_ucod_na_all_elig": dead_ucod_na_all,
        "permth_exm_zero_records": z_df[["SEQN", "cycle", "RIDAGEYR", "female", "MORTSTAT", "UCOD_LEADING", "PERMTH_INT", "PERMTH_EXM", "is_mec_examined", "has_dr1_reliable"]].to_dict(orient="records"),
    }
    del df_ndi, raw_lines_by_seqn, sub_spot, z_df
    gc.collect()

    # =========================================================================
    # CHECK 3 & 4: Cycles, Weights, Design, UCOD Disclosure Avoidance & Events
    # =========================================================================
    print(f"\n=== CHECK 3 & 4: Weights, Design, UCOD & Events (RSS={peak_rss_mib():.1f} MiB) ===", flush=True)
    c34_cols = [
        "SEQN", "cycle", "SDDSRVYR", "SDMVSTRA", "SDMVPSU",
        "WTINT2YR", "WTMEC2YR", "WTDRD1", "WTDR2D",
        "WTINT_7CYC", "WTMEC_7CYC", "WTDRD1_7CYC", "WTDR2D_7CYC",
        "WTDRD1_6CYC_EJ", "WTDR2D_6CYC_EJ",
        "WTINT_5CYC_DH", "WTMEC_5CYC_DH", "WTDRD1_5CYC_DH", "WTDR2D_5CYC_DH",
        "WTMEC_2CYC_DJ", "is_ucod_full_cycle_dh",
        "is_adult_20plus", "is_pregnant", "is_mec_examined", "is_mort_eligible", "is_mort_eligible_adult",
        "has_dr1_reliable", "has_dr12_reliable", "has_permth_exm_pos", "is_permth_exm_zero",
        "MORTSTAT", "UCOD_LEADING", "PERMTH_EXM",
        "event_allcause", "event_heart", "event_cancer", "event_cvd", "event_cerebrovascular",
        "event_respiratory", "event_accident_nco", "event_alzheimers", "event_diabetes", "event_renal",
        "SERUM_25OHD_NMOL", "SERUM_VITC_UMOL", "SERUM_VITA_UMOL", "SERUM_VITE_UMOL", "SERUM_BCAR_UMOL", "SERUM_LYCO_UMOL",
        "INDFMPIR", "educ_3cat", "smoking_status", "alcohol_3cat", "pa_3cat", "BMXBMI", "hypertension", "diabetes", "hx_cvd", "hx_cancer",
    ]
    df = pd.read_parquet(DERIVED_PARQUET, columns=c34_cols)

    cycles_present = sorted(df["cycle"].unique().tolist())
    sddsrvyr_present = sorted(df["SDDSRVYR"].dropna().astype(int).unique().tolist())
    dup_seqn = int(df["SEQN"].duplicated().sum())
    print(f"  cycles={cycles_present}, SDDSRVYR={sddsrvyr_present}, dup_seqn={dup_seqn}")

    # Verify zero cross-cycle strata overlap
    strata_sum = sum(int(df.loc[df["cycle"] == c, "SDMVSTRA"].nunique()) for c in cycles_present)
    strata_tot = int(df["SDMVSTRA"].nunique())
    print(f"  SDMVSTRA unique total={strata_tot}, sum of per-cycle unique={strata_sum}, overlap={strata_sum - strata_tot}")

    is_ej = df["cycle"] != "D"
    is_dh = df["cycle"].isin(["D", "E", "F", "G", "H"])
    is_dj = df["cycle"].isin(["D", "J"])
    ij_mask = df["cycle"].isin(["I", "J"])

    wt_checks = {
        "WTINT_7CYC": bool(np.allclose(df["WTINT_7CYC"], df["WTINT2YR"] / 7.0, equal_nan=True)),
        "WTMEC_7CYC": bool(np.allclose(df["WTMEC_7CYC"], df["WTMEC2YR"] / 7.0, equal_nan=True)),
        "WTDRD1_7CYC": bool(np.allclose(df["WTDRD1_7CYC"], df["WTDRD1"] / 7.0, equal_nan=True)),
        "WTDR2D_7CYC": bool(np.allclose(df["WTDR2D_7CYC"], df["WTDR2D"] / 7.0, equal_nan=True)),
        "WTDRD1_6CYC_EJ": bool(np.allclose(df.loc[is_ej, "WTDRD1_6CYC_EJ"], df.loc[is_ej, "WTDRD1"] / 6.0, equal_nan=True) and df.loc[~is_ej, "WTDRD1_6CYC_EJ"].isna().all()),
        "WTDR2D_6CYC_EJ": bool(np.allclose(df.loc[is_ej, "WTDR2D_6CYC_EJ"], df.loc[is_ej, "WTDR2D"] / 6.0, equal_nan=True) and df.loc[~is_ej, "WTDR2D_6CYC_EJ"].isna().all()),
        "WTINT_5CYC_DH": bool(np.allclose(df.loc[is_dh, "WTINT_5CYC_DH"], df.loc[is_dh, "WTINT2YR"] / 5.0, equal_nan=True) and df.loc[~is_dh, "WTINT_5CYC_DH"].isna().all()),
        "WTMEC_5CYC_DH": bool(np.allclose(df.loc[is_dh, "WTMEC_5CYC_DH"], df.loc[is_dh, "WTMEC2YR"] / 5.0, equal_nan=True) and df.loc[~is_dh, "WTMEC_5CYC_DH"].isna().all()),
        "WTDRD1_5CYC_DH": bool(np.allclose(df.loc[is_dh, "WTDRD1_5CYC_DH"], df.loc[is_dh, "WTDRD1"] / 5.0, equal_nan=True) and df.loc[~is_dh, "WTDRD1_5CYC_DH"].isna().all()),
        "WTDR2D_5CYC_DH": bool(np.allclose(df.loc[is_dh, "WTDR2D_5CYC_DH"], df.loc[is_dh, "WTDR2D"] / 5.0, equal_nan=True) and df.loc[~is_dh, "WTDR2D_5CYC_DH"].isna().all()),
        "WTMEC_2CYC_DJ": bool(np.allclose(df.loc[is_dj, "WTMEC_2CYC_DJ"], df.loc[is_dj, "WTMEC2YR"] / 2.0, equal_nan=True) and df.loc[~is_dj, "WTMEC_2CYC_DJ"].isna().all()),
    }
    print(f"  All 11 weight scalings exact: {all(wt_checks.values())}")

    m_elig = df["is_mort_eligible_adult"]
    m_mec = m_elig & df["is_mec_examined"]
    m_dr1 = m_elig & df["has_dr1_reliable"]
    m_dr12 = m_elig & df["has_dr12_reliable"]
    m_np_pos = (~df["is_pregnant"]) & df["has_permth_exm_pos"]

    extra_subsets = [
        ("Full_DEMO_D_J", pd.Series(True, index=df.index), "WTINT_7CYC"),
        ("Elig_Adults_20plus_MEC", m_mec, "WTMEC_7CYC"),
        ("Elig_Adults_20plus_DR1", m_dr1, "WTDRD1_7CYC"),
        ("Elig_Adults_20plus_DR12", m_dr12, "WTDR2D_7CYC"),
        ("Elig_Adults_EJ_DR1_VitD", m_dr1 & is_ej, "WTDRD1_6CYC_EJ"),
        ("Elig_Adults_DR1_NonPreg_tpos", m_dr1 & m_np_pos, "WTDRD1_7CYC"),
        ("Elig_Adults_DH_DR1_NonPreg_tpos", m_dr1 & is_dh & m_np_pos, "WTDRD1_5CYC_DH"),
        ("Elig_Adults_DH_DR12_NonPreg_tpos", m_dr12 & is_dh & m_np_pos, "WTDR2D_5CYC_DH"),
        ("Elig_Adults_MEC_25OHD_NonPreg_tpos", m_mec & df["SERUM_25OHD_NMOL"].notna() & m_np_pos, "WTMEC_7CYC"),
        ("Elig_Adults_DJ_All5Antiox_NonPreg_tpos", m_mec & is_dj & df[["SERUM_VITC_UMOL", "SERUM_VITA_UMOL", "SERUM_VITE_UMOL", "SERUM_BCAR_UMOL", "SERUM_LYCO_UMOL"]].notna().all(axis=1) & m_np_pos, "WTMEC_2CYC_DJ"),
    ]
    extra_design = []
    for label, mask, wcol in extra_subsets:
        sub = df.loc[mask, ["SDMVSTRA", "SDMVPSU", wcol]]
        n_st = int(sub["SDMVSTRA"].nunique())
        psu_s = sub.groupby("SDMVSTRA")["SDMVPSU"].nunique()
        row = {
            "subset": label, "n": int(len(sub)), "strata": n_st,
            "psus": int(psu_s.sum()), "df": int(psu_s.sum() - n_st),
            "lonely": int((psu_s < 2).sum()), "wt_sum_M": round(float(sub[wcol].sum() / 1e6), 2),
            "wt_le0_or_na": int((sub[wcol].isna() | (sub[wcol] <= 0)).sum()),
        }
        extra_design.append(row)
        print("  ", row)

    # Check 4: Disclosure avoidance
    dh_only_eps = ["event_cvd", "event_cerebrovascular", "event_respiratory", "event_accident_nco", "event_alzheimers", "event_diabetes", "event_renal"]
    dj_eps = ["event_allcause", "event_heart", "event_cancer"]
    ij_all_nan = all(bool(df.loc[ij_mask, ep].isna().all()) for ep in dh_only_eps)
    dh_elig_no_nan = all(bool(df.loc[is_dh & df["is_mort_eligible"], ep].notna().all()) for ep in dh_only_eps)
    dj_elig_no_nan = all(bool(df.loc[df["is_mort_eligible"], ep].notna().all()) for ep in dj_eps)
    inelig_all_nan = all(bool(df.loc[~df["is_mort_eligible"], ep].isna().all()) for ep in dh_only_eps + dj_eps)
    ij_dead_ucods = sorted(df.loc[ij_mask & m_elig & (df["MORTSTAT"] == 1), "UCOD_LEADING"].dropna().astype(int).unique().tolist())
    dh_dead_ucods = sorted(df.loc[is_dh & m_elig & (df["MORTSTAT"] == 1), "UCOD_LEADING"].dropna().astype(int).unique().tolist())
    print(f"  I/J strictly NaN for D-H eps: {ij_all_nan} | D-H non-NaN: {dh_elig_no_nan} | D-J non-NaN: {dj_elig_no_nan} | Inelig NaN: {inelig_all_nan}")
    print(f"  Unique UCOD_LEADING deceased adults: I&J={ij_dead_ucods}, D-H={dh_dead_ucods}")

    # Event counts across subsets
    cov_complete = df[["INDFMPIR", "educ_3cat", "smoking_status", "alcohol_3cat", "pa_3cat", "BMXBMI", "hypertension", "diabetes", "hx_cvd", "hx_cancer"]].notna().all(axis=1)
    subsets_for_events = [
        ("Elig_Adults_All_DJ", m_elig),
        ("Elig_Adults_MEC_tpos_DJ", m_mec & df["has_permth_exm_pos"]),
        ("Elig_Adults_DR1_tpos_NonPreg_DJ", m_dr1 & m_np_pos),
        ("Elig_Adults_DR12_tpos_NonPreg_DJ", m_dr12 & m_np_pos),
        ("Elig_Adults_DR1_tpos_NonPreg_DH", m_dr1 & is_dh & m_np_pos),
        ("Elig_Adults_DR12_tpos_NonPreg_DH", m_dr12 & is_dh & m_np_pos),
        ("Elig_Adults_DR1_CompleteCov_DH", m_dr1 & is_dh & m_np_pos & cov_complete),
        ("Elig_Adults_DR12_CompleteCov_DH", m_dr12 & is_dh & m_np_pos & cov_complete),
        ("Elig_Adults_MEC_25OHD_NonPreg_tpos_DJ", m_mec & df["SERUM_25OHD_NMOL"].notna() & m_np_pos),
        ("Elig_Adults_MEC_25OHD_NonPreg_tpos_DH", m_mec & is_dh & df["SERUM_25OHD_NMOL"].notna() & m_np_pos),
        ("Elig_Adults_DJ_SerumVitC_NonPreg_tpos", m_mec & is_dj & df["SERUM_VITC_UMOL"].notna() & m_np_pos),
        ("Elig_Adults_D_only_SerumVitC_NonPreg_tpos", m_mec & (df["cycle"] == "D") & df["SERUM_VITC_UMOL"].notna() & m_np_pos),
        ("Elig_Adults_J_only_SerumVitC_NonPreg_tpos", m_mec & (df["cycle"] == "J") & df["SERUM_VITC_UMOL"].notna() & m_np_pos),
    ]
    event_tables = []
    for label, mask in subsets_for_events:
        sub = df.loc[mask]
        row = {
            "subset": label, "n": int(len(sub)),
            "allcause": int(sub["event_allcause"].sum()),
            "heart": int(sub["event_heart"].sum()),
            "cvd_dh": int(sub["event_cvd"].sum()) if sub["event_cvd"].notna().any() else None,
            "cancer": int(sub["event_cancer"].sum()),
            "accident_nco_dh": int(sub["event_accident_nco"].sum()) if sub["event_accident_nco"].notna().any() else None,
            "py_exm": round(float(sub["PERMTH_EXM"].sum() / 12.0), 1),
        }
        event_tables.append(row)
        print("  ", row)

    results["check3_weights_design"] = {
        "cycles_present": cycles_present,
        "sddsrvyr_present": sddsrvyr_present,
        "dup_seqn": dup_seqn,
        "strata_overlap": strata_sum - strata_tot,
        "weight_scaling_all_exact": all(wt_checks.values()),
        "extra_design_subsets": extra_design,
    }
    results["check4_ucod_events"] = {
        "ij_strictly_nan_all_dh_endpoints": ij_all_nan,
        "dh_elig_strictly_non_nan": dh_elig_no_nan,
        "dj_elig_strictly_non_nan": dj_elig_no_nan,
        "inelig_strictly_nan": inelig_all_nan,
        "ij_dead_ucods": ij_dead_ucods,
        "dh_dead_ucods": dh_dead_ucods,
        "event_counts_by_subset": event_tables,
    }
    del df
    gc.collect()

    # =========================================================================
    # CHECK 5: Variable Harmonization, DR1DRSTZ Leakage & Edge Cases
    # =========================================================================
    print(f"\n=== CHECK 5: Harmonization, Leakage & Biomarkers (RSS={peak_rss_mib():.1f} MiB) ===", flush=True)
    c5_cols = [
        "SEQN", "cycle", "RIAGENDR", "RIDAGEYR", "RIDEXPRG", "is_pregnant",
        "is_mort_eligible_adult", "is_mec_examined", "has_dr1_reliable", "has_dr12_reliable",
        "DR1DRSTZ", "DR2DRSTZ", "WTDRD1", "WTDR2D",
        "DR1TKCAL", "DR1TFIBE", "DR1TSFAT", "DR1TSODI", "DR1TOMEGA3M", "DR1TNAK_RATIO",
        "DR2TKCAL", "DR2TFIBE", "DR12M_KCAL", "DR12M_FIBE",
        "HEI2015_D1", "HEI2015_D12",
        "alcohol_3cat", "alcohol_drinks_per_day", "pa_3cat", "pa_met_min_wk", "sleep_hours",
        "smoking_status", "hypertension", "diabetes", "DIQ010", "DIQ050", "DIQ070", "LBXGH",
        "hx_cvd", "hx_cancer", "egfr_ckdepi2021", "uacr_mg_g",
        "SERUM_25OHD_NMOL", "SERUM_VITC_MGDL", "SERUM_VITC_UMOL", "SERUM_VITA_UMOL",
        "SERUM_VITE_UMOL", "SERUM_BCAR_UMOL", "SERUM_ACAR_UMOL", "SERUM_LYCO_UMOL",
        "SERUM_LUZ_UMOL", "SERUM_CRYP_UMOL",
    ]
    df5 = pd.read_parquet(DERIVED_PARQUET, columns=c5_cols)
    m_elig = df5["is_mort_eligible_adult"]
    m_mec = m_elig & df5["is_mec_examined"]
    m_dr1 = m_elig & df5["has_dr1_reliable"]
    m_dr12 = m_elig & df5["has_dr12_reliable"]

    # 5a. DR1DRSTZ / DR2DRSTZ Leakage Check!
    dr1_leak_all = int(((~df5["has_dr1_reliable"]) & df5["DR1TKCAL"].notna()).sum())
    dr1_leak_elig = int((m_elig & (~df5["has_dr1_reliable"]) & df5["DR1TKCAL"].notna()).sum())
    dr1_leak_fibe_elig = int((m_elig & (~df5["has_dr1_reliable"]) & df5["DR1TFIBE"].notna()).sum())
    dr1_drstz_elig = df5.loc[m_elig & df5["DR1TKCAL"].notna(), "DR1DRSTZ"].value_counts(dropna=False).to_dict()
    dr1_drstz_all = df5.loc[df5["DR1TKCAL"].notna(), "DR1DRSTZ"].value_counts(dropna=False).to_dict()
    dr1_wt0_elig = int((m_elig & (df5["DR1DRSTZ"] == 1) & ((df5["WTDRD1"].isna()) | (df5["WTDRD1"] <= 0)) & df5["DR1TKCAL"].notna()).sum())
    dr2_leak_elig = int((m_elig & (df5["DR2DRSTZ"] != 1) & df5["DR2TKCAL"].notna()).sum())
    dr2_wt0_elig = int((m_elig & (df5["DR1DRSTZ"] == 1) & (df5["DR2DRSTZ"] == 1) & ((df5["WTDR2D"].isna()) | (df5["WTDR2D"] <= 0))).sum())
    dr1_kcal0_elig = int((m_dr1 & (df5["DR1TKCAL"] == 0)).sum())
    dr1_kcal0_all = int((df5["has_dr1_reliable"] & (df5["DR1TKCAL"] == 0)).sum())
    dr2_kcal0_elig = int((m_dr12 & (df5["DR2TKCAL"] == 0)).sum())
    print(f"  DR1TKCAL non-null when ~has_dr1_reliable: all_ages={dr1_leak_all}, elig_adults={dr1_leak_elig} (DR1TFIBE={dr1_leak_fibe_elig})")
    print(f"  DR1DRSTZ counts for non-null DR1TKCAL: all_ages={dr1_drstz_all}, elig_adults={dr1_drstz_elig}")
    print(f"  DR1DRSTZ==1 but WTDRD1<=0/NaN (elig adults): {dr1_wt0_elig}")
    print(f"  DR2TKCAL non-null when DR2DRSTZ!=1 (elig adults): {dr2_leak_elig} | DR1&2==1 but WTDR2D<=0/NaN: {dr2_wt0_elig}")
    print(f"  DR1TKCAL==0 among has_dr1_reliable: elig_adults={dr1_kcal0_elig}, all_ages={dr1_kcal0_all} | DR2TKCAL==0 in dr12: {dr2_kcal0_elig}")

    # Inspect rows where m_dr1 is True but HEI2015_D1 is NaN
    hei_miss = df5.loc[m_dr1 & df5["HEI2015_D1"].isna(), ["SEQN", "cycle", "RIDAGEYR", "DR1DRSTZ", "DR1TKCAL", "DR1TFIBE", "DR1TSFAT", "DR1TSODI", "WTDRD1"]]
    print(f"  HEI2015_D1 NaN among m_dr1: n={len(hei_miss)}")
    if len(hei_miss):
        print(hei_miss.to_string(index=False))

    hei1_s = df5.loc[m_dr1, "HEI2015_D1"]
    hei12_s = df5.loc[m_dr12, "HEI2015_D12"]
    print(f"  HEI2015_D1: min={hei1_s.min():.3f}, max={hei1_s.max():.3f}, mean={hei1_s.mean():.2f}, sd={hei1_s.std():.2f}")
    print(f"  HEI2015_D12: min={hei12_s.min():.3f}, max={hei12_s.max():.3f}, mean={hei12_s.mean():.2f}, sd={hei12_s.std():.2f}")
    print("  HEI2015_D1 by cycle:\n", df5.loc[m_dr1].groupby("cycle")["HEI2015_D1"].agg(["count", "mean", "std", "min", "max"]).round(2).to_string())

    # 5b. Cross-cycle covariate distributions (Elig MEC Adults)
    mec = df5.loc[m_mec]
    print("\n  -- RIDAGEYR by cycle --")
    print(mec.groupby("cycle")["RIDAGEYR"].agg(n="count", mean="mean", max="max", pct_ge80=lambda s: 100*(s>=80).mean(), pct_gt80=lambda s: 100*(s>80).mean()).round(2).to_string())

    print("\n  -- alcohol_3cat % by cycle (-1=NaN) --")
    print((pd.crosstab(mec["cycle"], mec["alcohol_3cat"].fillna(-1), normalize="index") * 100).round(2).to_string())

    print("\n  -- pa_3cat % by cycle (-1=NaN) --")
    print((pd.crosstab(mec["cycle"], mec["pa_3cat"].fillna(-1), normalize="index") * 100).round(2).to_string())

    print("\n  -- sleep_hours by cycle --")
    print(mec.groupby("cycle")["sleep_hours"].agg(["count", "mean", "std", "min", "median", "max"]).round(2).to_string())

    print("\n  -- smoking_status % by cycle (-1=NaN) --")
    print((pd.crosstab(mec["cycle"], mec["smoking_status"].fillna(-1), normalize="index") * 100).round(2).to_string())

    print("\n  -- Clinical conditions prevalence (%) by cycle --")
    print(mec.groupby("cycle")[["hypertension", "diabetes", "hx_cvd", "hx_cancer", "is_pregnant"]].mean().mul(100).round(2).to_string())

    print("\n  -- eGFR CKD-EPI 2021 by cycle --")
    print(mec.groupby("cycle")["egfr_ckdepi2021"].agg(["count", "mean", "std", "min", "median", "max"]).round(2).to_string())

    print("\n  -- SERUM_25OHD_NMOL by cycle --")
    print(mec.groupby("cycle")["SERUM_25OHD_NMOL"].agg(["count", "mean", "std", "min", "median", "max"]).round(2).to_string())

    print("\n  -- Cycle D vs J Serum Antioxidants (Elig MEC Adults) --")
    antiox_cols = [
        "SERUM_VITC_UMOL", "SERUM_VITC_MGDL", "SERUM_VITA_UMOL", "SERUM_VITE_UMOL",
        "SERUM_BCAR_UMOL", "SERUM_ACAR_UMOL", "SERUM_LYCO_UMOL", "SERUM_LUZ_UMOL", "SERUM_CRYP_UMOL",
    ]
    dj_mec = mec.loc[mec["cycle"].isin(["D", "J"])]
    antiox_stats = []
    for col in antiox_cols:
        for cyc in ["D", "J"]:
            s = dj_mec.loc[dj_mec["cycle"] == cyc, col].dropna()
            antiox_stats.append({
                "biomarker": col, "cycle": cyc, "n": int(len(s)),
                "min": round(float(s.min()), 4) if len(s) else None,
                "p5": round(float(s.quantile(0.05)), 4) if len(s) else None,
                "median": round(float(s.median()), 4) if len(s) else None,
                "mean": round(float(s.mean()), 4) if len(s) else None,
                "p95": round(float(s.quantile(0.95)), 4) if len(s) else None,
                "max": round(float(s.max()), 4) if len(s) else None,
            })
    print(pd.DataFrame(antiox_stats).to_string(index=False))

    s_vc = dj_mec[["SERUM_VITC_MGDL", "SERUM_VITC_UMOL"]].dropna()
    vc_ratio = (s_vc["SERUM_VITC_UMOL"] / s_vc["SERUM_VITC_MGDL"].replace(0, np.nan)).dropna()
    print(f"  Serum Vit C umol/mgdL ratio: min={vc_ratio.min():.3f}, median={vc_ratio.median():.3f}, max={vc_ratio.max():.3f}")

    # is_pregnant check
    preg = df5.loc[df5["is_pregnant"]]
    print(f"  is_pregnant: total={len(preg)}, male={int((preg['RIAGENDR']==1).sum())}, age=[{preg['RIDAGEYR'].min()},{preg['RIDAGEYR'].max()}], adults={int((preg['RIDAGEYR']>=20).sum())}")
    print("  is_pregnant adults by cycle:", df5.loc[m_elig & df5["is_pregnant"]].groupby("cycle")["SEQN"].count().to_dict())

    # 5c. Check upstream XPT/SAS column availability, metadata labels & DIQ070 vs DID070
    print(f"\n  Checking upstream XPT/SAS column availability & metadata (RSS={peak_rss_mib():.1f} MiB)...", flush=True)
    XPT_DIR = UPSTREAM_ROOT / "data" / "nhanes_xpt"
    SUPP_DIR = UPSTREAM_ROOT / "data" / "nhanes_xpt_supp"
    FPED_DIR = UPSTREAM_ROOT / "data" / "usda_fped"
    missing_upstream_cols = []
    for cyc, _, _, _ in CYCLES:
        checks_files = [
            ("DEMO", XPT_DIR / f"{cyc}_DEMO_{cyc}.xpt", ["SEQN", "SDDSRVYR", "RIDSTATR", "RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "DMDMARTL", "INDFMPIR", "RIDEXPRG", "WTINT2YR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]),
            ("BMX", XPT_DIR / f"{cyc}_BMX_{cyc}.xpt", ["SEQN", "BMXBMI", "BMXWAIST"]),
            ("BPX", XPT_DIR / f"{cyc}_BPX_{cyc}.xpt", ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]),
            ("BPQ", XPT_DIR / f"{cyc}_BPQ_{cyc}.xpt", ["SEQN", "BPQ020", "BPQ050A"]),
            ("DIQ", XPT_DIR / f"{cyc}_DIQ_{cyc}.xpt", ["SEQN", "DIQ010", "DIQ050", "DIQ070"]),
            ("GHB", XPT_DIR / f"{cyc}_GHB_{cyc}.xpt", ["SEQN", "LBXGH"]),
            ("BIOPRO", XPT_DIR / f"{cyc}_BIOPRO_{cyc}.xpt", ["SEQN", "LBXSCR", "LBXSCH", "LBXSGL", "LBXSUA", "LBXSAL"]),
            ("ALB_CR", XPT_DIR / f"{cyc}_ALB_CR_{cyc}.xpt", ["SEQN", "URXUMA", "URXUCR"]),
            ("SMQ", XPT_DIR / f"{cyc}_SMQ_{cyc}.xpt", ["SEQN", "SMQ020", "SMQ040"]),
            ("MCQ", XPT_DIR / f"{cyc}_MCQ_{cyc}.xpt", ["SEQN", "MCQ010", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F", "MCQ160L", "MCQ220"]),
            ("SLQ", XPT_DIR / f"{cyc}_SLQ_{cyc}.xpt", ["SEQN", "SLD010H" if cyc in {"D", "E", "F", "G", "H"} else "SLD012"]),
            ("ALQ", XPT_DIR / f"{cyc}_ALQ_{cyc}.xpt", ["SEQN", "ALQ111", "ALQ121", "ALQ130"] if cyc == "J" else ["SEQN", "ALQ101", "ALQ110", "ALQ120Q", "ALQ120U", "ALQ130"]),
            ("PAQ", XPT_DIR / f"{cyc}_PAQ_{cyc}.xpt", ["SEQN", "PAD200", "PAD320"] if cyc == "D" else ["SEQN", "PAQ605", "PAQ610", "PAD615", "PAQ620", "PAQ625", "PAD630", "PAQ635", "PAQ640", "PAD645", "PAQ650", "PAQ655", "PAD660", "PAQ665", "PAQ670", "PAD675"]),
            ("VID", SUPP_DIR / f"{cyc}_VID_{cyc}.xpt", ["SEQN", "LBDVIDMS" if cyc == "D" else "LBXVIDMS"]),
        ]
        if cyc in {"D", "J"}:
            checks_files.append(("VIC", SUPP_DIR / f"{cyc}_VIC_{cyc}.xpt", ["SEQN", "LBXVIC", "LBDVICSI"]))
            checks_files.append(("VITAEC", SUPP_DIR / f"{cyc}_VITAEC_{cyc}.xpt", ["SEQN", "LBDVIASI", "LBDVIESI", "LBDBECSI", "LBDALCSI", "LBDLYCSI", "LBDLUZSI", "LBDCRYSI"]))
        for role, path, cols in checks_files:
            _, meta = pyreadstat.read_xport(str(path), metadataonly=True, encoding="latin1")
            miss = [c for c in cols if c not in meta.column_names]
            if miss:
                hints = [c for c in meta.column_names if any(m[-3:] in c for m in miss)]
                missing_upstream_cols.append({"cycle": cyc, "role": role, "missing": miss, "hints": hints})
                print(f"    WARNING: Cycle {cyc} {role} missing {miss} (hints: {hints})")
        fped_suffixes = ["F_TOTAL", "F_CITMLB", "F_OTHER", "V_TOTAL", "V_DRKGR", "V_LEGUMES", "G_WHOLE", "G_REFINED", "D_TOTAL", "PF_TOTAL", "PF_LEGUMES", "PF_SEAFD_HI", "PF_SEAFD_LOW", "PF_NUTSDS", "PF_SOY", "ADD_SUGARS"]
        for day in [1, 2]:
            fp = FPED_DIR / f"fped_dr{day}tot_{cyc}.sas7bdat"
            _, meta = pyreadstat.read_sas7bdat(str(fp), metadataonly=True, encoding="latin1")
            req = ["SEQN"] + [f"DR{day}T_{s}" for s in fped_suffixes]
            miss = [c for c in req if c not in meta.column_names]
            if miss:
                missing_upstream_cols.append({"cycle": cyc, "role": f"FPED_DR{day}", "missing": miss, "hints": []})
                print(f"    WARNING: Cycle {cyc} FPED_DR{day} missing {miss}")
    print(f"  Total missing upstream column warnings: {len(missing_upstream_cols)}")

    print("\n  Serum Biomarker XPT column labels:")
    serum_labels = {}
    for cyc in ["D", "E", "F", "G", "H", "I", "J"]:
        vid_col = "LBDVIDMS" if cyc == "D" else "LBXVIDMS"
        _, meta = pyreadstat.read_xport(str(SUPP_DIR / f"{cyc}_VID_{cyc}.xpt"), metadataonly=True, encoding="latin1")
        serum_labels[f"VID_{cyc}_{vid_col}"] = meta.column_names_to_labels.get(vid_col, "MISSING")
        print(f"    VID {cyc} {vid_col}: {serum_labels[f'VID_{cyc}_{vid_col}']}")
    for cyc in ["D", "J"]:
        for role, cols in [
            ("VIC", ["LBXVIC", "LBDVICSI"]),
            ("VITAEC", ["LBDVIASI", "LBDVIESI", "LBDBECSI", "LBDALCSI", "LBDLYCSI", "LBDLUZSI", "LBDCRYSI"]),
        ]:
            _, meta = pyreadstat.read_xport(str(SUPP_DIR / f"{cyc}_{role}_{cyc}.xpt"), metadataonly=True, encoding="latin1")
            for c in cols:
                serum_labels[f"{role}_{cyc}_{c}"] = meta.column_names_to_labels.get(c, "MISSING")
                print(f"    {role} {cyc} {c}: {serum_labels[f'{role}_{cyc}_{c}']}")

    # DIQ070 vs DID070 impact check
    print("\n  Checking DIQ070 vs DID070 across Cycles D-J:")
    diq_audit = []
    for cyc, _, _, _ in CYCLES:
        diq_p = XPT_DIR / f"{cyc}_DIQ_{cyc}.xpt"
        _, meta = pyreadstat.read_xport(str(diq_p), metadataonly=True, encoding="latin1")
        pill_col = "DIQ070" if "DIQ070" in meta.column_names else ("DID070" if "DID070" in meta.column_names else None)
        missed = 0
        n_yes = 0
        if pill_col:
            d_sub, _ = pyreadstat.read_xport(str(diq_p), usecols=["SEQN", pill_col], encoding="latin1")
            d_sub["SEQN"] = d_sub["SEQN"].astype("int64")
            m_c = df5.loc[m_mec & (df5["cycle"] == cyc), ["SEQN", "DIQ010", "DIQ050", "LBXGH", "diabetes"]].merge(d_sub, on="SEQN", how="left")
            n_yes = int((m_c[pill_col] == 1.0).sum())
            missed = int(((m_c[pill_col] == 1.0) & (m_c["diabetes"] == 0.0)).sum())
        diq_audit.append({"cycle": cyc, "pill_col": pill_col, "n_pills_yes_mec": n_yes, "misclassified_as_nondiabetic": missed})
        print(f"    Cycle {cyc}: pill_col={pill_col}, pills_yes={n_yes}, misclassified_as_nondiabetic={missed}")

    # FPED legume independence check (Cycle D and Cycle J)
    for cyc in ["D", "J"]:
        f_d1, _ = pyreadstat.read_sas7bdat(
            str(FPED_DIR / f"fped_dr1tot_{cyc}.sas7bdat"),
            usecols=["SEQN", "DR1T_V_TOTAL", "DR1T_V_DRKGR", "DR1T_V_REDOR_TOTAL", "DR1T_V_STARCHY_TOTAL", "DR1T_V_OTHER", "DR1T_V_LEGUMES", "DR1T_PF_TOTAL", "DR1T_PF_MPS_TOTAL", "DR1T_PF_EGGS", "DR1T_PF_SOY", "DR1T_PF_NUTSDS", "DR1T_PF_LEGUMES", "DR1T_F_TOTAL", "DR1T_F_CITMLB", "DR1T_F_OTHER", "DR1T_F_JUICE"],
            encoding="latin1",
        )
        v_diff = float((f_d1["DR1T_V_TOTAL"] - (f_d1["DR1T_V_DRKGR"] + f_d1["DR1T_V_REDOR_TOTAL"] + f_d1["DR1T_V_STARCHY_TOTAL"] + f_d1["DR1T_V_OTHER"])).abs().max())
        pf_diff = float((f_d1["DR1T_PF_TOTAL"] - (f_d1["DR1T_PF_MPS_TOTAL"] + f_d1["DR1T_PF_EGGS"] + f_d1["DR1T_PF_SOY"] + f_d1["DR1T_PF_NUTSDS"])).abs().max())
        f_diff = float((f_d1["DR1T_F_TOTAL"] - (f_d1["DR1T_F_CITMLB"] + f_d1["DR1T_F_OTHER"] + f_d1["DR1T_F_JUICE"])).abs().max())
        print(f"  FPED identity check Cycle {cyc}: max|V_diff|={v_diff:.5f}, max|PF_diff|={pf_diff:.5f}, max|F_diff|={f_diff:.5f}")

    results["check5_harmonization"] = {
        "dr1_leak_all_ages": dr1_leak_all,
        "dr1_leak_elig_adults": dr1_leak_elig,
        "dr1_drstz_elig_nonnull_kcal": {str(k): int(v) for k, v in dr1_drstz_elig.items()},
        "dr1_drstz_all_nonnull_kcal": {str(k): int(v) for k, v in dr1_drstz_all.items()},
        "dr1_wt0_elig": dr1_wt0_elig,
        "dr2_leak_elig_adults": dr2_leak_elig,
        "dr2_wt0_elig": dr2_wt0_elig,
        "dr1_kcal_zero_elig_adults": dr1_kcal0_elig,
        "hei2015_d1_missing_in_dr1": int(len(hei_miss)),
        "hei2015_d1_range": [float(hei1_s.min()), float(hei1_s.max())],
        "hei2015_d12_range": [float(hei12_s.min()), float(hei12_s.max())],
        "missing_upstream_cols": missing_upstream_cols,
        "diq_pill_audit": diq_audit,
        "serum_labels": serum_labels,
        "antiox_stats": antiox_stats,
    }
    results["runtime"] = {"wall_seconds": round(time.perf_counter() - t0, 2), "peak_rss_mib": round(peak_rss_mib(), 2)}

    out_json = REVIEWER_DIR / "gate1_independent_verification.json"
    out_json.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nDone in {results['runtime']['wall_seconds']}s | Peak RSS = {results['runtime']['peak_rss_mib']} MiB")


if __name__ == "__main__":
    main()
