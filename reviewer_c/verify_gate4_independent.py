#!/usr/bin/env python3
"""
Independent Gate 4 Audit Verification Script — Research Reviewer C.
Strictly READ-ONLY outside reviewer_c/.
"""
from __future__ import annotations

import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path(".")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    t0 = time.perf_counter()

    # 1. Upstream freeze integrity
    print("=== 1. UPSTREAM FREEZE INTEGRITY ===")
    proto = yaml.safe_load((ROOT / "specs/MULTIVERSE_PROTOCOL_v1.yaml").read_text())
    g1 = json.loads((ROOT / "outputs/gate1_data/DATA_FREEZE_MANIFEST.json").read_text())
    g2 = json.loads((ROOT / "engine/ENGINE_FREEZE_MANIFEST.json").read_text())
    g3 = json.loads((ROOT / "outputs/gate3_synthetic/GATE3_FREEZE_MANIFEST.json").read_text())
    p_sha = sha256(ROOT / "data/derived/derived_cohort_v1.parquet")
    e_sha = sha256(ROOT / "engine/cox_tsl.py")

    print("Gate 1 cohort SHA match (manifest & proto):", p_sha == g1["derived_cohort"]["sha256"], p_sha == proto["upstream_frozen_artifacts"]["gate1_cohort_sha256"])
    print("Gate 2 manifest:", json.dumps(g2, indent=2)[:600])
    print("Gate 2 engine SHA on disk:", e_sha)
    print("Gate 2 engine SHA matches proto:", e_sha == proto["upstream_frozen_artifacts"]["gate2_engine_sha256"])
    print("Gate 3 manifest summary:", {k: g3[k] for k in g3 if k not in ("test_details", "details", "cases")})

    # 2. Pilot Parquet Quantitative Audit
    print("\n=== 2. PILOT PARQUET QUANTITATIVE AUDIT (NUT_FIBE) ===")
    df = pd.read_parquet(ROOT / "outputs/gate4_pilot/pilot_NUT_FIBE_specs.parquet")
    print("Pilot shape:", df.shape, "| converged:", int(df["converged"].sum()), "| warnings:", int((df["warnings"] != "").sum()))
    print("Pilot specs per endpoint:", df["endpoint"].value_counts().to_dict())

    cont_wt = df[(df["axis2_exposure_spec"] != "quartile_q4_vs_q1") & (df["axis6_survey_mode"] == "weighted_tsl")]
    print("\n-- Weighted TSL Continuous per-SD by Endpoint x Adjustment Set --")
    g = cont_wt.groupby(["endpoint", "axis4_adj_set"]).agg(
        n=("hr", "count"),
        med_hr=("hr", "median"),
        p05_hr=("hr", lambda s: s.quantile(0.05)),
        p95_hr=("hr", lambda s: s.quantile(0.95)),
        med_se=("se", "median"),
        pct_sig=("p_value", lambda s: 100.0 * (s < 0.05).mean()),
        med_p=("p_value", "median"),
        min_ev=("n_events", "min"),
        max_ev=("n_events", "max"),
    ).round(4)
    print(g.to_string())

    print("\n-- Accident NCO (D-H) Weighted TSL Continuous by Recall x Adjustment Set --")
    nco = cont_wt[cont_wt["endpoint"] == "accident_nco_dh"]
    print(nco.groupby(["axis1_recall_or_sub", "axis4_adj_set"]).agg(
        med_hr=("hr", "median"),
        med_se=("se", "median"),
        pct_sig=("p_value", lambda s: 100.0 * (s < 0.05).mean()),
        min_ev=("n_events", "min"),
        max_ev=("n_events", "max"),
    ).round(4).to_string())

    print("\n-- Accident NCO (D-H) Weighted TSL Continuous by Sample Excl x M2/M3 --")
    print(nco[nco["axis4_adj_set"] != "M1_demographics"].groupby(["axis3_sample_excl", "axis4_adj_set"]).agg(
        med_hr=("hr", "median"),
        pct_sig=("p_value", lambda s: 100.0 * (s < 0.05).mean()),
        min_ev=("n_events", "min"),
    ).round(4).to_string())

    print("\n-- Weighted TSL vs Unweighted Naive (Continuous per-SD, M2+M3 only) --")
    m23 = df[(df["axis2_exposure_spec"] != "quartile_q4_vs_q1") & (df["axis4_adj_set"] != "M1_demographics")]
    print(m23.groupby(["endpoint", "axis6_survey_mode"]).agg(
        med_hr=("hr", "median"),
        med_se=("se", "median"),
        pct_sig=("p_value", lambda s: 100.0 * (s < 0.05).mean()),
    ).round(4).to_string())

    print("\n-- Heart vs CVD_DH comparison (Continuous per-SD, Weighted TSL, M2+M3) --")
    print(cont_wt[cont_wt["endpoint"].isin(["heart", "cvd_dh"]) & (cont_wt["axis4_adj_set"] != "M1_demographics")].groupby(["endpoint", "axis1_recall_or_sub", "axis4_adj_set"]).agg(
        med_hr=("hr", "median"),
        med_se=("se", "median"),
        pct_sig=("p_value", lambda s: 100.0 * (s < 0.05).mean()),
    ).round(4).to_string())

    # 3. Direct raw-data check on accidental deaths & Cycle J landmarking for SERUM_VITC / SERUM_25OHD
    print("\n=== 3. DIRECT RAW COHORT CHECKS (NCO & BIOMARKER EDGE CASES) ===")
    coh = pd.read_parquet(
        ROOT / "data/derived/derived_cohort_v1.parquet",
        columns=[
            "cycle", "is_mort_eligible_adult", "is_mec_examined", "is_pregnant",
            "has_dr1_reliable", "PERMTH_EXM", "event_accident_nco", "event_allcause", "event_heart",
            "DR1TFIBE", "DR1TKCAL", "RIDAGEYR", "smoking_status", "alcohol_3cat", "INDFMPIR",
            "SERUM_VITC_UMOL", "SERUM_25OHD_NMOL", "SERUM_VITE_UMOL", "SERUM_BCAR_UMOL",
        ],
    )
    dr1_dh = coh[
        coh["is_mort_eligible_adult"] & coh["has_dr1_reliable"] & (~coh["is_pregnant"])
        & (coh["PERMTH_EXM"] > 0) & (coh["DR1TKCAL"] > 0) & coh["cycle"].isin(["D", "E", "F", "G", "H"])
    ]
    print("-- D-H DR1 Accidental Deaths vs Others --")
    print(dr1_dh.groupby("event_accident_nco")[["DR1TFIBE", "DR1TKCAL", "RIDAGEYR", "INDFMPIR"]].agg(["count", "mean", "median"]).round(2).to_string())
    acc_ages = dr1_dh.loc[dr1_dh["event_accident_nco"] == 1, "RIDAGEYR"]
    print("Accidental death age quantiles:", acc_ages.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(1).to_dict())
    print("Accidental death smoking % (0=never,1=former,2=curr):", (dr1_dh.loc[dr1_dh["event_accident_nco"] == 1, "smoking_status"].value_counts(normalize=True) * 100).round(1).to_dict())
    print("Non-accidental smoking %:", (dr1_dh.loc[dr1_dh["event_accident_nco"] == 0, "smoking_status"].value_counts(normalize=True) * 100).round(1).to_dict())

    # CRITICAL CHECK: SERUM_VITC Cycle J under lag_24m_landmark (PERMTH_EXM > 24)!
    vc = coh[
        coh["is_mort_eligible_adult"] & coh["is_mec_examined"] & (~coh["is_pregnant"])
        & coh["SERUM_VITC_UMOL"].notna() & coh["cycle"].isin(["D", "J"])
    ]
    print("\n-- CRITICAL CHECK: SERUM_VITC Cycle D vs J under t>0 vs lag_24m (t>24) --")
    for cyc in ["D", "J"]:
        sub0 = vc[(vc["cycle"] == cyc) & (vc["PERMTH_EXM"] > 0)]
        sub24 = vc[(vc["cycle"] == cyc) & (vc["PERMTH_EXM"] > 24)]
        sub24_80 = sub24[sub24["RIDAGEYR"] < 80]
        ac0, ht0 = int(sub0["event_allcause"].sum()), int(sub0["event_heart"].sum())
        ac24, ht24 = int(sub24["event_allcause"].sum()), int(sub24["event_heart"].sum())
        ac80, ht80 = int(sub24_80["event_allcause"].sum()), int(sub24_80["event_heart"].sum())
        print(f"  Cycle {cyc}: t>0 (n={len(sub0)}, allcause={ac0}, heart={ht0}) | t>24 (n={len(sub24)}, allcause={ac24}, heart={ht24}) | t>24 & age<80 (n={len(sub24_80)}, allcause={ac80}, heart={ht80})")

    # Check ALL 7 cycles under lag_24m_landmark for Cycle J allcause & heart!
    dr1_j = coh[coh["is_mort_eligible_adult"] & coh["has_dr1_reliable"] & (~coh["is_pregnant"]) & (coh["cycle"] == "J")]
    sub24_j = dr1_j[dr1_j["PERMTH_EXM"] > 24]
    print(f"  Cycle J DR1 under t>24: n={len(sub24_j)}, allcause={int(sub24_j['event_allcause'].sum())}, heart={int(sub24_j['event_heart'].sum())}")

    # Check pilot NUT_FIBE lag_24m_landmark heart & allcause for any separation or huge SE!
    lag_df = df[(df["axis3_sample_excl"] == "lag_24m_landmark") & (df["endpoint"].isin(["allcause", "heart"]))]
    print("\n-- Pilot NUT_FIBE lag_24m_landmark max SE & HR range --")
    print(lag_df.groupby(["endpoint", "axis7_timescale_ties"]).agg(
        n=("hr", "count"), min_hr=("hr", "min"), max_hr=("hr", "max"), max_se=("se", "max"), any_warn=("warnings", lambda s: int((s != "").sum()))
    ).round(4).to_string())

    # Check variance decomposition comparison (all_specs vs continuous_per_sd_only)
    vd = pd.read_csv(ROOT / "outputs/gate4_pilot/pilot_variance_decomp.csv")
    print("\n=== 4. VARIANCE DECOMPOSITION: ALL_SPECS vs CONTINUOUS_PER_SD_ONLY ===")
    piv = vd.pivot_table(index="axis", columns=["endpoint", "subset"], values="variance_share_pct")
    print(piv.round(1).to_string())

    print(f"\nDone in {time.perf_counter() - t0:.2f}s | Peak RSS = {peak_rss_mib():.1f} MiB")


if __name__ == "__main__":
    main()
