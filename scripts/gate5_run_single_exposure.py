#!/usr/bin/env python3
"""
Gate 5 Isolated Per-Exposure Worker (`scripts/gate5_run_single_exposure.py`).

Runs ONE pre-registered exposure from the locked `specs/MULTIVERSE_PROTOCOL_v1.yaml`
in an isolated single-threaded Python process, verifies Gate 1/2/4 frozen SHA-256 hashes,
and atomically checkpoints:
  - outputs/gate5_production/checkpoints/specs_<EXPOSURE_ID>.parquet
  - outputs/gate5_production/checkpoints/meta_<EXPOSURE_ID>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engine.multiverse_runner import peak_rss_mib, run_exposure_endpoint_multiverse

PROTOCOL_PATH = PROJECT_ROOT / "specs" / "MULTIVERSE_PROTOCOL_v1.yaml"
GATE4_FREEZE_PATH = PROJECT_ROOT / "outputs" / "gate4_pilot" / "GATE4_PROTOCOL_FREEZE_MANIFEST.json"
CKPT_DIR = PROJECT_ROOT / "outputs" / "gate5_production" / "checkpoints"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 5 isolated single-exposure multiverse worker")
    parser.add_argument("--exposure", required=True, help="Exposure ID from MULTIVERSE_PROTOCOL_v1.yaml")
    args = parser.parse_args()

    t0 = time.perf_counter()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # Strict cryptographic verification of Gate 1, Gate 2, and Gate 4 freezes
    proto = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
    assert proto["status"] == "FROZEN_LOCKED", f"Protocol status is {proto['status']}, expected FROZEN_LOCKED!"
    g4 = json.loads(GATE4_FREEZE_PATH.read_text(encoding="utf-8"))
    proto_sha = sha256_file(PROTOCOL_PATH)
    assert proto_sha == g4["locked_files"]["specs/MULTIVERSE_PROTOCOL_v1.yaml"], "Protocol modified after Gate 4 lock!"
    cohort_path = PROJECT_ROOT / proto["upstream_frozen_artifacts"]["gate1_cohort_parquet"]
    engine_path = PROJECT_ROOT / proto["upstream_frozen_artifacts"]["gate2_engine_py"]
    assert sha256_file(cohort_path) == proto["upstream_frozen_artifacts"]["gate1_cohort_sha256"], "Gate 1 cohort hash mismatch!"
    assert sha256_file(engine_path) == proto["upstream_frozen_artifacts"]["gate2_engine_sha256"], "Gate 2 engine hash mismatch!"

    exp_cfg = next((e for e in proto["exposures"] if e["id"] == args.exposure), None)
    if exp_cfg is None:
        raise ValueError(f"Exposure {args.exposure!r} not found in locked protocol!")
    ep_map = {ep["name"]: ep for ep in proto["endpoints"]}

    print(f"[Gate 5 Worker] Starting {args.exposure} ({exp_cfg['label']}) across {exp_cfg['endpoints']}...", flush=True)
    ep_dfs: list[pd.DataFrame] = []
    ep_timings: dict[str, dict] = {}
    for ep_name in exp_cfg["endpoints"]:
        ep_cfg = ep_map[ep_name]
        df_ep = run_exposure_endpoint_multiverse(cohort_path, exp_cfg, ep_cfg, proto["axes"])
        ep_dfs.append(df_ep)
        n_conv = int(df_ep["converged"].sum())
        n_tot = int(len(df_ep))
        n_warn = int((df_ep["warnings"] != "").sum())
        n_epv = int(df_ep["epv_lt_10"].sum())
        ep_timings[ep_name] = {
            "n_total": n_tot,
            "n_converged": n_conv,
            "n_non_converged": n_tot - n_conv,
            "n_with_warnings": n_warn,
            "n_epv_lt_10": n_epv,
            "elapsed_seconds": df_ep.attrs["elapsed_seconds"],
            "peak_rss_mib": df_ep.attrs["peak_rss_mib"],
        }
        print(
            f"  [{args.exposure}] {ep_name:16s}: {n_conv}/{n_tot} converged, "
            f"warn={n_warn}, EPV<10={n_epv}, {df_ep.attrs['elapsed_seconds']:.1f}s, "
            f"RSS={df_ep.attrs['peak_rss_mib']:.1f} MiB",
            flush=True,
        )

    out_df = pd.concat(ep_dfs, ignore_index=True)
    pq_path = CKPT_DIR / f"specs_{args.exposure}.parquet"
    tmp_pq = CKPT_DIR / f"specs_{args.exposure}.parquet.tmp"
    out_df.to_parquet(tmp_pq, engine="pyarrow", compression="snappy", index=False)
    tmp_pq.replace(pq_path)

    wall = time.perf_counter() - t0
    rss = peak_rss_mib()
    if rss >= 500.0:
        print(f"[Gate 5 Worker] WARNING: Peak RSS {rss:.1f} MiB >= 500 MiB!", file=sys.stderr, flush=True)

    meta = {
        "exposure": args.exposure,
        "label": exp_cfg["label"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": proto_sha,
        "gate1_cohort_sha256": proto["upstream_frozen_artifacts"]["gate1_cohort_sha256"],
        "gate2_engine_sha256": proto["upstream_frozen_artifacts"]["gate2_engine_sha256"],
        "parquet_path": str(pq_path.relative_to(PROJECT_ROOT)),
        "parquet_sha256": sha256_file(pq_path),
        "parquet_size_bytes": pq_path.stat().st_size,
        "n_specs_total": int(len(out_df)),
        "n_specs_converged": int(out_df["converged"].sum()),
        "n_specs_non_converged": int((~out_df["converged"]).sum()),
        "n_specs_with_warnings": int((out_df["warnings"] != "").sum()),
        "n_specs_epv_lt_10": int(out_df["epv_lt_10"].sum()),
        "endpoint_details": ep_timings,
        "runtime": {
            "wall_seconds": round(wall, 2),
            "peak_rss_mib": round(rss, 2),
            "python_version": sys.version,
            "platform": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        },
    }
    meta_path = CKPT_DIR / f"meta_{args.exposure}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[Gate 5 Worker] DONE {args.exposure}: {len(out_df):,} specs in {wall:.1f}s | "
        f"Peak RSS={rss:.1f} MiB | SHA={meta['parquet_sha256'][:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
