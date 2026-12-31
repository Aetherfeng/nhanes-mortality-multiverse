#!/usr/bin/env python3
"""
Gate 1 Step 1: Download official CDC Public-Use Linked Mortality Files (2005-2018, Cycles D-J)
and official CDC Read-In Programs, recording full provenance metadata and SHA-256 hashes.

Strictly read-only with respect to any upstream cache; writes ONLY to:
  data/raw_ndi/
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_NDI_DIR = PROJECT_ROOT / "data" / "raw_ndi"
MANIFEST_PATH = RAW_NDI_DIR / "DATA_PROVENANCE_MANIFEST.json"

BASE_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"

CYCLES_D_TO_J = [
    ("D", "2005-2006", "NHANES_2005_2006_MORT_2019_PUBLIC.dat"),
    ("E", "2007-2008", "NHANES_2007_2008_MORT_2019_PUBLIC.dat"),
    ("F", "2009-2010", "NHANES_2009_2010_MORT_2019_PUBLIC.dat"),
    ("G", "2011-2012", "NHANES_2011_2012_MORT_2019_PUBLIC.dat"),
    ("H", "2013-2014", "NHANES_2013_2014_MORT_2019_PUBLIC.dat"),
    ("I", "2015-2016", "NHANES_2015_2016_MORT_2019_PUBLIC.dat"),
    ("J", "2017-2018", "NHANES_2017_2018_MORT_2019_PUBLIC.dat"),
]

REFERENCE_DOCS = [
    "R_ReadInProgramAllSurveys.R",
    "SAS_ReadInProgramAllSurveys.sas",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def download_file(url: str, dest: Path, session: requests.Session) -> dict[str, Any]:
    ts_utc = datetime.now(timezone.utc).isoformat()
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(resp.content)
    tmp_path.replace(dest)

    size_bytes = dest.stat().st_size
    if len(resp.content) != size_bytes:
        raise RuntimeError(f"Size mismatch for {dest}: expected {len(resp.content)}, got {size_bytes}")

    return {
        "filename": dest.name,
        "local_path": str(dest.relative_to(PROJECT_ROOT)),
        "source_url": url,
        "http_status": resp.status_code,
        "http_last_modified": resp.headers.get("Last-Modified"),
        "http_etag": resp.headers.get("ETag"),
        "http_content_length": resp.headers.get("Content-Length"),
        "downloaded_utc": ts_utc,
        "size_bytes": size_bytes,
        "line_count": count_lines(dest),
        "sha256": sha256_file(dest),
    }


def main() -> None:
    RAW_NDI_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "nhanes_mortality_multiverse_v1/gate1 (reproducible research)"})

    ndi_records: list[dict[str, Any]] = []
    for cycle_letter, cycle_years, fname in CYCLES_D_TO_J:
        url = BASE_URL + fname
        dest = RAW_NDI_DIR / fname
        print(f"[Gate 1] Downloading Cycle {cycle_letter} ({cycle_years}): {url}")
        rec = download_file(url, dest, session)
        rec["cycle"] = cycle_letter
        rec["cycle_years"] = cycle_years
        ndi_records.append(rec)
        print(
            f"  -> {rec['size_bytes']:,} bytes, {rec['line_count']:,} lines, "
            f"SHA-256={rec['sha256'][:16]}..."
        )

    doc_records: list[dict[str, Any]] = []
    for fname in REFERENCE_DOCS:
        url = BASE_URL + fname
        dest = RAW_NDI_DIR / fname
        print(f"[Gate 1] Downloading CDC reference spec: {url}")
        rec = download_file(url, dest, session)
        doc_records.append(rec)
        print(f"  -> {rec['size_bytes']:,} bytes, SHA-256={rec['sha256'][:16]}...")

    manifest = {
        "schema_version": "1.0.0",
        "gate": "gate1_data",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cdc_ndi_linkage_release": "2019 Public-Use Linked Mortality Files (follow-up through 2019-12-31)",
        "cycles_included": [c[0] for c in CYCLES_D_TO_J],
        "cycles_excluded_explicitly": {
            "P": "2017-March 2020 Pre-Pandemic cycle strictly excluded because CDC NDI 2019 linkage ends at 2017-2018 (Cycle J), preventing J+P overlap.",
            "L": "2021-2023 cycle strictly excluded (no NDI 2019 linkage).",
        },
        "runtime": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        },
        "ndi_files": ndi_records,
        "cdc_reference_readin_files": doc_records,
    }

    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Gate 1] Wrote provenance manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
