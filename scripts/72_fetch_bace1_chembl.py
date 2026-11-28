#!/usr/bin/env python3
"""Fetch human BACE1 (beta-secretase 1) bioactivity data from ChEMBL.

Target: CHEMBL4822 (Beta-secretase 1, Homo sapiens, single protein).
Source: ChEMBL REST API (https://www.ebi.ac.uk/chembl/api/data).

Keeps every activity page for the target. Fields are a fixed subset so the
table stays small: compound, standard type/value/units, relation, assay,
document, and the molecule's canonical SMILES (fetched in bulk afterwards).

Outputs (default data/bace1/):
  chembl_bace1_activities.csv   one row per activity
  fetch_manifest.json           total count, type counts, sha256

Usage:
  python3 scripts/72_fetch_bace1_chembl.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
API = "https://www.ebi.ac.uk/chembl/api/data"
TARGET = "CHEMBL4822"  # BACE1
FIELDS = [
    "activity_id", "molecule_chembl_id", "assay_chembl_id",
    "document_chembl_id", "standard_type", "standard_relation",
    "standard_value", "standard_units", "pchembl_value", "assay_type",
    "target_organism", "bao_endpoint",
]


def get(url: str) -> dict:
    req = urllib.request.Request(
        url, headers={"User-Agent": "tb-resistance-discovery/1.0"}
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BASE / "data" / "bace1")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    url = (
        f"{API}/activity.json?target_chembl_id={TARGET}"
        f"&only={','.join(FIELDS)}&limit=1000"
    )
    total = None
    page = 0
    while url:
        d = get(url)
        if total is None:
            total = d["page_meta"]["total_count"]
        rows.extend(d["activities"])
        page += 1
        print(f"  page {page}: {len(rows):,}/{total:,}", flush=True)
        nxt = d["page_meta"].get("next") or ""
        if nxt.startswith("/"):
            nxt = "https://www.ebi.ac.uk" + nxt
        url = nxt.replace("http:", "https:") if nxt else ""
        time.sleep(0.1)

    df = pd.DataFrame(rows)
    out_csv = args.out / "chembl_bace1_activities.csv"
    df.to_csv(out_csv, index=False)
    types = Counter(df["standard_type"].fillna("none"))
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "ChEMBL REST API",
        "endpoint": f"{API}/activity.json",
        "target_chembl_id": TARGET,
        "target_name": "Beta-secretase 1 (BACE1)",
        "organism": "Homo sapiens",
        "fields": FIELDS,
        "rows": int(len(df)),
        "molecules": int(df["molecule_chembl_id"].nunique()),
        "assays": int(df["assay_chembl_id"].nunique()),
        "standard_type_counts": dict(types.most_common()),
        "output": str(out_csv.relative_to(BASE)),
        "sha256": sha256_file(out_csv),
    }
    (args.out / "fetch_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out_csv} ({len(df):,} rows, "
          f"{manifest['molecules']:,} molecules)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
