#!/usr/bin/env python3
"""Check whether fabG1 promoter variants explain INH resistance with no
katG/inhA variant.

The frozen mutation table used by the baselines contains katG and inhA but not
fabG1, while the inhA promoter is often annotated as fabG1 in CRyPTIC. This
script:

  1. takes HIGH-quality INH R isolates and flags those with no
     model-eligible katG/inhA variant in the frozen table;
  2. streams the raw CRyPTIC MUTATIONS table for fabG1 (and inhA promoter)
     rows in exactly those isolates;
  3. reports the unexplained share before and after the fabG1 check.

Usage:
  python3 scripts/check_fabg1.py
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
SPLITS = BASE / "splits" / "tb_v1"
RAW = BASE / "data" / "cryptic" / "MUTATIONS.csv.gz"
OUT = BASE / "analysis" / "results" / "fabg1_check.json"
# Near-universal lineage markers excluded by the pre-registration.
LINEAGE_MARKERS = {
    ("gyrA", "E21Q"), ("gyrA", "G668D"), ("gyrA", "S95T"),
    ("katG", "R463L"),
}


def main() -> int:
    c = pd.read_parquet(
        SPLITS / "s1_lineage_cohort.parquet",
        columns=["UNIQUEID", "s1_fold", "INH_BINARY_PHENOTYPE",
                 "INH_PHENOTYPE_QUALITY"],
    )
    c = c[c["INH_PHENOTYPE_QUALITY"].eq("HIGH")
          & c["INH_BINARY_PHENOTYPE"].isin(["R", "S"])
          & c["s1_fold"].isin(["L1", "L2", "L3", "L4"])]
    resistant = set(c.loc[c["INH_BINARY_PHENOTYPE"].eq("R"), "UNIQUEID"])

    m = pd.read_parquet(
        SPLITS / "s3_s4_cohort_mutations.parquet",
        columns=["UNIQUEID", "GENE", "MUTATION", "model_eligible"],
    )
    m = m[m["GENE"].isin(["katG", "inhA"]) & m["model_eligible"]]
    # Pre-registered definition: lineage markers do not count as resistance
    # variants (katG R463L alone explains nothing).
    m = m[[(g, mu) not in LINEAGE_MARKERS
           for g, mu in zip(m["GENE"], m["MUTATION"])]]
    with_variant = set(m["UNIQUEID"])
    unexplained = resistant - with_variant
    print(f"INH R isolates {len(resistant):,}; with katG/inhA variant "
          f"{len(resistant & with_variant):,}; unexplained {len(unexplained):,} "
          f"({len(unexplained)/len(resistant):.1%})")

    fabg1: set[str] = set()
    inhA_prom: set[str] = set()
    if unexplained and RAW.exists():
        with gzip.open(RAW, "rt") as f:
            for chunk in pd.read_csv(
                f, usecols=["UNIQUEID", "GENE", "MUTATION", "IN_PROMOTER"],
                chunksize=1_000_000, dtype=str, low_memory=False,
            ):
                sel = chunk[chunk["UNIQUEID"].isin(unexplained)]
                fabg1 |= set(sel.loc[sel["GENE"].eq("fabG1"), "UNIQUEID"])
                inhA_prom |= set(
                    sel.loc[sel["GENE"].eq("inhA")
                            & sel["IN_PROMOTER"].eq("True"), "UNIQUEID"]
                )
    explained = unexplained & (fabg1 | inhA_prom)
    out = {
        "inh_R_high_s1": len(resistant),
        "with_katG_inhA_variant": len(resistant & with_variant),
        "unexplained_before": len(unexplained),
        "unexplained_share_before": len(unexplained) / len(resistant),
        "unexplained_with_fabG1": len(unexplained & fabg1),
        "unexplained_with_inhA_promoter": len(unexplained & inhA_prom),
        "unexplained_with_either": len(explained),
        "unexplained_share_after": (len(unexplained) - len(explained))
        / len(resistant),
        "raw_mutations_present": RAW.exists(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
