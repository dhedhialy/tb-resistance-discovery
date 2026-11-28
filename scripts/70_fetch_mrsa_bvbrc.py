#!/usr/bin/env python3
"""Fetch the MRSA (Staphylococcus aureus) AMR phenotype table from BV-BRC.

Source: BV-BRC data API (https://www.bv-brc.org/api/genome_amr), taxon 1280,
laboratory-measured phenotypes only (evidence == "Laboratory Method").
Computational-method rows are excluded because they are model predictions,
not measurements.

The API silently caps a response at 25,000 rows and its offset/start/rq
paging is unreliable, so this script queries one antibiotic at a time (each
subset is far below the cap) and concatenates the results.

Outputs (default data/mrsa/):
  bvbrc_saureus_amr_lab.csv   one row per genome x antibiotic measurement
  per_drug_counts.csv        rows and genomes per antibiotic
  fetch_manifest.json        endpoint, per-drug counts, sha256

Usage:
  python3 scripts/70_fetch_mrsa_bvbrc.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
API = "https://www.bv-brc.org/api/genome_amr/"
TAXON = 1280  # Staphylococcus aureus
API_CAP = 25000

# Clinically relevant S. aureus antibiotics; each is queried separately.
ANTIBIOTICS = [
    "oxacillin", "methicillin", "cefoxitin", "penicillin", "ampicillin",
    "amoxicillin/clavulanic acid", "vancomycin", "teicoplanin",
    "daptomycin", "linezolid", "ciprofloxacin", "levofloxacin",
    "moxifloxacin", "erythromycin", "azithromycin", "clindamycin",
    "tetracycline", "doxycycline", "minocycline", "gentamicin", "tobramycin",
    "amikacin", "trimethoprim/sulfamethoxazole", "fusidic acid",
    "rifampin", "chloramphenicol", "mupirocin", "quinupristin/dalfopristin",
    "tigecycline", "telavancin", "ceftaroline", "dalbavancin",
]


def query(antibiotic: str) -> list[dict]:
    q = (
        f"eq(taxon_id,{TAXON})"
        f"&eq(evidence,%22Laboratory%20Method%22)"
        f"&eq(antibiotic,{urllib.parse.quote(antibiotic, safe='')})"
        f"&limit({API_CAP})&http_accept=application/json"
    )
    req = urllib.request.Request(
        f"{API}?{q}", headers={"User-Agent": "tb-resistance-discovery/1.0"}
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        rows = json.loads(resp.read())
    return rows if isinstance(rows, list) else []


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BASE / "data" / "mrsa")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frames, counts, truncated = [], {}, []
    for ab in ANTIBIOTICS:
        rows = query(ab)
        if not rows:
            counts[ab] = {"rows": 0, "genomes": 0}
            continue
        if len(rows) >= API_CAP:
            truncated.append(ab)
        df = pd.DataFrame(rows)
        for col in df.columns:
            if df[col].map(lambda v: isinstance(v, (list, dict))).any():
                df[col] = df[col].map(
                    lambda v: ";".join(map(str, v)) if isinstance(v, list)
                    else json.dumps(v) if isinstance(v, dict) else v
                )
        df["queried_antibiotic"] = ab
        frames.append(df)
        counts[ab] = {
            "rows": int(len(df)),
            "genomes": int(df["genome_id"].nunique()),
        }
        print(f"  {ab:32s} {len(df):6d} rows "
              f"{counts[ab]['genomes']:5d} genomes", flush=True)
        time.sleep(0.3)

    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    out_csv = args.out / "bvbrc_saureus_amr_lab.csv"
    df.to_csv(out_csv, index=False)
    pd.DataFrame(
        [{"antibiotic": k, **v} for k, v in counts.items()]
    ).sort_values("genomes", ascending=False).to_csv(
        args.out / "per_drug_counts.csv", index=False
    )
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "BV-BRC data API genome_amr",
        "endpoint": API,
        "taxon_id": TAXON,
        "organism": "Staphylococcus aureus",
        "evidence_filter": "Laboratory Method",
        "antibiotics_queried": ANTIBIOTICS,
        "api_row_cap": API_CAP,
        "antibiotics_hitting_cap": truncated,
        "per_drug": counts,
        "rows": int(len(df)),
        "genomes": int(df["genome_id"].nunique()),
        "output": str(out_csv.relative_to(BASE)),
        "sha256": sha256_file(out_csv),
        "python": sys.version,
        "note": (
            "Per-antibiotic queries because the API caps responses at 25,000 "
            "rows and offset/start/rq pagination returns HTTP 400."
        ),
    }
    (args.out / "fetch_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out_csv} ({len(df):,} rows, "
          f"{manifest['genomes']:,} genomes)")
    if truncated:
        print(f"WARNING: hit the API cap for: {', '.join(truncated)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
