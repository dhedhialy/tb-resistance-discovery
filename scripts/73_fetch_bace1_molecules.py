#!/usr/bin/env python3
"""Resolve SMILES and names for the BACE1 molecules in ChEMBL.

Reads data/bace1/chembl_bace1_activities.csv, takes the unique
molecule_chembl_id values, and queries the ChEMBL molecule endpoint in chunks
of 100 (the API rejects very long __in lists).

Outputs (data/bace1/):
  chembl_bace1_molecules.csv   molecule_chembl_id, pref_name, smiles, max_phase
  molecules_manifest.json      requested/found, rows, sha256

Usage:
  python3 scripts/73_fetch_bace1_molecules.py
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
API = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
CHUNK = 100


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
    ap.add_argument("--dir", type=Path, default=BASE / "data" / "bace1")
    args = ap.parse_args()
    acts = pd.read_csv(args.dir / "chembl_bace1_activities.csv")
    ids = sorted(acts["molecule_chembl_id"].dropna().unique())
    print(f"{len(ids):,} molecules")

    rows = []
    for i in range(0, len(ids), CHUNK):
        chunk = ids[i: i + CHUNK]
        q = (
            f"?molecule_chembl_id__in={urllib.parse.quote(','.join(chunk))}"
            "&only=molecule_chembl_id,pref_name,molecule_structures,max_phase"
            "&limit=1000"
        )
        d = get(API.replace(".json", ".json") + q)
        for m in d.get("molecules", []):
            struct = m.get("molecule_structures") or {}
            rows.append({
                "molecule_chembl_id": m.get("molecule_chembl_id"),
                "pref_name": m.get("pref_name"),
                "smiles": struct.get("canonical_smiles"),
                "max_phase": m.get("max_phase"),
            })
        print(f"  {min(i + CHUNK, len(ids)):,}/{len(ids):,}", flush=True)
        time.sleep(0.1)

    mol = pd.DataFrame(rows).drop_duplicates("molecule_chembl_id")
    out = args.dir / "chembl_bace1_molecules.csv"
    mol.to_csv(out, index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "ChEMBL REST API molecule endpoint",
        "endpoint": API,
        "chunk_size": CHUNK,
        "requested": len(ids),
        "found": int(len(mol)),
        "with_smiles": int(mol["smiles"].notna().sum()),
        "with_pref_name": int(mol["pref_name"].notna().sum()),
        "output": str(out.relative_to(BASE)),
        "sha256": sha256_file(out),
    }
    (args.dir / "molecules_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out} ({len(mol):,} molecules, "
          f"{manifest['with_smiles']:,} with SMILES)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
