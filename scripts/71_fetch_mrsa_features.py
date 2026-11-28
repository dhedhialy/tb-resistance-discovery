#!/usr/bin/env python3
"""Fetch BV-BRC genome annotation features for S. aureus genomes with AMR data.

Reads the genome ids from data/mrsa/bvbrc_saureus_amr_lab.csv (written by
scripts/70_fetch_mrsa_bvbrc.py) and downloads each genome's feature table
(feature_type, product, gene, location, aa_length) from the BV-BRC API.

Resumable: each genome is saved to data/mrsa/pages/<genome_id>.json as soon as
it arrives, so a rerun skips genomes already on disk and an interrupted run
loses nothing.

Outputs (data/mrsa/):
  pages/<genome_id>.json         per-genome feature rows
  bvbrc_saureus_features.csv.gz  combined table
  features_manifest.json        genomes requested/found/missing, rows, sha256

Usage:
  python3 scripts/71_fetch_mrsa_features.py --workers 8
  python3 scripts/71_fetch_mrsa_features.py --limit 200   # pilot
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
API = "https://www.bv-brc.org/api/genome_feature/"
FIELDS = [
    "genome_id", "feature_id", "patric_id", "feature_type", "product",
    "gene", "aa_length", "start", "end", "strand", "accession",
]
CAP = 25000


def fetch_genome(genome_id: str) -> list[dict] | None:
    q = (
        f"eq(genome_id,{genome_id})"
        f"&select({','.join(FIELDS)})"
        f"&limit({CAP})&http_accept=application/json"
    )
    req = urllib.request.Request(
        f"{API}?{q}", headers={"User-Agent": "tb-resistance-discovery/1.0"}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                rows = json.loads(resp.read())
            return rows if isinstance(rows, list) else []
        except Exception:  # noqa: BLE001
            if attempt == 2:
                return None
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=BASE / "data" / "mrsa")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    pages = args.dir / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    amr = pd.read_csv(
        args.dir / "bvbrc_saureus_amr_lab.csv", low_memory=False
    )
    genome_ids = sorted(amr["genome_id"].dropna().unique())
    if args.limit:
        genome_ids = genome_ids[: args.limit]

    todo = [g for g in genome_ids if not (pages / f"{g}.json").exists()]
    print(f"{len(genome_ids):,} genomes; {len(todo):,} still to fetch", flush=True)

    missing, overfilled, done = [], [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_genome, g): g for g in todo}
        for fut in as_completed(futures):
            gid = futures[fut]
            rows = fut.result()
            done += 1
            if rows is None:
                missing.append(gid)
            elif not rows:
                (pages / f"{gid}.json").write_text("[]", encoding="utf-8")
            else:
                if len(rows) >= CAP:
                    overfilled.append(gid)
                (pages / f"{gid}.json").write_text(
                    json.dumps(rows), encoding="utf-8"
                )
            if done % 100 == 0 or done == len(todo):
                print(f"  {done:,}/{len(todo):,}", flush=True)

    frames = []
    for gid in genome_ids:
        p = pages / f"{gid}.json"
        if not p.exists():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        if rows:
            frames.append(pd.DataFrame(rows))
    feats = pd.concat(frames, ignore_index=True)
    out = args.dir / "bvbrc_saureus_features.csv.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        feats.to_csv(f, index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "BV-BRC data API genome_feature",
        "endpoint": API,
        "fields": FIELDS,
        "genomes_requested": len(genome_ids),
        "genomes_with_features": int(feats["genome_id"].nunique()),
        "genomes_missing": missing,
        "genomes_hitting_cap": overfilled,
        "rows": int(len(feats)),
        "output": str(out.relative_to(BASE)),
        "sha256": sha256_file(out),
    }
    (args.dir / "features_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out}: {len(feats):,} rows, "
          f"{manifest['genomes_with_features']:,} genomes, "
          f"{len(missing):,} missing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
