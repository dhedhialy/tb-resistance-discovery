#!/usr/bin/env python3
"""Download FASTQs and call SNPs for a subset of TB isolates (local pipeline).

For each isolate in a subset CSV (UNIQUEID, ENA):
  1. resolve the ENA sample to run accessions (ENA filereport)
  2. download the FASTQs (first run per sample)
  3. align to H37Rv with bwa mem, sort with samtools
  4. call variants with bcftools mpileup | bcftools call -mv

Per-isolate outputs under --out:
  fastq/<ENA>/*.fastq.gz      raw reads (deleted with --clean-reads)
  bam/<ENA>.sorted.bam        alignment
  vcf/<ENA>.vcf.gz            called variants (SNPs + indels)

Resumable: an isolate with an existing VCF is skipped.

Usage:
  python3 scripts/91_call_snps_subset.py --subset data/phylogeny_l1_subset.csv \
      --workers 2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
REF = BASE / "reference" / "H37Rv.fna"
ENA_REPORT = (
    "https://www.ebi.ac.uk/ena/portal/api/filereport"
    "?accession={acc}&result=read_run&fields=run_accession,fastq_ftp&format=tsv"
)


def sh(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def resolve_runs(acc: str) -> list[tuple[str, list[str]]]:
    req = urllib.request.Request(
        ENA_REPORT.format(acc=acc),
        headers={"User-Agent": "tb-resistance-discovery/1.0"},
    )
    text = urllib.request.urlopen(req, timeout=120).read().decode()
    runs = []
    for line in text.strip().splitlines()[1:]:
        run, ftp = line.split("\t")[:2]
        urls = [f"https://{u}" for u in ftp.split(";") if u]
        runs.append((run, urls))
    return runs


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    req = urllib.request.Request(
        url, headers={"User-Agent": "tb-resistance-discovery/1.0"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)


def process(ena: str, out: Path, clean_reads: bool) -> dict:
    vcf = out / "vcf" / f"{ena}.vcf.gz"
    if vcf.exists():
        return {"ena": ena, "status": "skipped"}
    t0 = time.time()
    runs = resolve_runs(ena)
    if not runs:
        return {"ena": ena, "status": "no_runs"}
    run, urls = runs[0]
    fq_dir = out / "fastq" / ena
    fq_dir.mkdir(parents=True, exist_ok=True)
    fastqs = []
    for url in urls:
        dest = fq_dir / Path(url).name
        fetch(url, dest)
        fastqs.append(dest)
    bam = out / "bam" / f"{ena}.sorted.bam"
    bam.parent.mkdir(parents=True, exist_ok=True)
    sh(["bwa", "mem", "-t", "2", str(REF), *map(str, fastqs)]
       + ["-o", "/dev/stdout"] if False else
       ["bash", "-c",
        f"bwa mem -t 2 {REF} {' '.join(map(str, fastqs))} "
        f"| samtools sort -@ 2 -o {bam} -"])
    sh(["samtools", "index", str(bam)])
    vcf.parent.mkdir(parents=True, exist_ok=True)
    sh(["bash", "-c",
         f"bcftools mpileup -f {REF} -q 20 -Q 20 -a AD -Ou {bam} "
         f"| bcftools call -mv --ploidy 1 -Oz -o {vcf}"])
    sh(["bcftools", "index", str(vcf)])
    if clean_reads:
        for f in fastqs:
            f.unlink()
    return {"ena": ena, "status": "ok", "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=Path,
                    default=BASE / "data" / "phylogeny_l1_subset.csv")
    ap.add_argument("--out", type=Path, default=BASE / "data" / "phylogeny_local")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clean-reads", action="store_true")
    args = ap.parse_args()

    sub = pd.read_csv(args.subset, dtype={"ENA": str})
    if args.limit:
        sub = sub.head(args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(process, ena, args.out, args.clean_reads): ena
            for ena in sub["ENA"]
        }
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001
                r = {"ena": futs[fut], "status": "failed", "error": str(exc)}
            results.append(r)
            print(f"  [{i}/{len(futs)}] {r}", flush=True)
    (args.out / "call_log.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    ok = sum(r["status"] in ("ok", "skipped") for r in results)
    print(f"done: {ok}/{len(results)} isolates with a VCF")
    return 0


if __name__ == "__main__":
    sys.exit(main())
