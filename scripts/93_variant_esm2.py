#!/usr/bin/env python3
"""Variant-specific ESM-2 scores for TB resistance variants (B5 upgrade).

For each unique substitution (gene, MUTATION) observed in the cohort, compute
the masked-marginal log-likelihood ratio

    LLR = log P(mutant aa | context, position masked)
        - log P(wt aa    | context, position masked)

using ESM-2 650M. One forward pass per unique (gene, position); all variants
at that position are read from the same pass. Higher LLR = the mutant is more
likely under ESM-2; disruption = -LLR.

Pre-specified B5v feature: max over carried variants of (-LLR), i.e. the most
disruptive carried substitution. Positions are residue numbers, matching the
frozen mutation table.

Coordinates are H37Rv CDS (1-based inclusive, strand). Only genes listed in
GENE_COORDS are scored.

Outputs (--out):
  residue_esm2_variant.csv   gene, mutation, wt_aa, pos, mut_aa, llr,
                             logp_wt, logp_mut
  run_manifest.json          model, sequence hashes, counts

Usage:
  python3 scripts/93_variant_esm2.py --limit 20
  python3 scripts/93_variant_esm2.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from transformers import AutoModelForMaskedLM, AutoTokenizer

BASE = Path(__file__).resolve().parents[1]
MODEL = "facebook/esm2_t33_650M_UR50D"
# H37Rv CDS, 1-based inclusive, strand (same coordinates as the legacy repo).
GENE_COORDS = {
    "rpoB": (759807, 763325, "+"),
    "katG": (2153889, 2156111, "-"),
    "inhA": (1674202, 1675011, "+"),
    "gyrA": (7302, 9818, "+"),
    "gyrB": (5240, 7267, "+"),
}
SUB_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gene_sequence(ref: str, gene: str) -> str:
    start, end, strand = GENE_COORDS[gene]
    cds = ref[start - 1:end]
    if strand == "-":
        cds = str(Seq(cds).reverse_complement())
    return str(Seq(cds).translate())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BASE / "analysis" / "results" / "esm2_variant")
    ap.add_argument("--genes", nargs="+", default=["rpoB"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0,
                    help="Cap unique positions per gene (smoke test).")
    ap.add_argument("--manifest-only", action="store_true",
                    help="Rebuild the manifest from an existing output CSV.")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "residue_esm2_variant.csv"
    if args.manifest_only:
        df = pd.read_csv(out)
        manifest = {
            "model": MODEL, "genes": sorted(df["gene"].unique()),
            "reference": "reference/H37Rv.fna", "reference_sha256": sha256_file(
                BASE / "reference" / "H37Rv.fna"),
            "variants_scored": int(len(df)),
            "positions_scored": int(df["pos"].nunique()) if len(df) else 0,
            "per_gene": {
                str(g): {
                    "variants": int(len(d)),
                    "positions": int(d["pos"].nunique()),
                } for g, d in df.groupby("gene")
            },
            "llr": {
                "min": float(df.llr.min()), "median": float(df.llr.median()),
                "max": float(df.llr.max()),
            } if len(df) else None,
            "output": str(out.resolve().relative_to(BASE)),
            "sha256": sha256_file(out),
            "b5v_definition": "max over carried variants of (-llr)",
        }
        (args.out / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Rebuilt manifest for {out} ({len(df)} variants)")
        return 0
    torch.set_num_threads(min(8, torch.get_num_threads()))

    ref = str(next(SeqIO.parse(BASE / "reference" / "H37Rv.fna", "fasta")).seq)
    muts = pd.read_parquet(
        BASE / "splits" / "tb_v1" / "s3_s4_cohort_mutations.parquet",
        columns=["GENE", "MUTATION", "residue_pos"],
    )
    muts = muts.dropna(subset=["GENE", "MUTATION"]).drop_duplicates(["GENE", "MUTATION"])
    muts = muts[muts["GENE"].isin(args.genes)]

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForMaskedLM.from_pretrained(MODEL)
    model.eval()
    mask_id = tok.mask_token_id

    rows = []
    for gene in args.genes:
        seq = gene_sequence(ref, gene)
        gene_muts = []
        for mutation in muts.loc[muts["GENE"] == gene, "MUTATION"]:
            m = SUB_RE.match(str(mutation))
            if not m:
                continue
            wt, pos, alt = m.group(1), int(m.group(2)), m.group(3)
            if not 1 <= pos <= len(seq) or seq[pos - 1] != wt:
                continue  # coordinate mismatch: skip, counted below
            gene_muts.append((mutation, wt, pos, alt))
        positions = sorted({p for _, _, p, _ in gene_muts})
        if args.limit:
            positions = positions[: args.limit]
        by_pos: dict[int, list] = {}
        for mutation, wt, pos, alt in gene_muts:
            if pos in positions:
                by_pos.setdefault(pos, []).append((mutation, wt, alt))
        tokens = tok(seq, return_tensors="pt")["input_ids"][0]
        offset = 1  # ESM tokenizer adds <cls> before residue 1

        for i in range(0, len(positions), args.batch):
            batch = positions[i: i + args.batch]
            inputs = tokens.repeat(len(batch), 1).clone()
            for k, pos in enumerate(batch):
                inputs[k, offset + pos - 1] = mask_id
            with torch.no_grad():
                logits = model(inputs).logits
            logp = torch.log_softmax(logits, dim=-1)
            for k, pos in enumerate(batch):
                lp = logp[k, offset + pos - 1]
                for mutation, wt, alt in by_pos[pos]:
                    l_wt = float(lp[tok.convert_tokens_to_ids(wt)])
                    l_alt = float(lp[tok.convert_tokens_to_ids(alt)])
                    rows.append({
                        "gene": gene, "mutation": mutation, "wt_aa": wt,
                        "pos": pos, "mut_aa": alt, "llr": l_alt - l_wt,
                        "logp_wt": l_wt, "logp_mut": l_alt,
                    })
            print(f"  {gene}: {min(i + args.batch, len(positions))}/"
                  f"{len(positions)} positions", flush=True)

    df = pd.DataFrame(rows)
    out = args.out / "residue_esm2_variant.csv"
    df.to_csv(out, index=False)
    manifest = {
        "model": MODEL, "genes": args.genes,
        "reference": "reference/H37Rv.fna", "reference_sha256": sha256_file(
            BASE / "reference" / "H37Rv.fna"),
        "variants_scored": int(len(df)),
        "positions_scored": int(df["pos"].nunique()) if len(df) else 0,
        "per_gene": {
            str(g): {
                "variants": int(len(d)),
                "positions": int(d["pos"].nunique()),
            } for g, d in df.groupby("gene")
        } if len(df) else {},
        "llr": {
            "min": float(df.llr.min()), "median": float(df.llr.median()),
            "max": float(df.llr.max()),
        } if len(df) else None,
        "output": str(out.resolve().relative_to(BASE)), "sha256": sha256_file(out),
        "b5v_definition": "max over carried variants of (-llr)",
    }
    (args.out / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out} ({len(df)} variants, "
          f"{manifest['positions_scored']} positions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
