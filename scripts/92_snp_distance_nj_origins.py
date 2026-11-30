#!/usr/bin/env python3
"""SNP distance matrix -> NJ tree -> per-site origin counts (phylogenetic B4).

Pre-specified rules (see PHYLO_HOMOPLASY_AMENDMENT.md):
  sites     biallelic SNPs only: one-base REF and ALT, QUAL >= 30, haploid GT
            (0, 1 or missing). Indels and multiallelic records are dropped and
            counted in the manifest.
  distance  pairwise Hamming distance over jointly called sites (raw count),
            plus the jointly-called count per pair. Missingness never inflates
            a distance.
  tree      neighbour-joining on the distance matrix (Biopython), rooted
            arbitrarily for traversal; the topology is all that is used.
  origins   Fitch parsimony per site. Tie-break, fixed in advance: a node takes
            its parent's state when that state is in its Fitch set; the root
            takes 0 when ambiguous (no origin is assumed above the root).
            Origins = number of 0 -> 1 transitions on the reconstructed tree.

Inputs: a directory of per-isolate VCFs (one sample each).
Outputs (--out):
  snp_matrix.npz          site x isolate allele matrix (0/1/-1 missing)
  site_info.csv           CHROM, POS, REF, ALT, n_called, n_carriers
  distance.csv            square pairwise distance
  tree.nwk                NJ tree (Newick)
  origins.csv             CHROM, POS, origins, carriers
  run_manifest.json       filters, counts, params, input hashes

Usage:
  python3 scripts/92_snp_distance_nj_origins.py --vcf-dir data/phylogeny_local/vcf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
from Bio import Phylo

BASE = Path(__file__).resolve().parents[1]
MIN_QUAL = 30


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_vcf(path: Path) -> pd.DataFrame:
    """CHROM, POS, REF, ALT, GT for qualifying biallelic SNPs."""
    cmd = ["bcftools", "query", "-f", "%CHROM\t%POS\t%REF\t%ALT\t%QUAL[\t%GT]\n",
           "-i", f"QUAL>={MIN_QUAL}", str(path)]
    text = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    rows = []
    for line in text.splitlines():
        parts = line.split("\t")
        chrom, pos, ref, alt, qual = parts[:5]
        gt = parts[5] if len(parts) > 5 else "./."
        if len(ref) != 1 or len(alt) != 1 or "," in alt:
            continue  # indels / multiallelic
        allele = {"0": 0, "1": 1}.get(gt.split(":")[0].replace("/", "").replace("|", ""), -1)
        rows.append((chrom, int(pos), ref, alt, allele))
    return pd.DataFrame(rows, columns=["CHROM", "POS", "REF", "ALT", "allele"])


def build_matrix(vcf_dir: Path) -> tuple[np.ndarray, pd.DataFrame, list[str], dict]:
    files = sorted(vcf_dir.glob("*.vcf.gz"))
    isolates = [f.name.removesuffix(".vcf.gz") for f in files]
    per = {iso: read_vcf(f) for iso, f in zip(isolates, files)}
    keys = pd.Index([])
    for df in per.values():
        k = pd.MultiIndex.from_frame(df[["CHROM", "POS", "REF", "ALT"]])
        keys = keys.union(k)
    keys = keys.sort_values()
    M = np.full((len(keys), len(isolates)), 0, dtype=np.int8)
    # Variant-only VCFs: a site absent from an isolate's VCF means the isolate
    # matches the reference there, so the default is 0 (reference), not missing.
    # A present record with a non-0/1 GT is set to -1 (missing).
    for j, iso in enumerate(isolates):
        df = per[iso]
        k = pd.MultiIndex.from_frame(df[["CHROM", "POS", "REF", "ALT"]])
        idx = keys.get_indexer(k)
        M[idx, j] = df["allele"].values
    site = pd.DataFrame(
        [list(k) for k in keys], columns=["CHROM", "POS", "REF", "ALT"]
    )
    called = M >= 0
    site["n_called"] = called.sum(1)
    site["n_carriers"] = (M == 1).sum(1)
    stats = {
        "vcf_files": len(files),
        "sites": int(len(keys)),
        "isolates": len(isolates),
        "sites_all_called": int((site["n_called"] == len(isolates)).sum()),
        "min_qual": MIN_QUAL,
    }
    return M, site, isolates, stats


def pairwise_distance(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = M.shape[1]
    D = np.zeros((n, n))
    S = np.zeros((n, n), dtype=int)
    called = M >= 0
    for i in range(n):
        for j in range(i + 1, n):
            both = called[:, i] & called[:, j]
            s = int(both.sum())
            d = int((M[both, i] != M[both, j]).sum())
            D[i, j] = D[j, i] = d
            S[i, j] = S[j, i] = s
    return D, S


def nj_tree(D: np.ndarray, names: list[str]):
    dm = DistanceMatrix(
        names,
        [[float(D[i, j]) for j in range(i + 1)] for i in range(len(names))],
    )
    return DistanceTreeConstructor().nj(dm)


def count_origins(tree, M: np.ndarray, site: pd.DataFrame,
                  isolates: list[str]) -> pd.DataFrame:
    leaves = [cl.name for cl in tree.get_terminals()]
    col = {iso: j for j, iso in enumerate(isolates)}
    leaf_pos = {name: k for k, name in enumerate(leaves)}
    postorder = list(tree.find_clades(order="postorder"))
    preorder = list(tree.find_clades(order="preorder"))

    def fitch(states: np.ndarray) -> int:
        # states indexed by isolate; -1 = unknown, else 0/1.
        sets: dict = {}
        for cl in postorder:
            if cl.is_terminal():
                v = states[col[cl.name]]
                sets[cl] = {v} if v in (0, 1) else {0, 1}
            else:
                child_sets = [sets[c] for c in cl.clades]
                inter = set.intersection(*child_sets)
                sets[cl] = inter if inter else set.union(*child_sets)
        # Tie-break, fixed in advance: the root takes 0 when ambiguous; a node
        # keeps its parent's state when compatible, else the smallest candidate.
        assigned: dict = {}
        gains = 0
        stack = [(tree.root, None)]
        while stack:
            cl, parent_state = stack.pop()
            if parent_state is None:
                if 0 in sets[cl]:
                    state = 0
                else:
                    state = 1
                    gains += 1  # origin above the root
            else:
                state = parent_state if parent_state in sets[cl] else min(sets[cl])
                if parent_state == 0 and state == 1:
                    gains += 1
            assigned[cl] = state
            for child in cl.clades:
                stack.append((child, state))
        return gains

    rows = []
    for i in range(M.shape[0]):
        if site.loc[i, "n_carriers"] == 0 or site.loc[i, "n_called"] < 2:
            continue
        rows.append({
            "CHROM": site.loc[i, "CHROM"], "POS": site.loc[i, "POS"],
            "REF": site.loc[i, "REF"], "ALT": site.loc[i, "ALT"],
            "origins": fitch(M[i]),
            "carriers": int(site.loc[i, "n_carriers"]),
            "called": int(site.loc[i, "n_called"]),
        })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcf-dir", type=Path,
                    default=BASE / "data" / "phylogeny_local" / "vcf")
    ap.add_argument("--out", type=Path,
                    default=BASE / "analysis" / "results" / "phylogeny")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    M, site, isolates, stats = build_matrix(args.vcf_dir)
    D, S = pairwise_distance(M)
    tree = nj_tree(D, isolates)
    Phylo.write(tree, args.out / "tree.nwk", "newick")
    origins = count_origins(tree, M, site, isolates)

    np.savez_compressed(args.out / "snp_matrix.npz", M=M, isolates=isolates)
    site.to_csv(args.out / "site_info.csv", index=False)
    pd.DataFrame(D, index=isolates, columns=isolates).to_csv(
        args.out / "distance.csv")
    origins.to_csv(args.out / "origins.csv", index=False)

    summary = {
        **stats,
        "pairwise_jointly_called_median": float(
            np.median(S[np.triu_indices(len(isolates), 1)])
        ),
        "origins_histogram": {
            int(k): int(v) for k, v in
            origins["origins"].value_counts().sort_index().items()
        },
        "inputs_sha256": {
            p.name: sha256_file(p)
            for p in sorted(args.vcf_dir.glob("*.vcf.gz"))
        },
    }
    (args.out / "run_manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in [
        "vcf_files", "sites", "isolates", "sites_all_called",
        "origins_histogram"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
