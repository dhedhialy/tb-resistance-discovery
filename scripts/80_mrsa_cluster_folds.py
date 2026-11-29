#!/usr/bin/env python3
"""Build MRSA (S. aureus) cluster-disjoint folds from CDS product profiles.

Primary split: leave-one-cluster-out (LOCO) over genome clusters found by
MinHash + LSH on each genome's set of CDS products. Sensitivity split: random
genome folds (ungrouped upper bound). Clusters use annotation only, never the
AMR phenotype, so fold assignment cannot leak the label.

Inputs (data/mrsa/):
  bvbrc_saureus_amr_lab.csv          lab-measured phenotypes
  bvbrc_saureus_features.csv.gz      per-genome annotation features

Outputs (data/mrsa/folds/):
  genome_clusters.csv               genome_id, cluster_id, n_products
  mrsa_folds.parquet                genome_id, cluster_id, loco_fold,
                                    random_fold, row_id
  cluster_manifest.json             params, cluster sizes, power per
                                    antibiotic x fold, sha256

Usage:
  python3 scripts/80_mrsa_cluster_folds.py
  python3 scripts/80_mrsa_cluster_folds.py --eps 0.3 --num-perm 64
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "mrsa"
POWER_MIN = 50  # >=50 R and >=50 S per held-out fold per antibiotic


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cds_product_sets(path: Path) -> dict[str, set[str]]:
    """genome_id -> set of CDS products (streamed, low memory)."""
    products: dict[str, set[str]] = defaultdict(set)
    with pd.read_csv(
        path, usecols=["genome_id", "feature_type", "product"],
        dtype=str, chunksize=1_000_000, low_memory=False,
    ) as reader:
        for chunk in reader:
            chunk = chunk[chunk["feature_type"] == "CDS"]
            for gid, prod in zip(chunk["genome_id"], chunk["product"]):
                if isinstance(prod, str) and prod:
                    products[gid].add(prod)
    return products


def minhash_clusters(
    products: dict[str, set[str]], num_perm: int, threshold: float,
) -> dict[str, int]:
    genomes = sorted(products)
    signatures = {}
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for gid in genomes:
        m = MinHash(num_perm=num_perm)
        for prod in products[gid]:
            m.update(prod.encode("utf-8"))
        signatures[gid] = m
        lsh.insert(gid, m)
    # Union-find over LSH candidate pairs.
    parent = {g: g for g in genomes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for gid in genomes:
        for other in lsh.query(signatures[gid]):
            union(gid, other)
    roots = {}
    cluster = {}
    for gid in genomes:
        r = find(gid)
        if r not in roots:
            roots[r] = len(roots)
        cluster[gid] = roots[r]
    return cluster


def assign_singletons(products: dict[str, set[str]],
                      cluster: dict[str, int]) -> dict[str, int]:
    """Attach genomes with no CDS products to their own cluster -1 groups.

    A genome without a feature table carries no annotation evidence, so it is
    kept separate rather than merged into a cluster it may not belong to.
    """
    out = dict(cluster)
    next_id = max(cluster.values(), default=-1) + 1
    for gid in products:
        if gid not in out:
            out[gid] = next_id
            next_id += 1
    return out


def accessory_sets(products: dict[str, set[str]],
                   core_frac: float = 0.95) -> dict[str, set[str]]:
    """Drop products present in >= core_frac of genomes (the shared core).

    Core genes are near-universal, so plain Jaccard on all products is ~0.9 for
    any pair and links every genome. Clustering on the accessory genome is what
    separates strain backgrounds.
    """
    n = len(products)
    freq: dict[str, int] = {}
    for prods in products.values():
        for p in prods:
            freq[p] = freq.get(p, 0) + 1
    core = {p for p, c in freq.items() if c >= core_frac * n}
    return {g: prods - core for g, prods in products.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DATA)
    ap.add_argument("--num-perm", type=int, default=128)
    ap.add_argument("--threshold", type=float, default=0.7,
                    help="Jaccard threshold for linking genomes.")
    ap.add_argument("--n-random-folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out_dir = args.dir / "folds"
    out_dir.mkdir(parents=True, exist_ok=True)

    amr = pd.read_csv(
        args.dir / "bvbrc_saureus_amr_lab.csv", dtype={"genome_id": str},
        low_memory=False,
    )
    pheno_ids = sorted(str(x) for x in amr["genome_id"].dropna().unique())
    products = cds_product_sets(args.dir / "bvbrc_saureus_features.csv.gz")
    products = {k: v for k, v in products.items() if k in set(pheno_ids)}
    print(f"{len(pheno_ids):,} phenotype genomes; "
          f"{len(products):,} have CDS products")

    cluster = minhash_clusters(
        accessory_sets(products), args.num_perm, args.threshold
    )
    cluster = assign_singletons(products, cluster)

    rows = []
    for gid in pheno_ids:
        rows.append({
            "genome_id": gid,
            "cluster_id": cluster.get(gid, -1),
            "n_products": len(products.get(gid, ())),
        })
    gc = pd.DataFrame(rows)
    # Cluster -1 = genomes with no annotation; give each its own group so they
    # never share a fold with an annotated cluster.
    unannot = gc["cluster_id"].eq(-1)
    if unannot.any():
        gc.loc[unannot, "cluster_id"] = (
            range(int(gc["cluster_id"].max()) + 1,
                  int(gc["cluster_id"].max()) + 1 + int(unannot.sum()))
        )
    gc.to_csv(out_dir / "genome_clusters.csv", index=False)

    sizes = gc["cluster_id"].value_counts()
    print(f"{sizes.size:,} clusters; sizes: "
          f"median {sizes.median():.0f}, max {sizes.max()}, "
          f"singletons {(sizes == 1).sum():,}")

    # LOCO: one held-out fold per cluster. Small clusters are merged into
    # fold groups so every fold is large enough to evaluate.
    rng = np.random.default_rng(args.seed)
    order = sizes.sample(frac=1.0, random_state=args.seed).index
    fold_of_cluster = {}
    fold_sizes = defaultdict(int)
    fold_id = 0
    target = max(500, len(gc) // 8)
    for cid in order:
        fold_of_cluster[cid] = fold_id
        fold_sizes[fold_id] += int(sizes[cid])
        if fold_sizes[fold_id] >= target:
            fold_id += 1
    gc["loco_fold"] = gc["cluster_id"].map(lambda c: f"LOCO{fold_of_cluster[c]:02d}")

    # Random genome folds (sensitivity only).
    perm = rng.permutation(len(gc))
    rand = np.arange(len(gc)) % args.n_random_folds
    labels = np.empty(len(gc), dtype=object)
    labels[perm] = [f"RANDOM{k:02d}" for k in rand]
    gc["random_fold"] = labels
    gc["row_id"] = np.arange(len(gc))
    gc.to_parquet(out_dir / "mrsa_folds.parquet", index=False)

    # Power table: per antibiotic x LOCO fold, R/S counts.
    phen = amr.merge(gc[["genome_id", "loco_fold"]], on="genome_id", how="inner")
    phen = phen[phen["resistant_phenotype"].isin(["Resistant", "Susceptible"])]
    phen = phen.drop_duplicates(["genome_id", "antibiotic"])
    pt = (
        phen.groupby(["antibiotic", "loco_fold", "resistant_phenotype"])
        .size().unstack(fill_value=0).reset_index()
    )
    for col in ("Resistant", "Susceptible"):
        if col not in pt:
            pt[col] = 0
    pt["powered"] = (pt["Resistant"] >= POWER_MIN) & (pt["Susceptible"] >= POWER_MIN)
    pt.rename(columns={"Resistant": "n_R", "Susceptible": "n_S"}).to_csv(
        out_dir / "power_table_loco.csv", index=False
    )
    n_ab = pt["antibiotic"].nunique()
    n_folds = pt["loco_fold"].nunique()
    n_pow = int(pt["powered"].sum())
    print(f"power: {n_pow} powered (antibiotic,fold) of {n_ab * n_folds}")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "organism": "Staphylococcus aureus",
        "method": "MinHash+LSH on CDS product sets, union-find, LOCO",
        "params": {
            "num_perm": args.num_perm, "jaccard_threshold": args.threshold,
            "seed": args.seed, "n_random_folds": args.n_random_folds,
            "power_min": POWER_MIN,
        },
        "genomes": int(len(gc)),
        "genomes_with_annotation": int((gc["n_products"] > 0).sum()),
        "clusters": int(gc["cluster_id"].nunique()),
        "cluster_size": {
            "median": float(sizes.median()), "max": int(sizes.max()),
            "singletons": int((sizes == 1).sum()),
        },
        "loco_folds": int(gc["loco_fold"].nunique()),
        "power": {
            "antibiotics": int(n_ab), "folds": int(n_folds),
            "powered_pairs": n_pow, "total_pairs": int(n_ab * n_folds),
        },
        "inputs": {
            "bvbrc_saureus_amr_lab.csv": sha256_file(
                args.dir / "bvbrc_saureus_amr_lab.csv"),
            "bvbrc_saureus_features.csv.gz": sha256_file(
                args.dir / "bvbrc_saureus_features.csv.gz"),
        },
    }
    (out_dir / "cluster_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out_dir / 'mrsa_folds.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
