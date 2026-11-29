#!/usr/bin/env python3
"""Standardize BACE1 molecules and build a Bemis-Murcko scaffold split.

Steps:
  1. Canonicalize SMILES with RDKit (keep the largest fragment, drop salts).
  2. Aggregate replicate IC50 per molecule: median pIC50, n_measurements,
     any_censored flag (a molecule with only < or > values keeps its flag).
  3. Bemis-Murcko generic scaffolds; molecules are grouped by scaffold.
  4. Assign scaffold groups to train/val/test (70/15/15 by molecule count)
     so no scaffold straddles splits.
  5. Leakage check: max Tanimoto (Morgan ECFP4) of each test molecule against
     the train set; report the share above 0.8.

Inputs (data/bace1/):
  bace1_ic50_clean.csv

Outputs (data/bace1/):
  bace1_molecules.csv        molecule_chembl_id, smiles_canon, scaffold,
                             pIC50, n_measurements, any_censored, split
  scaffold_split_manifest.json   sizes, leakage stats, sha256

Usage:
  python3 scripts/81_bace1_scaffold_split.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
BASE = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    return Chem.MolToSmiles(mol)


def scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=BASE / "data" / "bace1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frac", default=[0.7, 0.15, 0.15])
    args = ap.parse_args()

    ic = pd.read_csv(args.dir / "bace1_ic50_clean.csv")
    ic["smiles_canon"] = ic["smiles"].map(canonical)
    ic = ic.dropna(subset=["smiles_canon"])
    ic["scaffold"] = ic["smiles_canon"].map(scaffold)

    # Replicate aggregation per (molecule, canonical structure).
    ic["any_censored"] = ic["standard_relation"].isin([">", "<"])
    mol = (
        ic.groupby("molecule_chembl_id")
        .agg(
            smiles_canon=("smiles_canon", "first"),
            scaffold=("scaffold", "first"),
            pIC50=("pIC50", "median"),
            n_measurements=("pIC50", "size"),
            any_censored=("any_censored", "any"),
        )
        .reset_index()
    )
    # Collapse identical structures (different ChEMBL ids, same canonical SMILES).
    mol = (
        mol.groupby("smiles_canon")
        .agg(
            molecule_chembl_ids=("molecule_chembl_id", lambda s: ";".join(sorted(s))),
            scaffold=("scaffold", "first"),
            pIC50=("pIC50", "median"),
            n_measurements=("n_measurements", "sum"),
            any_censored=("any_censored", "any"),
        )
        .reset_index()
    )

    # Scaffold-group split, balanced by molecule count.
    groups = (
        mol.groupby("scaffold").size().sort_values(ascending=False)
    )
    rng = np.random.default_rng(args.seed)
    shuffled = list(groups.index)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda s: -groups[s])  # keep large groups first
    n = len(mol)
    targets = np.cumsum(args.frac) * n
    split_of, counts = {}, {"train": 0, "val": 0, "test": 0}
    target_counts = {
        "train": targets[0], "val": targets[1] - targets[0],
        "test": targets[2] - targets[1],
    }
    # Large scaffolds first: each goes to the split furthest below its target.
    # Then singletons round-robin, so thousands of size-1 scaffolds cannot
    # exhaust one split before the others are filled.
    big = [sc for sc in shuffled if groups[sc] > 1]
    singles = [sc for sc in shuffled if groups[sc] == 1]
    for sc in big:
        k = max(
            ("train", "val", "test"),
            key=lambda s: target_counts[s] - counts[s],
        )
        split_of[sc] = k
        counts[k] += int(groups[sc])
    for i, sc in enumerate(singles):
        k = ("train", "val", "test")[i % 3]
        split_of[sc] = k
        counts[k] += 1
    mol["split"] = mol["scaffold"].map(split_of)

    out = args.dir / "bace1_molecules.csv"
    mol.to_csv(out, index=False)

    # Leakage check: nearest train neighbour for each test molecule.
    fps = {
        s: AllChem.GetMorganFingerprintAsBitVect(
            Chem.MolFromSmiles(s), 2, nBits=2048
        )
        for s in mol["smiles_canon"]
    }
    train = mol.loc[mol["split"] == "train", "smiles_canon"].tolist()
    test = mol.loc[mol["split"] == "test", "smiles_canon"].tolist()
    train_fps = [fps[s] for s in train]
    max_tani = [
        max(DataStructs.BulkTanimotoSimilarity(fps[s], train_fps))
        for s in test
    ]
    max_tani = np.asarray(max_tani)
    shared = set(mol.loc[mol["split"] == "train", "scaffold"]) & set(
        mol.loc[mol["split"] == "test", "scaffold"]
    )
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "molecules": int(len(mol)),
        "scaffolds": int(mol["scaffold"].nunique()),
        "split_counts": {k: int(v) for k, v in mol["split"].value_counts().items()},
        "scaffolds_shared_train_test": len(shared),
        "tanimoto_test_to_train": {
            "median": float(np.median(max_tani)) if len(max_tani) else None,
            "share_gt_0_8": float((max_tani > 0.8).mean()) if len(max_tani) else None,
            "max": float(max_tani.max()) if len(max_tani) else None,
        },
        "pIC50": {
            "min": float(mol["pIC50"].min()),
            "median": float(mol["pIC50"].median()),
            "max": float(mol["pIC50"].max()),
        },
        "censored_only_molecules": int(
            (mol["any_censored"] & mol["any_censored"]).sum()
        ),
        "output": str(out.relative_to(BASE)),
        "sha256": sha256_file(out),
        "seed": args.seed,
    }
    (args.dir / "scaffold_split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(
        {k: manifest[k] for k in [
            "molecules", "scaffolds", "split_counts",
            "scaffolds_shared_train_test", "tanimoto_test_to_train",
        ]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
