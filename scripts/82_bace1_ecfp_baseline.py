#!/usr/bin/env python3
"""ECFP baseline for BACE1 pIC50 on the scaffold split.

Features: Morgan fingerprints (ECFP4, radius 2, 2048 bits).
Models: Ridge and RandomForest on pIC50, evaluated on the scaffold-disjoint
train/val/test split written by scripts/81_bace1_scaffold_split.py.

Reports RMSE, MAE, Pearson and Spearman on val and test, and a simple mean
predictor as the floor.

Usage:
  python3 scripts/82_bace1_ecfp_baseline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

RDLogger.DisableLog("rdApp.*")
BASE = Path(__file__).resolve().parents[1]


def featurize(smiles: list[str]) -> np.ndarray:
    out = np.zeros((len(smiles), 2048), dtype=np.float32)
    for i, s in enumerate(smiles):
        fp = AllChem.GetMorganFingerprintAsBitVect(
            Chem.MolFromSmiles(s), 2, nBits=2048
        )
        out[i, :] = np.frombuffer(fp.ToBitString().encode(), dtype=np.uint8) - 48
    return out


def metrics(y, p) -> dict:
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "pearson": float(pearsonr(y, p)[0]) if np.std(p) > 0 else float("nan"),
        "spearman": float(spearmanr(y, p).correlation) if np.std(p) > 0 else float("nan"),
    }


def main() -> int:
    m = pd.read_csv(BASE / "data" / "bace1" / "bace1_molecules.csv")
    X = featurize(m["smiles_canon"].tolist())
    y = m["pIC50"].values
    tr, va, te = (m["split"].eq(s) for s in ("train", "val", "test"))

    models = {
        "mean": None,
        "ridge": Ridge(alpha=1.0),
        "rf": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42
        ),
    }
    results = {}
    for name, model in models.items():
        if model is None:
            floor = y[tr].mean()
            results[name] = {
                "val": metrics(y[va], np.full(int(va.sum()), floor)),
                "test": metrics(y[te], np.full(int(te.sum()), floor)),
            }
            continue
        model.fit(X[tr], y[tr])
        results[name] = {
            "val": metrics(y[va], model.predict(X[va])),
            "test": metrics(y[te], model.predict(X[te])),
        }
        print(f"{name:6s} val  {results[name]['val']}")
        print(f"{name:6s} test {results[name]['test']}")

    out = BASE / "analysis" / "results" / "bace1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ecfp_baseline.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out / 'ecfp_baseline.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
