#!/usr/bin/env python3
"""BACE1 ECFP4 + RDKit descriptor union, tuned on validation only.

Features: Morgan ECFP4 (2048 bits) concatenated with the RDKit 2D descriptor
block (top 200 most-varied columns, median-imputed inside the pipeline).
Hyperparameters are selected on the validation scaffolds by RMSE; the test
scaffolds are evaluated once with the selected configuration.

Reference on test (scaffold split, 46377d4): ECFP4 + RF RMSE 0.835.

Usage:
  python3 scripts/84_bace1_union_baseline.py
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
BASE = Path(__file__).resolve().parents[1]


def ecfp(smiles: list[str]) -> np.ndarray:
    out = np.zeros((len(smiles), 2048), dtype=np.float32)
    for i, s in enumerate(smiles):
        fp = AllChem.GetMorganFingerprintAsBitVect(
            Chem.MolFromSmiles(s), 2, nBits=2048)
        out[i, :] = np.frombuffer(fp.ToBitString().encode(), dtype=np.uint8) - 48
    return out


def descriptors(smiles: list[str]) -> np.ndarray:
    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        rows.append(Descriptors.CalcMolDescriptors(mol) if mol else {})
    df = pd.DataFrame(rows)
    num = df.select_dtypes(include=[np.number])
    num = num.replace([np.inf, -np.inf], np.nan)
    num = num.loc[:, num.nunique(dropna=True) > 1]
    if num.shape[1] > 200:
        num = num[num.std().sort_values(ascending=False).index[:200]]
    arr = num.values.astype(float)
    # Non-finite and float32-overflow values become NaN and are imputed with
    # training-fold medians inside the model pipeline.
    arr[~np.isfinite(arr)] = np.nan
    arr[np.abs(arr) > 3e38] = np.nan
    return arr


def metrics(y, p) -> dict:
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "pearson": float(pearsonr(y, p)[0]),
        "spearman": float(spearmanr(y, p).correlation),
    }


def main() -> int:
    m = pd.read_csv(BASE / "data" / "bace1" / "bace1_molecules.csv")
    smiles = m["smiles_canon"].tolist()
    y = m["pIC50"].values
    tr, va, te = (m["split"].eq(s) for s in ("train", "val", "test"))

    X = np.hstack([ecfp(smiles), descriptors(smiles)])
    print(f"union features: {X.shape[1]} columns "
          f"(2048 ECFP + {X.shape[1] - 2048} descriptors)")

    grid = []
    for n_est, leaf, depth in product([300, 600], [1, 3], [None, 20]):
        grid.append(("rf", RandomForestRegressor(
            n_estimators=n_est, min_samples_leaf=leaf, max_depth=depth,
            n_jobs=-1, random_state=42)))
    for lr, leaves in product([0.05, 0.1], [15, 31]):
        grid.append(("hgb", HistGradientBoostingRegressor(
            max_iter=400, learning_rate=lr, max_leaf_nodes=leaves,
            random_state=42)))

    best = None
    rows = []
    for name, model in grid:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), model
        ) if name == "hgb" else make_pipeline(
            SimpleImputer(strategy="median"), model
        )
        pipe.fit(X[tr], y[tr])
        val = metrics(y[va], pipe.predict(X[va]))
        rows.append({"model": name, "params": str(model.get_params()),
                     "val_rmse": val["rmse"], "val_spearman": val["spearman"]})
        if best is None or val["rmse"] < best[0]:
            best = (val["rmse"], name, pipe, model)

    val_rmse, name, pipe, model = best
    test = metrics(y[te], pipe.predict(X[te]))
    print(f"selected on val: {name} (val RMSE {val_rmse:.3f})")
    print(f"  params: {model.get_params()}")
    print(f"test: RMSE {test['rmse']:.3f} Pearson {test['pearson']:.3f} "
          f"Spearman {test['spearman']:.3f} MAE {test['mae']:.3f}")

    out = BASE / "analysis" / "results" / "bace1"
    (out / "union_baseline.json").write_text(json.dumps({
        "features": {"ecfp4_bits": 2048,
                     "descriptors": int(X.shape[1] - 2048),
                     "total": int(X.shape[1])},
        "selected": {"model": name, "val_rmse": val_rmse,
                     "params": model.get_params()},
        "test": test,
        "reference_ecfp_rf_test_rmse": 0.835,
        "grid_val_results": rows,
    }, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
