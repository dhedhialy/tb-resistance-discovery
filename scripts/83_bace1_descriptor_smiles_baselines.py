#!/usr/bin/env python3
"""BACE1 baselines on the frozen scaffold split (46377d4).

Three feature sets, identical train/val/test rows:
  descriptors  RDKit 2D physicochemical descriptors -> Ridge, HistGradientBoosting
  smiles_lm    frozen ChemBERTa SMILES embeddings     -> Ridge
  (ECFP reference lives in scripts/82_bace1_ecfp_baseline.py)

Every model is judged against the ECFP reference on test:
  RF   RMSE 0.835 (Pearson/Spearman 0.79)
  Ridge RMSE 1.01 (Pearson 0.73)

Descriptors are standardized and capped at 200 columns. The SMILES model is
run frozen (no fine-tuning) so the embedding cannot adapt to the scaffold split.

Usage:
  python3 scripts/83_bace1_descriptor_smiles_baselines.py
  python3 scripts/83_bace1_descriptor_smiles_baselines.py --skip-smiles
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parents[1]
SMILES_MODEL = "seyonec/ChemBERTa-zinc-base-v1"


def metrics(y, p) -> dict:
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "pearson": float(pearsonr(y, p)[0]) if np.std(p) > 0 else float("nan"),
        "spearman": float(spearmanr(y, p).correlation) if np.std(p) > 0 else float("nan"),
    }


def rdkit_descriptors(smiles: list[str]) -> pd.DataFrame:
    calc = Descriptors.CalcMolDescriptors
    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        rows.append(calc(mol) if mol is not None else {})
    df = pd.DataFrame(rows)
    numeric = df.select_dtypes(include=[np.number])
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    # Drop constant columns, keep the 200 most varied.
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    if numeric.shape[1] > 200:
        order = numeric.std().sort_values(ascending=False).index[:200]
        numeric = numeric[order]
    return numeric


def chemberta_embeddings(smiles: list[str]) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SMILES_MODEL)
    model = AutoModel.from_pretrained(SMILES_MODEL)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(smiles), 64):
            batch = smiles[i: i + 64]
            enc = tok(batch, padding=True, truncation=True, max_length=128,
                      return_tensors="pt")
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append(pooled.numpy())
    return np.vstack(out)


def evaluate(name: str, model, X, y, tr, va, te) -> dict:
    model.fit(X[tr], y[tr])
    res = {"val": metrics(y[va], model.predict(X[va])),
           "test": metrics(y[te], model.predict(X[te]))}
    print(f"{name:22s} test RMSE {res['test']['rmse']:.3f} "
          f"Pearson {res['test']['pearson']:.3f} "
          f"Spearman {res['test']['spearman']:.3f}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-smiles", action="store_true")
    args = ap.parse_args()

    m = pd.read_csv(BASE / "data" / "bace1" / "bace1_molecules.csv")
    y = m["pIC50"].values
    tr, va, te = (m["split"].eq(s) for s in ("train", "val", "test"))
    smiles = m["smiles_canon"].tolist()
    results: dict[str, dict] = {}

    desc = rdkit_descriptors(smiles)
    Xd = desc.values.astype(float)
    print(f"descriptors: {Xd.shape[1]} columns")
    pipe = lambda model: make_pipeline(  # noqa: E731
        SimpleImputer(strategy="median"), StandardScaler(), model
    )
    results["desc_ridge"] = evaluate(
        "desc + Ridge", pipe(Ridge(alpha=10.0)), Xd, y, tr, va, te)
    results["desc_hgb"] = evaluate(
        "desc + HGB",
        HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                      max_leaf_nodes=31, random_state=42),
        Xd, y, tr, va, te)

    if not args.skip_smiles:
        Xe = chemberta_embeddings(smiles)
        print(f"smiles embeddings: {Xe.shape[1]} dims")
        results["chemberta_ridge"] = evaluate(
            "ChemBERTa + Ridge", Ridge(alpha=10.0), Xe, y, tr, va, te)
        results["chemberta_hgb"] = evaluate(
            "ChemBERTa + HGB",
            HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                          random_state=42),
            Xe, y, tr, va, te)

    out = BASE / "analysis" / "results" / "bace1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "descriptor_smiles_baselines.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out / 'descriptor_smiles_baselines.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
