"""Package the exact Stage-2 training table into one CSV with a vector column.

Input : analysis/results/hotspot_model/residue_hotspot_data_with_docking.csv
        (written by scripts/04d_docking_features.py — the data the model used)
Output: analysis/results/residue_embeddings.csv
        — every original column verbatim, plus `embedding`:
          z-scored feature vector as a JSON array (null where a feature was
          missing; no imputation of stored values).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "analysis/results/hotspot_model/residue_hotspot_data_with_docking.csv"
OUT = ROOT / "analysis/results/residue_embeddings.csv"

df = pd.read_csv(SRC)

# Numeric features for the vector; drop *_y plddt duplicates and label-ish cols.
drop = [c for c in df.columns if c.endswith("_y")]
drop += ["hotspot_probability", "is_hotspot", "is_cryptic_hotspot"]
feat_cols = [c for c in df.select_dtypes("number").columns if c not in drop]

X = df[feat_cols].to_numpy(dtype=float)
col_mean = np.nanmean(X, axis=0)  # scaling stats only; stored values untouched
Xs = (X - col_mean) / np.where(np.nanstd(X, axis=0) == 0, 1, np.nanstd(X, axis=0))
# Unit-normalize over observed dims so cosine similarity works on partial vectors too.
norms = np.linalg.norm(np.nan_to_num(Xs), axis=1, keepdims=True)
Xs = Xs / np.where(norms == 0, 1, norms)

def vec(row):
    return json.dumps([None if np.isnan(v) else round(v, 6) for v in row])

out = df.copy()  # exact original columns, unmodified
out["embedding"] = [vec(r) for r in Xs]
out.to_csv(OUT, index=False)

# Self-check: row-for-row identical payload + vector column; unit-norm on complete rows.
assert len(out) == len(df) and list(out.columns[:-1]) == list(df.columns)
pd.testing.assert_frame_equal(out[df.columns], df)
complete = ~np.isnan(Xs).any(axis=1)
assert np.allclose(np.linalg.norm(Xs[complete], axis=1), 1, atol=1e-4)
print(f"{OUT}  rows={len(out)} dims={len(feat_cols)} "
      f"hotspots={int(out.is_hotspot.sum())} size_MB={OUT.stat().st_size/1e6:.1f}")
