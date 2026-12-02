#!/usr/bin/env python3
"""Evaluate variant-specific ESM-2 (B5v) against the frozen RIF baselines.

B5v per isolate = max over carried rpoB substitutions of (-LLR), with LLR from
scripts/93_variant_esm2.py. Isolates with no scored substitution get 0.0.

Comparisons on the frozen S1 folds (HIGH RIF phenotypes):
  B5_esm2     per-residue intolerance max (frozen B5)
  B5v_variant variant-specific disruption max (this upgrade)
  B7_combined frozen combined baseline (from its predictions parquet)
  B7v         frozen B7 with B5 replaced by B5v (same XGBoost config)

No folds, labels, or thresholds are changed. The only new input is B5v.

Usage:
  python3 scripts/94_b5v_eval.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

BASE = Path(__file__).resolve().parents[1]
SPLITS = BASE / "splits" / "tb_v1"
OUT = BASE / "analysis" / "results" / "esm2_variant"
FOLDS = ["L1", "L2", "L3", "L4"]


def load_rif():
    path = BASE / "scripts" / "50_rif_baselines.py"
    spec = importlib.util.spec_from_file_location("rif_baselines", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RIF = load_rif()


def main() -> int:
    c = pd.read_parquet(
        SPLITS / "s1_lineage_cohort.parquet",
        columns=["UNIQUEID", "subject_id", "s1_fold", "lineage",
                 "RIF_BINARY_PHENOTYPE", "RIF_PHENOTYPE_QUALITY",
                 "RIF_log2_mid"],
    )
    c = c[
        c["RIF_PHENOTYPE_QUALITY"].eq("HIGH")
        & c["RIF_BINARY_PHENOTYPE"].isin(["R", "S"])
        & c["s1_fold"].isin(FOLDS)
    ].reset_index(drop=True)
    y = (c["RIF_BINARY_PHENOTYPE"] == "R").astype(int).values
    mic = pd.to_numeric(c["RIF_log2_mid"], errors="coerce").values

    esm = pd.read_csv(OUT / "residue_esm2_variant.csv")
    esm = esm[esm["gene"].eq("rpoB")]
    llr = {
        (g, m): v for g, m, v in
        zip(esm["gene"], esm["mutation"], esm["llr"])
    }

    muts = pd.read_parquet(
        SPLITS / "s3_s4_cohort_mutations.parquet",
        columns=["UNIQUEID", "GENE", "MUTATION", "model_eligible"],
    )
    muts = muts[
        muts["GENE"].eq("rpoB") & muts["model_eligible"]
        & muts["UNIQUEID"].isin(set(c["UNIQUEID"]))
    ].drop_duplicates(["UNIQUEID", "GENE", "MUTATION"])
    muts["disruption"] = [
        -llr.get((g, m), np.nan)
        for g, m in zip(muts["GENE"], muts["MUTATION"])
    ]
    total = muts.dropna(subset=["disruption"]).groupby("UNIQUEID")["disruption"].max()
    b5v_all = c["UNIQUEID"].map(total).fillna(0.0).values

    hotspot = pd.read_csv(
        BASE / "analysis" / "results" / "hotspot_model" / "residue_hotspot_data.csv",
        usecols=["gene", "residue_pos", "esm2_intolerance"],
    )
    hotspot = hotspot[hotspot["gene"].eq("rpoB")]
    intol = dict(zip(hotspot["residue_pos"].astype(int),
                     hotspot["esm2_intolerance"]))
    coding = muts[muts["MUTATION"].str.match(r"^[A-Z]\d+[A-Z]$")].copy()
    coding["pos"] = coding["MUTATION"].str.extract(r"^[A-Z](\d+)[A-Z]$")[0].astype(int)
    coding["intol"] = coding["pos"].map(intol).fillna(0.0)
    b5_all = c["UNIQUEID"].map(
        coding.groupby("UNIQUEID")["intol"].max()
    ).fillna(0.0).values

    frozen = pd.read_parquet(
        BASE / "analysis" / "results" / "tb_v1" / "rif_baselines"
        / "rif_baseline_predictions.parquet"
    )
    b7 = frozen[frozen["baseline"].eq("B7_combined")].set_index("UNIQUEID")["score"]
    b7_all = c["UNIQUEID"].map(b7).values

    L = RIF.lineage_onehot(c)
    rows = []
    for fold in FOLDS:
        te = c["s1_fold"].eq(fold).values
        tr = ~te
        y_tr, y_te = y[tr], y[te]
        for name, feat in [("B5_esm2", b5_all), ("B5v_variant", b5v_all)]:
            p = RIF.fit_single_feature(feat, np.where(tr)[0],
                                       np.where(te)[0], y_tr)
            rows.append({"baseline": name, "fold": fold,
                         **RIF.metric_row(y_te, p, mic[te])})
        X = sparse.hstack([
            sparse.csr_matrix(L),
            RIF.as_col(b5v_all),
        ], format="csr")
        p = RIF.fit_predict(X[tr], y_tr, X[te])
        rows.append({"baseline": "B7v_lineage_b5v", "fold": fold,
                     **RIF.metric_row(y_te, p, mic[te])})
        rows.append({"baseline": "B7_combined(frozen)", "fold": fold,
                     **RIF.metric_row(y_te, b7_all[te], mic[te])})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "b5v_eval.csv", index=False)
    piv = df.pivot(index="baseline", columns="fold", values="auroc")
    print(piv.round(3).to_string())
    print("\nfold mean:")
    print(df.groupby("baseline")["auroc"].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    main()
