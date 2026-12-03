#!/usr/bin/env python3
"""Targeted robustness/transfer checks (Step 2, then freeze).

A. Within-rpoB RIF -> RFB transfer.
   For each S1 fold, build the B7 union from rpoB variants, train on RIF
   labels in the training folds, and evaluate on held-out RFB labels. A
   native RFB-trained B7 on the same fold is the reference. Paired cluster
   bootstrap delta (transfer - native). RFB power rule applied.

B. Gene-agnostic S3 variant check (descriptive).
   Variant-level WHO labels (R vs S; U excluded) split by the frozen S3 role.
   Features carry no gene identity: residue position, promoter flag, and
   variant ESM-2 LLR where scored (plus a has_LLR flag). A logistic model is
   trained on TRAIN_GENE variants and evaluated on TEST_HELDOUT_GENE
   variants. The held-out pool is tiny (18 R / 13 S), so this is reported as
   descriptive, not a powered AUROC.

Usage:
  python3 scripts/98_transfer_checks.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1]
SPLITS = BASE / "splits" / "tb_v1"
OUT = BASE / "analysis" / "results" / "transfer_checks"
FOLDS = ["L1", "L2", "L3", "L4"]


def load_rif():
    path = BASE / "scripts" / "50_rif_baselines.py"
    spec = importlib.util.spec_from_file_location("rif_baselines", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RIF = load_rif()


def rpoB_union(c: pd.DataFrame, m: pd.DataFrame, b5_all: np.ndarray,
               lineage: np.ndarray, tri: np.ndarray):
    """B3 + B4(guarded) + B5 + B6 + lineage, built from training folds only."""
    row = {u: i for i, u in enumerate(c["UNIQUEID"])}
    mm = m.copy()
    mm["row"] = mm["UNIQUEID"].map(row)
    pos_keys = sorted(mm["feature_key"].unique())
    pcol = {k: i for i, k in enumerate(pos_keys)}
    P = sparse.csr_matrix(
        (np.ones(len(mm)), (mm["row"], mm["feature_key"].map(pcol))),
        shape=(len(c), len(pos_keys)))
    P.data[:] = 1.0
    vkeys = sorted(mm["variant_key"].unique())
    vcol = {k: i for i, k in enumerate(vkeys)}
    V = sparse.csr_matrix(
        (np.ones(len(mm)), (mm["row"], mm["variant_key"].map(vcol))),
        shape=(len(c), len(vkeys)))
    V.data[:] = 1.0
    who = pd.read_csv(BASE / "data" / "who" / "who_2021_mutations.csv")
    who = who[who["gene"].eq("rpoB") & who["pred"].eq("R")
              & who["drug"].astype(str).str.contains("RIF", na=False)]
    cat = set(zip(who["gene"], who["mutation"]))
    is_cat = np.array([tuple(k.split(":", 1)) in cat for k in vkeys])

    present = np.asarray(V[tri].sum(axis=0)).ravel() > 0
    cmask = is_cat & present
    b3 = (np.asarray(V[:, cmask].max(axis=1).todense()).ravel()
          if cmask.any() else np.zeros(len(c)))
    rec = RIF.training_position_recurrence(c, P, tri, pos_keys)
    tsub = c.iloc[tri]["sublineage"]
    mr = rec[rec > 0]
    b4 = (np.asarray(P.multiply(rec).max(axis=1).todense()).ravel()
          if tsub.nunique() >= 2 and len(np.unique(mr)) >= 2
          else np.zeros(len(c)))
    pp = np.asarray(P[tri].sum(axis=0)).ravel() > 0
    X6 = P[:, pp]
    X = sparse.hstack([RIF.as_col(b3), RIF.as_col(b4), RIF.as_col(b5_all),
                       X6, sparse.csr_matrix(lineage)], format="csr")
    return X


def part_a() -> list[dict]:
    c = pd.read_parquet(
        SPLITS / "s1_lineage_cohort.parquet",
        columns=["UNIQUEID", "subject_id", "s1_fold", "sublineage", "lineage",
                 "RIF_BINARY_PHENOTYPE", "RIF_PHENOTYPE_QUALITY",
                 "RFB_BINARY_PHENOTYPE", "RFB_PHENOTYPE_QUALITY"])
    c = c[c["s1_fold"].isin(FOLDS)].reset_index(drop=True)
    rif_ok = (c["RIF_PHENOTYPE_QUALITY"].eq("HIGH")
              & c["RIF_BINARY_PHENOTYPE"].isin(["R", "S"]))
    rfb_ok = (c["RFB_PHENOTYPE_QUALITY"].eq("HIGH")
              & c["RFB_BINARY_PHENOTYPE"].isin(["R", "S"]))
    y_rif = (c["RIF_BINARY_PHENOTYPE"] == "R").astype(int).values
    y_rfb = (c["RFB_BINARY_PHENOTYPE"] == "R").astype(int).values

    m = pd.read_parquet(SPLITS / "s3_s4_cohort_mutations.parquet")
    m = m[m["GENE"].eq("rpoB") & m["model_eligible"] & m["is_coding"]
          & m["residue_pos"].notna()
          & m["UNIQUEID"].isin(set(c["UNIQUEID"])) & m["MUTATION"].notna()].copy()
    m = m.drop_duplicates(["UNIQUEID", "MUTATION"])
    m["feature_key"] = m["GENE"] + ":" + m["residue_pos"].astype(int).astype(str)
    m["variant_key"] = m["GENE"] + ":" + m["MUTATION"]

    hot = pd.read_csv(
        BASE / "analysis" / "results" / "hotspot_model" / "residue_hotspot_data.csv",
        usecols=["gene", "residue_pos", "esm2_intolerance"])
    hot = hot[hot["gene"].eq("rpoB")]
    intol = dict(zip(hot["residue_pos"].astype(int), hot["esm2_intolerance"]))
    m["intol"] = [intol.get(int(p), 0.0) for p in m["residue_pos"]]
    b5 = c["UNIQUEID"].map(m.groupby("UNIQUEID")["intol"].max()).fillna(0.0).values
    L = RIF.lineage_onehot(c)
    subj = pd.Categorical(c["subject_id"]).codes.astype(int)

    rows = []
    for fold in FOLDS:
        te = c["s1_fold"].eq(fold).values
        tri = np.where(~te)[0]
        tei = np.where(te)[0]
        rfb_test = rfb_ok.values[tei]
        if rfb_test.sum() < 20 or len(np.unique(y_rfb[tei][rfb_test])) < 2:
            continue
        X = rpoB_union(c, m, b5, L, tri)
        tr = tri[rif_ok.values[tri]]
        p_transfer = RIF.fit_predict(X[tr], y_rif[tr], X[tei[rfb_test]])
        trb = tri[rfb_ok.values[tri]]
        p_native = RIF.fit_predict(X[trb], y_rfb[trb], X[tei[rfb_test]])
        yt = y_rfb[tei][rfb_test]
        nr, ns = int(yt.sum()), int(len(yt) - yt.sum())
        d = RIF.cluster_paired_delta(
            yt, p_transfer, p_native, subj[tei[rfb_test]], 1000, RIF.SEED + 41)
        rows.append({
            "fold": fold, "n_R": nr, "n_S": ns,
            "powered": bool(nr >= 50 and ns >= 50),
            "auroc_transfer": roc_auc_score(yt, p_transfer),
            "auroc_native": roc_auc_score(yt, p_native),
            **{f"delta_{k}": v for k, v in d.items()},
        })
        print(f"  {fold}: RFB {nr}R/{ns}S | transfer "
              f"{rows[-1]['auroc_transfer']:.3f} vs native "
              f"{rows[-1]['auroc_native']:.3f} | d "
              f"{d['delta']:+.3f} [{d['ci_low']:+.3f},{d['ci_high']:+.3f}]")
    return rows


def part_b() -> dict:
    s2 = pd.read_parquet(SPLITS / "s2_mutation_labels.parquet")
    v = pd.read_parquet(SPLITS / "s3_s4_variants.parquet",
                        columns=["GENE", "MUTATION", "s3_role"])
    d = s2.merge(v, left_on=["gene", "mutation"],
                 right_on=["GENE", "MUTATION"], how="inner")
    d = d[d["pred"].isin(["R", "S"])].drop_duplicates(["gene", "mutation"])
    esm = pd.concat([
        pd.read_csv(BASE / "analysis" / "results" / "esm2_variant"
                    / "residue_esm2_variant.csv"),
        pd.read_csv(BASE / "analysis" / "results" / "esm2_variant"
                    / "other_genes" / "residue_esm2_variant.csv"),
    ])
    llr = {(g, mu): val for g, mu, val in
           zip(esm["gene"], esm["mutation"], esm["llr"])}
    d = d.drop_duplicates(["gene", "mutation", "s3_role"]).reset_index(drop=True)
    d["y"] = (d["pred"] == "R").astype(int)
    d["pos"] = pd.to_numeric(d["residue_pos"], errors="coerce").fillna(0)
    d["llr"] = [llr.get((g, mu), 0.0) for g, mu in zip(d["gene"], d["mutation"])]
    d["has_llr"] = [(g, mu) in llr for g, mu in zip(d["gene"], d["mutation"])]
    feats = ["pos", "llr", "has_llr"]
    tr = d[d["s3_role"] == "TRAIN_GENE"]
    te = d[d["s3_role"] == "TEST_HELDOUT_GENE"]
    out = {
        "train_n": int(len(tr)), "train_R": int(tr["y"].sum()),
        "test_n": int(len(te)), "test_R": int(te["y"].sum()),
        "test_genes": sorted(te["gene"].unique().tolist()),
    }
    if len(te) >= 10 and te["y"].nunique() == 2:
        pipe = make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000))
        pipe.fit(tr[feats], tr["y"])
        p = pipe.predict_proba(te[feats])[:, 1]
        out["auroc_test"] = float(roc_auc_score(te["y"], p))
    out["note"] = ("descriptive only: held-out pool is tiny and gene-imbalanced"
                   if len(te) < 100 else "held-out pool usable")
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== A. RIF -> RFB transfer (rpoB, B7 union) ===")
    a = pd.DataFrame(part_a())
    a.to_csv(OUT / "rif_to_rfb.csv", index=False)
    print("\n=== B. gene-agnostic S3 variant check ===")
    b = part_b()
    (OUT / "s3_gene_agnostic.json").write_text(
        json.dumps(b, indent=2), encoding="utf-8")
    print(json.dumps(b, indent=2))
    return 0


if __name__ == "__main__":
    main()
