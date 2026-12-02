#!/usr/bin/env python3
"""Full union swap on RIF: B7 with B5 replaced by variant-specific ESM-2.

Two fixed unions, same folds and XGBoost config:
  B7_old = B3 + B4 + B5(per-residue) + B6 + lineage
  B7v    = B3 + B4 + B5v(variant-specific) + B6 + lineage

Reports per-fold AUROC/AUPRC/rho and the paired subject-cluster bootstrap
delta (B7v - B7_old). Nothing is tuned; only the B5 column changes.

Usage:
  python3 scripts/95_union_swap.py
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


def gene_matrix(m: pd.DataFrame):
    m = m.copy()
    m["feature_pos"] = np.where(
        m["is_coding"] & m["residue_pos"].notna(), m["residue_pos"], m["POSITION"]
    )
    m = m[m["feature_pos"].notna()].copy()
    m["feature_pos"] = m["feature_pos"].astype(float)
    m["feature_key"] = m["GENE"] + ":" + m["feature_pos"].map(lambda x: f"{x:g}")
    m["variant_key"] = m["GENE"] + ":" + m["MUTATION"].astype(str)
    return m


def main() -> int:
    c = pd.read_parquet(
        SPLITS / "s1_lineage_cohort.parquet",
        columns=["UNIQUEID", "subject_id", "s1_fold", "sublineage", "lineage",
                 "RIF_BINARY_PHENOTYPE", "RIF_PHENOTYPE_QUALITY", "RIF_log2_mid"],
    )
    c = c[
        c["RIF_PHENOTYPE_QUALITY"].eq("HIGH")
        & c["RIF_BINARY_PHENOTYPE"].isin(["R", "S"])
        & c["s1_fold"].isin(FOLDS)
    ].reset_index(drop=True)
    y = (c["RIF_BINARY_PHENOTYPE"] == "R").astype(int).values
    mic = pd.to_numeric(c["RIF_log2_mid"], errors="coerce").values
    subj = pd.Categorical(c["subject_id"]).codes.astype(int)

    m = pd.read_parquet(SPLITS / "s3_s4_cohort_mutations.parquet")
    m = m[
        m["GENE"].eq("rpoB") & m["model_eligible"] & m["is_coding"]
        & m["residue_pos"].notna()
        & m["UNIQUEID"].isin(set(c["UNIQUEID"])) & m["MUTATION"].notna()
    ].drop_duplicates(["UNIQUEID", "MUTATION"])
    m = gene_matrix(m)
    row = {u: i for i, u in enumerate(c["UNIQUEID"])}
    m["row"] = m["UNIQUEID"].map(row)

    var_keys = sorted(m["variant_key"].unique())
    pos_keys = sorted(m["feature_key"].unique())
    vcol = {k: i for i, k in enumerate(var_keys)}
    pcol = {k: i for i, k in enumerate(pos_keys)}
    V = sparse.csr_matrix(
        (np.ones(len(m)), (m["row"], m["variant_key"].map(vcol))),
        shape=(len(c), len(var_keys)))
    P = sparse.csr_matrix(
        (np.ones(len(m)), (m["row"], m["feature_key"].map(pcol))),
        shape=(len(c), len(pos_keys)))
    V.data[:] = 1.0
    P.data[:] = 1.0

    esm = pd.read_csv(OUT / "residue_esm2_variant.csv")
    esm = esm[esm["gene"].eq("rpoB")]
    llr = dict(zip(esm["mutation"], esm["llr"]))
    mut_disp = (-m["MUTATION"].map(llr)).fillna(0.0)
    b5v_all = np.zeros(len(c))
    for r, d in mut_disp.groupby(m["row"]):
        b5v_all[int(r)] = d.max()

    hot = pd.read_csv(
        BASE / "analysis" / "results" / "hotspot_model" / "residue_hotspot_data.csv",
        usecols=["gene", "residue_pos", "esm2_intolerance"])
    hot = hot[hot["gene"].eq("rpoB")]
    intol = dict(zip(hot["residue_pos"].astype(int), hot["esm2_intolerance"]))
    pos_intol = np.array([
        intol.get(int(float(k.split(":")[1])), 0.0)
        if float(k.split(":")[1]) == int(float(k.split(":")[1])) else 0.0
        for k in pos_keys])
    b5old_all = np.asarray(P.multiply(pos_intol).max(axis=1).todense()).ravel()

    who = pd.read_csv(BASE / "data" / "who" / "who_2021_mutations.csv")
    who = who[
        who["gene"].eq("rpoB") & who["pred"].eq("R")
        & who["drug"].astype(str).str.contains("RIF", na=False)
    ].drop_duplicates(["gene", "mutation"])
    cat = {(g, mu) for g, mu in zip(who["gene"], who["mutation"])}
    var_is_cat = np.array(
        [tuple(k.split(":", 1)) in cat for k in var_keys])

    L = RIF.lineage_onehot(c)
    rows, deltas = [], []
    for fold in FOLDS:
        te = c["s1_fold"].eq(fold).values
        tr = ~te
        tri, tei = np.where(tr)[0], np.where(te)[0]
        y_tr, y_te = y[tri], y[te]

        present = np.asarray(V[tri].sum(axis=0)).ravel() > 0
        cmask = var_is_cat & present
        b3_all = (np.asarray(V[:, cmask].max(axis=1).todense()).ravel()
                  if cmask.any() else np.zeros(len(c)))
        rec = RIF.training_position_recurrence(c, P, tri, pos_keys)
        # Same guard as the frozen harness: if the training folds have fewer
        # than two distinct sublineages, recurrence degenerates to an
        # any-mutation indicator, so B4 is zeroed instead.
        train_sub = c.iloc[tri]["sublineage"]
        mutated_rec = rec[rec > 0]
        b4_defined = (
            train_sub.nunique() >= 2 and len(np.unique(mutated_rec)) >= 2
        )
        if b4_defined:
            b4_all = np.asarray(P.multiply(rec).max(axis=1).todense()).ravel()
        else:
            b4_all = np.zeros(len(c))
        pos_present = np.asarray(P[tri].sum(axis=0)).ravel() > 0
        X6 = P[:, pos_present]

        Xo = sparse.hstack([RIF.as_col(b3_all), RIF.as_col(b4_all),
                            RIF.as_col(b5old_all), X6,
                            sparse.csr_matrix(L)], format="csr")
        Xn = sparse.hstack([RIF.as_col(b3_all), RIF.as_col(b4_all),
                            RIF.as_col(b5v_all), X6,
                            sparse.csr_matrix(L)], format="csr")
        po = RIF.fit_predict(Xo[tri], y_tr, Xo[tei])
        pn = RIF.fit_predict(Xn[tri], y_tr, Xn[tei])
        for name, p in [("B7_old", po), ("B7v", pn)]:
            rows.append({"baseline": name, "fold": fold,
                         **RIF.metric_row(y_te, p, mic[tei])})
        d = RIF.cluster_paired_delta(
            y_te, pn, po, subj[tei], 1000, RIF.SEED + 21)
        deltas.append({"fold": fold, **d})

    df = pd.DataFrame(rows)
    dd = pd.DataFrame(deltas)
    df.to_csv(OUT / "union_swap_metrics.csv", index=False)
    dd.to_csv(OUT / "union_swap_deltas.csv", index=False)
    print(df.pivot(index="baseline", columns="fold", values="auroc").round(3).to_string())
    print("\nfold mean AUROC:")
    print(df.groupby("baseline")["auroc"].mean().round(4).to_string())
    print("\npaired delta (B7v - B7_old):")
    print(dd[["fold", "delta", "ci_low", "ci_high", "p_delta_le_0"]]
          .round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    main()
