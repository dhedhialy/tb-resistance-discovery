#!/usr/bin/env python3
"""INH/MXF evaluation of variant-specific ESM-2 (B5v) vs per-residue B5.

For each drug, on the frozen S1 folds (HIGH phenotypes only):
  B5_esm2      max per-residue ESM-2 intolerance over carried positions
  B5v_variant  max (-LLR) over carried scored substitutions
  B7_old       B3 + B4 + B5 + B6 + lineage
  B7v          B3 + B4 + B5v + B6 + lineage
Plus paired cluster-bootstrap deltas (B5v-B5 and B7v-B7_old).

The power rule (>=50 R and >=50 S per fold) is applied; MXF L1/L3 are
report-only. Scored vs skipped cohort variants are logged per gene.

Coding substitutions only (a residue is needed for both B5 and B5v), so this
is not identical to the frozen 52 harness, which also allowed promoter rows.
The B5 vs B5v and B7 vs B7v comparisons are within-script and share inputs.

Usage:
  python3 scripts/96_b5v_eval_multi.py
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
ESM_DIRS = [
    BASE / "analysis" / "results" / "esm2_variant",
    BASE / "analysis" / "results" / "esm2_variant" / "other_genes",
]
OUT = BASE / "analysis" / "results" / "esm2_variant"
FOLDS = ["L1", "L2", "L3", "L4"]
LINEAGE_MARKERS = {
    ("gyrA", "E21Q"), ("gyrA", "G668D"), ("gyrA", "S95T"),
    ("katG", "R463L"),
}
DRUGS = {
    "INH": {"genes": ["katG", "inhA"], "prefix": "inh", "driver": "INH"},
    "MXF": {"genes": ["gyrA", "gyrB"], "prefix": "mxf", "driver": "MXF"},
}


def load_rif():
    path = BASE / "scripts" / "50_rif_baselines.py"
    spec = importlib.util.spec_from_file_location("rif_baselines", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RIF = load_rif()


def main() -> int:
    esm = pd.concat([pd.read_csv(d / "residue_esm2_variant.csv") for d in ESM_DIRS])
    llr = {(g, m): v for g, m, v in zip(esm["gene"], esm["mutation"], esm["llr"])}
    hot = pd.read_csv(
        BASE / "analysis" / "results" / "hotspot_model" / "residue_hotspot_data.csv",
        usecols=["gene", "residue_pos", "esm2_intolerance"])
    intol = {(g, int(p)): v for g, p, v in
             zip(hot["gene"], hot["residue_pos"], hot["esm2_intolerance"])}
    who = pd.read_csv(BASE / "data" / "who" / "who_2021_mutations.csv")
    muts_all = pd.read_parquet(SPLITS / "s3_s4_cohort_mutations.parquet")

    all_rows, all_deltas, coverage = [], [], {}
    for drug, cfg in DRUGS.items():
        genes = cfg["genes"]
        c = pd.read_parquet(
            SPLITS / "s1_lineage_cohort.parquet",
            columns=["UNIQUEID", "subject_id", "s1_fold", "sublineage", "lineage",
                     f"{drug}_BINARY_PHENOTYPE", f"{drug}_PHENOTYPE_QUALITY",
                     f"{drug}_log2_mid"])
        c = c[c[f"{drug}_PHENOTYPE_QUALITY"].eq("HIGH")
              & c[f"{drug}_BINARY_PHENOTYPE"].isin(["R", "S"])
              & c["s1_fold"].isin(FOLDS)].reset_index(drop=True)
        y = (c[f"{drug}_BINARY_PHENOTYPE"] == "R").astype(int).values
        mic = pd.to_numeric(c[f"{drug}_log2_mid"], errors="coerce").values
        subj = pd.Categorical(c["subject_id"]).codes.astype(int)

        m = muts_all[muts_all["GENE"].isin(genes) & muts_all["model_eligible"]
                     & muts_all["UNIQUEID"].isin(set(c["UNIQUEID"]))
                     & muts_all["MUTATION"].notna()
                     & muts_all["is_coding"] & muts_all["residue_pos"].notna()]
        m = m.drop_duplicates(["UNIQUEID", "GENE", "MUTATION"]).copy()
        # Same lineage-marker exclusion as the frozen INH/MXF harness, applied
        # to both B5 and B5v so their comparison is not confounded by markers.
        m = m[[(g, mu) not in LINEAGE_MARKERS
               for g, mu in zip(m["GENE"], m["MUTATION"])]]
        row = {u: i for i, u in enumerate(c["UNIQUEID"])}
        m["row"] = m["UNIQUEID"].map(row)

        pos_keys = sorted(
            {f"{g}:{int(p)}" for g, p in zip(m["GENE"], m["residue_pos"])})
        pcol = {k: i for i, k in enumerate(pos_keys)}
        m["pos_key"] = [f"{g}:{int(p)}" for g, p in
                        zip(m["GENE"], m["residue_pos"])]
        P = sparse.csr_matrix(
            (np.ones(len(m)), (m["row"], m["pos_key"].map(pcol))),
            shape=(len(c), len(pos_keys)))
        P.data[:] = 1.0

        # Catalogue carrier matrix (variant-level, coding only).
        cat = who[who["gene"].isin(genes) & who["pred"].eq("R")
                  & who["drug"].astype(str).str.contains(cfg["driver"], na=False)]
        cat = set(zip(cat["gene"], cat["mutation"]))
        vkeys = sorted({f"{g}:{mu}" for g, mu in zip(m["GENE"], m["MUTATION"])})
        vcol = {k: i for i, k in enumerate(vkeys)}
        V = sparse.csr_matrix(
            (np.ones(len(m)), (m["row"], m["variant_key"].map(vcol)
                               if "variant_key" in m else
                               (m["GENE"] + ":" + m["MUTATION"]).map(vcol))),
            shape=(len(c), len(vkeys)))
        V.data[:] = 1.0
        var_is_cat = np.array([tuple(k.split(":", 1)) in cat for k in vkeys])

        # Coverage among cohort variants.
        cov = m.drop_duplicates(["GENE", "MUTATION"])
        cov["scored"] = [(g, mu) in llr for g, mu in zip(cov["GENE"], cov["MUTATION"])]
        coverage[drug] = {
            g: {"variants": int(len(d)), "scored": int(d["scored"].sum())}
            for g, d in cov.groupby("GENE")
        }

        # B5 old and B5v per isolate.
        m["intol"] = [intol.get((g, int(p)), 0.0)
                      for g, p in zip(m["GENE"], m["residue_pos"])]
        m["disp"] = [-llr.get((g, mu), np.nan)
                     for g, mu in zip(m["GENE"], m["MUTATION"])]
        b5_all = c["UNIQUEID"].map(
            m.groupby("UNIQUEID")["intol"].max()).fillna(0.0).values
        b5v_all = c["UNIQUEID"].map(
            m.dropna(subset=["disp"]).groupby("UNIQUEID")["disp"].max()
        ).fillna(0.0).values
        L = RIF.lineage_onehot(c)

        for fold in FOLDS:
            te = c["s1_fold"].eq(fold).values
            tr = ~te
            tri, tei = np.where(tr)[0], np.where(te)[0]
            y_tr, y_te = y[tri], y[te]
            n_r, n_s = int(y_te.sum()), int(len(y_te) - y_te.sum())
            powered = n_r >= 50 and n_s >= 50

            present = np.asarray(V[tri].sum(axis=0)).ravel() > 0
            cmask = var_is_cat & present
            b3 = (np.asarray(V[:, cmask].max(axis=1).todense()).ravel()
                  if cmask.any() else np.zeros(len(c)))
            rec = RIF.training_position_recurrence(c, P, tri, pos_keys)
            tsub = c.iloc[tri]["sublineage"]
            mr = rec[rec > 0]
            b4_ok = tsub.nunique() >= 2 and len(np.unique(mr)) >= 2
            b4 = (np.asarray(P.multiply(rec).max(axis=1).todense()).ravel()
                  if b4_ok else np.zeros(len(c)))
            pp = np.asarray(P[tri].sum(axis=0)).ravel() > 0
            X6 = P[:, pp]

            Xo = sparse.hstack([RIF.as_col(b3), RIF.as_col(b4),
                                RIF.as_col(b5_all), X6,
                                sparse.csr_matrix(L)], format="csr")
            Xn = sparse.hstack([RIF.as_col(b3), RIF.as_col(b4),
                                RIF.as_col(b5v_all), X6,
                                sparse.csr_matrix(L)], format="csr")
            po = RIF.fit_predict(Xo[tri], y_tr, Xo[tei])
            pn = RIF.fit_predict(Xn[tri], y_tr, Xn[tei])
            p5 = RIF.fit_single_feature(b5_all, tri, tei, y_tr)
            p5v = RIF.fit_single_feature(b5v_all, tri, tei, y_tr)
            for name, p in [("B5_esm2", p5), ("B5v_variant", p5v),
                            ("B7_old", po), ("B7v", pn)]:
                all_rows.append({"drug": drug, "baseline": name, "fold": fold,
                                 "powered": powered, "n_R": n_r, "n_S": n_s,
                                 **RIF.metric_row(y_te, p, mic[tei])})
            for label, a, b in [("B5v-B5", p5v, p5), ("B7v-B7_old", pn, po)]:
                d = RIF.cluster_paired_delta(y_te, a, b, subj[tei], 1000,
                                             RIF.SEED + 31)
                all_deltas.append({"drug": drug, "comparison": label,
                                   "fold": fold, "powered": powered, **d})

    met = pd.DataFrame(all_rows)
    deltas = pd.DataFrame(all_deltas)
    met.to_csv(OUT / "multi_drug_b5v_metrics.csv", index=False)
    deltas.to_csv(OUT / "multi_drug_b5v_deltas.csv", index=False)
    (OUT / "multi_drug_coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8")

    for drug in DRUGS:
        print(f"\n=== {drug} AUROC ===")
        d = met[(met.drug == drug) & met.powered]
        print(d.pivot_table(index="baseline", columns="fold", values="auroc")
              .round(3).to_string())
        print(f"fold mean: "
              f"{d.groupby('baseline')['auroc'].mean().round(3).to_dict()}")
        dd = deltas[(deltas.drug == drug) & deltas.powered]
        print("deltas (powered):")
        print(dd[["comparison", "fold", "delta", "ci_low", "ci_high",
                  "p_delta_le_0"]].round(4).to_string(index=False))
    print("\ncoverage:", json.dumps(coverage))
    return 0


if __name__ == "__main__":
    main()
