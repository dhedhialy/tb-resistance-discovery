#!/usr/bin/env python3
"""MRSA (S. aureus) oxacillin harness: B1-B7 equivalents on cluster folds.

Extends the TB baseline logic to the MRSA arm without pooling metrics across
arms. Folds come from scripts/80_mrsa_cluster_folds.py:
  LOCO folds (primary, cluster-disjoint) and random folds (sensitivity only).

Baseline mapping (documented, since MRSA has no residue-level ESM-2 table):
  B1  training prevalence (constant)
  B2  strain cluster only (one-hot of training clusters)
  B3  curated AMR determinant carrier (PBP2a / beta-lactamase family)
  B4  training-fold cluster recurrence per CDS product (homoplasy proxy)
  B5  NOT APPLICABLE: the TB B5 is per-residue ESM-2 intolerance, which has no
      honest MRSA product-level analog. It is omitted rather than replaced by
      a version that would leak the label.
  B6  CDS product presence one-hot (training products only)
  B7  B3 + B4 + B6 + cluster

Phenotype: oxacillin Resistant/Susceptible only. Genomes with conflicting
rows, Intermediate, NA or Nonsusceptible are excluded. Power rule: >=50 R and
>=50 S per held-out fold, else report-only.

Usage:
  python3 scripts/90_mrsa_baselines.py --folds loco --quick
  python3 scripts/90_mrsa_baselines.py --folds both
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "mrsa"
OUT = BASE / "analysis" / "results" / "mrsa"
DRUG = "oxacillin"
SEED = 42
# Curated oxacillin/beta-lactam determinants (product substrings).
CATALOGUE_PATTERNS = [
    "PBP2a", "penicillin-binding protein 2a", "Beta-lactamase",
    "beta-lactamase", "BlaR1", "BlaI", "MecA", "mecA",
]
BASELINES = [
    "B1_prevalence", "B2_cluster", "B3_catalogue",
    "B4_recurrence", "B6_product", "B7_combined",
]


def load_rif():
    path = BASE / "scripts" / "50_rif_baselines.py"
    spec = importlib.util.spec_from_file_location("rif_baselines", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RIF = load_rif()


def load_phenotype() -> pd.DataFrame:
    amr = pd.read_csv(
        DATA / "bvbrc_saureus_amr_lab.csv", dtype={"genome_id": str},
        low_memory=False,
    )
    d = amr[amr["antibiotic"] == DRUG].copy()
    d["phen"] = d["resistant_phenotype"].map({
        "Resistant": "R", "Susceptible": "S",
    })
    per = d.dropna(subset=["phen"]).groupby("genome_id")["phen"].agg(
        lambda s: "".join(sorted(set(s)))
    )
    # Keep genomes with exactly one phenotype class.
    clean = per[per.isin(["R", "S"])]
    out = clean.reset_index().rename(columns={"phen": "y_label"})
    out["y"] = (out["y_label"] == "R").astype(int)
    return out


def load_products(genome_ids: set[str]) -> tuple[sparse.csr_matrix,
                                                  list[str], dict[str, int]]:
    rows: dict[str, set[str]] = {}
    with pd.read_csv(
        DATA / "bvbrc_saureus_features.csv.gz",
        usecols=["genome_id", "feature_type", "product"],
        dtype=str, chunksize=1_000_000, low_memory=False,
    ) as reader:
        for chunk in reader:
            chunk = chunk[
                (chunk["feature_type"] == "CDS")
                & chunk["genome_id"].isin(genome_ids)
            ]
            for gid, prod in zip(chunk["genome_id"], chunk["product"]):
                if isinstance(prod, str) and prod:
                    rows.setdefault(gid, set()).add(prod)
    products = sorted(set().union(*rows.values())) if rows else []
    col = {p: i for i, p in enumerate(products)}
    ids = sorted(rows)
    data, rr, cc = [], [], []
    for r, gid in enumerate(ids):
        for prod in rows[gid]:
            rr.append(r)
            cc.append(col[prod])
            data.append(1.0)
    X = sparse.csr_matrix(
        (data, (rr, cc)), shape=(len(ids), len(products))
    )
    return X, products, {g: i for i, g in enumerate(ids)}


def product_recurrence_groups(
    P: sparse.csr_matrix, groups: np.ndarray, train_idx: np.ndarray,
) -> np.ndarray:
    """Distinct training strain clusters per product column."""
    sub = groups[train_idx]
    coo = P[train_idx].tocoo()
    if len(coo.row) == 0:
        return np.zeros(P.shape[1])
    df = pd.DataFrame({"pos": coo.col, "grp": sub[coo.row]})
    rec = df.groupby("pos")["grp"].nunique()
    return rec.reindex(range(P.shape[1]), fill_value=0).values.astype(float)


def run(folds_col: str, args) -> dict:
    phen = load_phenotype()
    folds = pd.read_parquet(DATA / "folds" / "mrsa_folds.parquet")
    cohort = phen.merge(
        folds[["genome_id", "cluster_id", folds_col]],
        on="genome_id", how="inner",
    ).reset_index(drop=True)
    fold_names = sorted(cohort[folds_col].unique())
    if args.quick:
        fold_names = fold_names[:1]
    n_boot = 50 if args.quick else args.n_boot
    n_perm = 10 if args.quick else args.n_perm

    P_f, products, id_row = load_products(set(cohort["genome_id"]))
    # Align product rows to cohort order.
    order = np.array([id_row.get(g, -1) for g in cohort["genome_id"]])
    keep = order >= 0
    cohort = cohort[keep].reset_index(drop=True)
    P = P_f[order[keep]]

    cluster_codes = pd.Categorical(cohort["cluster_id"]).codes
    L = pd.get_dummies(pd.Categorical(cohort["cluster_id"])).values.astype(float)
    y_all = cohort["y"].values
    groups = np.arange(len(cohort))  # one bootstrap unit per genome

    cat_cols = [
        j for j, p in enumerate(products)
        if any(pat.lower() in p.lower() for pat in CATALOGUE_PATTERNS)
    ]
    print(f"\n########## MRSA {DRUG} ({folds_col}) ##########")
    print(f"  cohort {len(cohort)} genomes, {len(fold_names)} folds; "
          f"R {int(y_all.sum())} / S {int((1 - y_all).sum())}")
    print(f"  products {len(products)}; catalogue columns {len(cat_cols)}")

    metric_rows, delta_rows, perm_store = [], [], {}
    oof = {b: np.full(len(cohort), np.nan) for b in BASELINES}
    fold_power = {}

    for fold in fold_names:
        test_mask = cohort[folds_col].eq(fold).values
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        y_train, y_test = y_all[train_idx], y_all[test_idx]
        n_r, n_s = int(y_test.sum()), int(len(y_test) - y_test.sum())
        powered = bool(n_r >= 50 and n_s >= 50)
        fold_power[fold] = {"n_R": n_r, "n_S": n_s, "powered": powered}
        print(f"\n=== held-out {fold} ===")
        print(f"  train {len(train_idx)} | test {len(test_idx)} "
              f"({n_r} R / {n_s} S) powered={powered}")

        b1 = np.full(len(test_idx), y_train.mean())

        train_clusters = sorted(set(cluster_codes[train_idx]))
        L_tr = L[:, train_clusters]
        b2 = RIF.fit_predict(
            sparse.csr_matrix(L_tr[train_idx]), y_train,
            sparse.csr_matrix(L_tr[test_idx]),
        )

        if cat_cols:
            present = [
                j for j in cat_cols
                if P[train_idx, j].nnz > 0
            ]
        else:
            present = []
        b3_all = (
            np.asarray(P[:, present].max(axis=1).todense()).ravel()
            if present else np.zeros(len(cohort))
        )
        b3 = RIF.fit_single_feature(b3_all, train_idx, test_idx, y_train)

        rec = product_recurrence_groups(P, cluster_codes, train_idx)
        mutated = rec[rec > 0]
        b4_defined = (
            len(train_clusters) >= 2 and len(np.unique(mutated)) >= 2
        )
        if b4_defined:
            b4_all = np.asarray(P.multiply(rec).max(axis=1).todense()).ravel()
            b4 = RIF.fit_single_feature(b4_all, train_idx, test_idx, y_train)
        else:
            b4_all = np.zeros(len(cohort))
            b4 = np.full(len(test_idx), y_train.mean())
        fold_power[fold]["b4_defined"] = bool(b4_defined)

        train_present = np.asarray(P[train_idx].sum(axis=0)).ravel() > 0
        X6 = P[:, train_present]
        b6 = RIF.fit_predict(X6[train_idx], y_train, X6[test_idx])

        X7 = sparse.hstack([
            RIF.as_col(b3_all), RIF.as_col(b4_all), X6,
            sparse.csr_matrix(L_tr),
        ], format="csr")
        b7 = RIF.fit_predict(X7[train_idx], y_train, X7[test_idx])

        scores = {
            "B1_prevalence": b1, "B2_cluster": b2, "B3_catalogue": b3,
            "B4_recurrence": b4 if b4_defined else np.full(len(test_idx), np.nan),
            "B6_product": b6, "B7_combined": b7,
        }
        for b, s in scores.items():
            oof[b][test_idx] = s

        for b, s in scores.items():
            d = s[np.isfinite(s)]
            yv = y_test[np.isfinite(s)]
            if len(np.unique(s[np.isfinite(s)])) < 2:
                metric_rows.append({
                    "drug": DRUG, "foldset": folds_col, "baseline": b,
                    "fold": fold, "powered": powered, "n": len(y_test),
                    "auroc": np.nan,
                })
                continue
            metric_rows.append({
                "drug": DRUG, "foldset": folds_col, "baseline": b,
                "fold": fold, "powered": powered,
                **RIF.metric_row(yv, d, np.full(len(d), np.nan)),
            })
            print(f"  {b:15s} AUROC {roc_auc_score(yv, d):.3f}")

        for b in BASELINES:
            if b in ("B7_combined", "B4_recurrence") and not (
                b != "B4_recurrence" or b4_defined
            ):
                continue
            if b == "B7_combined" or not np.isfinite(scores[b]).all():
                continue
            dd = RIF.cluster_paired_delta(
                y_test, scores["B7_combined"], scores[b], groups[test_idx],
                n_boot, SEED + 11,
            )
            delta_rows.append({
                "drug": DRUG, "foldset": folds_col, "fold": fold,
                "baseline": b, "powered": powered, **dd,
            })

        if n_perm > 0:
            obs = roc_auc_score(y_test, b7)
            rng = np.random.default_rng(SEED + 100)
            null = []
            for _ in range(n_perm):
                yp = rng.permutation(y_train)
                sp = RIF.fit_predict(X7[train_idx], yp, X7[test_idx])
                null.append(float(roc_auc_score(y_test, sp)))
            null = np.asarray(null)
            perm_store[fold] = {
                "observed_auroc": float(obs),
                "null_mean": float(null.mean()),
                "null_q95": float(np.percentile(null, 95)),
                "p_unmatched": float((np.sum(null >= obs) + 1) / (len(null) + 1)),
                "n_perm": int(len(null)),
            }
            print(f"  B7 permutation: null mean {null.mean():.3f}, "
                  f"p={perm_store[fold]['p_unmatched']:.4f}")

    metrics = pd.DataFrame(metric_rows)
    deltas = pd.DataFrame(delta_rows)
    tag = f"{DRUG}_{folds_col}"
    metrics.to_csv(OUT / f"{tag}_metrics.csv", index=False)
    deltas.to_csv(OUT / f"{tag}_deltas.csv", index=False)
    (OUT / f"{tag}_permutation.json").write_text(
        json.dumps(perm_store, indent=2), encoding="utf-8"
    )
    summary = (
        metrics[metrics["powered"] & metrics["auroc"].notna()]
        .groupby("baseline")["auroc"].agg(["mean", "min", "max", "count"])
        .round(3).to_string()
    )
    print(f"\n=== {tag} fold summary (powered, defined) ===\n{summary}")
    manifest = {
        "drug": DRUG, "foldset": folds_col, "folds": fold_names,
        "n_boot": n_boot, "n_perm": n_perm,
        "fold_power": fold_power,
        "script_sha256": RIF.sha256_file(Path(__file__)),
        "inputs": {
            "bvbrc_saureus_amr_lab.csv": RIF.sha256_file(
                DATA / "bvbrc_saureus_amr_lab.csv"),
            "bvbrc_saureus_features.csv.gz": RIF.sha256_file(
                DATA / "bvbrc_saureus_features.csv.gz"),
            "mrsa_folds.parquet": RIF.sha256_file(
                DATA / "folds" / "mrsa_folds.parquet"),
        },
        "notes": [
            "B5 omitted: no honest MRSA product-level analog of per-residue "
            "ESM-2 intolerance.",
            "B3 is a curated beta-lactam determinant carrier, not the TB WHO "
            "catalogue.",
            "Phenotypes with conflicting rows, Intermediate or NA excluded.",
            "Random folds are a sensitivity check, not a primary split.",
        ],
    }
    (OUT / f"{tag}_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return {"metrics": metrics, "deltas": deltas}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", choices=["loco", "random", "both"], default="both")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {"loco": "loco_fold", "random": "random_fold"}
    for name in (["loco", "random"] if args.folds == "both" else [args.folds]):
        run(sets[name], args)


if __name__ == "__main__":
    main()
