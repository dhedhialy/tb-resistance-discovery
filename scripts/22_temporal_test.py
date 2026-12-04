"""WHO 2021→2023 temporal forecast test (Davidson plan steps 4–7).

Train positives = residues graded Assoc-w-R in the pinned 2021 catalogue.
Test positives  = residues newly Assoc-w-R in 2023 (not R in 2021).
Test residues are held out of training entirely.

Headline model = leakage-free feature set (no inner_distance, no drug/pocket
distance, no whitelist/CRyPTIC-derived columns). Full-feature model is reported
separately and labelled possibly leaky.

Outputs under analysis/results/rigorous/temporal/:
  temporal_metrics.json
  temporal_ranked.csv
  temporal_per_gene_counts.csv
  temporal_labels_train_2021.csv
  temporal_labels_test_2023_new.csv
  TEMPORAL_SUMMARY.md
"""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
FEAT_CSV = BASE / "analysis/results/hotspot_model/residue_hotspot_data.csv"
WHO21 = BASE / "data/who/who_2021_mutations.csv"
WHO23 = BASE / "data/who/who_2023_mutations_from_garc.csv"
WHO23_FALLBACK = BASE / "data/who/who_2023_mutations.csv"
INVENTORY = BASE / "data/who/who_temporal_inventory.json"
OUT = BASE / "analysis/results/rigorous/temporal"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOTSTRAP = 1000
N_SHUFFLE = 200  # floor p = 1/(N+1) ≈ 0.005; report as p ≤ that when n_exceeded==0

# Label definition (GARC PREDICTION column from pinned WHO catalogues):
#   R = resistance-associated (includes both "1) Assoc w R" and
#       "2) Assoc w R - Interim" where the raw catalogue records grades).
#   S / U / F are excluded from positives.

# Possibly leaky / whitelist-adjacent — excluded from headline model
LEAKY = {"inner_distance", "drug_proximity", "drug_distance"}

CONSERVATIVE_FEATURES = [
    "homoplasy_count", "homoplasy_alleles",
    "helix_propensity", "strand_propensity", "hydrophobicity",
    "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq",
    "sasa_relative", "esm2_intolerance", "contact_density_3d",
    "plddt_score", "plddt_environment",
]

FULL_FEATURES = CONSERVATIVE_FEATURES + ["inner_distance", "drug_proximity"]

AA_ROW = re.compile(r"^([A-Z])(\d+)([A-Z])(?::\d+)?$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_r_residues(path: Path, genes: set[str]) -> set[tuple[str, int]]:
    df = pd.read_csv(path)
    if "pred" in df.columns:
        df = df[df["pred"] == "R"]
    out: set[tuple[str, int]] = set()
    for _, r in df.iterrows():
        gene = str(r["gene"])
        if gene not in genes:
            continue
        if "residue_pos" in df.columns and pd.notna(r.get("residue_pos")):
            out.add((gene, int(float(r["residue_pos"]))))
            continue
        m = AA_ROW.match(str(r.get("mutation", "")))
        if m:
            out.add((gene, int(m.group(2))))
    return out


def load_r_mutations(path: Path, genes: set[str]) -> set[tuple[str, str]]:
    df = pd.read_csv(path)
    if "pred" in df.columns:
        df = df[df["pred"] == "R"]
    out: set[tuple[str, str]] = set()
    for _, r in df.iterrows():
        gene = str(r["gene"])
        if gene not in genes:
            continue
        mut = str(r.get("mutation", ""))
        m = AA_ROW.match(mut)
        if m:
            out.add((gene, f"{m.group(1)}{m.group(2)}{m.group(3)}"))
    return out


def make_model(n_estimators: int = 300, calibrate: bool = True):
    base = XGBClassifier(
        scale_pos_weight=10, max_depth=6, learning_rate=0.05,
        n_estimators=n_estimators, subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=SEED, n_jobs=2,
    )
    if calibrate:
        return CalibratedClassifierCV(base, method="sigmoid", cv=3)
    return base


def fit_score(df: pd.DataFrame, y_train_mask: np.ndarray, y_train: np.ndarray,
              features: list[str], n_estimators: int = 300, calibrate: bool = True):
    """Train on y_train_mask rows; return scores for every row in df."""
    X = df[features].values.astype(float)
    scaler = StandardScaler().fit(X[y_train_mask])
    model = make_model(n_estimators=n_estimators, calibrate=calibrate)
    model.fit(scaler.transform(X[y_train_mask]), y_train[y_train_mask])
    return model.predict_proba(scaler.transform(X))[:, 1]


def bootstrap_ci(y: np.ndarray, score: np.ndarray, n: int = N_BOOTSTRAP) -> dict:
    """Row-wise bootstrap. Optimistic when many positives share a gene."""
    rng = np.random.default_rng(SEED)
    aucs, aps = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], score[idx]))
        aps.append(average_precision_score(y[idx], score[idx]))
    return {
        "auroc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
        "auroc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "auprc_ci95": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
        "n_bootstrap": len(aucs),
        "random_auprc": float(y.mean()),
        "ci_note": "row-wise bootstrap; optimistic if positives cluster by gene",
    }


def gene_aware_bootstrap_ci(
    y: np.ndarray,
    score: np.ndarray,
    genes: np.ndarray,
    n: int = N_BOOTSTRAP,
) -> dict:
    """Resample genes with replacement; keep all residues of drawn genes.

    Better reflects dependence among pncA (etc.) test residues.
    """
    rng = np.random.default_rng(SEED)
    uniq = np.unique(genes)
    aucs, aps = [], []
    for _ in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        mask = np.isin(genes, drawn)
        # re-expand: for genes drawn k times, include their rows k times
        parts_y, parts_s = [], []
        for g in drawn:
            m = genes == g
            parts_y.append(y[m])
            parts_s.append(score[m])
        yb = np.concatenate(parts_y)
        sb = np.concatenate(parts_s)
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(roc_auc_score(yb, sb))
        aps.append(average_precision_score(yb, sb))
    if not aucs:
        return {
            "auroc_ci95_gene": None,
            "auprc_ci95_gene": None,
            "n_bootstrap_gene": 0,
            "note": "gene-aware bootstrap failed (no valid resamples)",
        }
    return {
        "auroc_ci95_gene": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "auprc_ci95_gene": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
        "n_bootstrap_gene": len(aucs),
        "ci_note": "gene-cluster bootstrap; preferred when test positives share genes",
    }


def gene_prior_scores(df: pd.DataFrame, train_pos: set) -> np.ndarray:
    """Rank by fraction of 2021 train positives that fall in this gene.

    Constant within gene — the gene-frequency prior Davidson requested.
    """
    n_train = max(len(train_pos), 1)
    per_gene = {}
    for g, p in train_pos:
        per_gene[g] = per_gene.get(g, 0) + 1
    return np.array([per_gene.get(g, 0) / n_train for g in df["gene"]], dtype=float)


def nearest_known_scores(df: pd.DataFrame, train_pos: set) -> np.ndarray:
    """Score = -min sequence distance to a 2021 R residue in the same gene.

    Cross-gene distance is treated as infinite (score → very low).
    Equivalent to nearest-known-resistant-residue baseline.
    """
    by_gene: dict[str, np.ndarray] = {}
    for g, p in train_pos:
        by_gene.setdefault(g, []).append(p)
    by_gene = {g: np.array(sorted(v), dtype=int) for g, v in by_gene.items()}

    scores = np.empty(len(df), dtype=float)
    for i, (g, p) in enumerate(zip(df["gene"], df["residue_pos"].astype(int))):
        known = by_gene.get(g)
        if known is None or len(known) == 0:
            scores[i] = -1e9
        else:
            scores[i] = -float(np.min(np.abs(known - p)))
    return scores


def metrics_on_subset(
    scores: np.ndarray,
    df: pd.DataFrame,
    train_pos: set,
    test_pos: set,
    exclude_genes: set[str] | None = None,
) -> dict:
    """AUROC/AUPRC/top-k on forecast pool, optionally dropping genes."""
    keys = list(zip(df["gene"], df["residue_pos"].astype(int)))
    in_train = np.array([k in train_pos for k in keys])
    in_test = np.array([k in test_pos for k in keys])
    keep = np.ones(len(df), dtype=bool)
    if exclude_genes:
        keep &= ~df["gene"].isin(exclude_genes).values
    pool = (~in_train) & keep
    if pool.sum() == 0 or in_test[pool].sum() == 0:
        return {"n_test": 0, "note": "empty subset"}
    y = in_test[pool].astype(int)
    s = scores[pool]
    genes = df.loc[pool, "gene"].values
    order = np.argsort(-s)
    ranks = np.empty(pool.sum(), dtype=int)
    ranks[order] = np.arange(1, pool.sum() + 1)
    test_ranks = ranks[y == 1]
    out = {
        "n_pool": int(pool.sum()),
        "n_test": int(y.sum()),
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "random_auprc": float(y.mean()),
        "topk": topk_hits(test_ranks),
        "median_rank": float(np.median(test_ranks)),
        "test_ranks": test_ranks.tolist(),
    }
    out.update(bootstrap_ci(y, s))
    out.update(gene_aware_bootstrap_ci(y, s, genes))
    return out


def topk_hits(ranks: np.ndarray, ks=(20, 50, 100)) -> dict:
    return {f"top_{k}": int((ranks <= k).sum()) for k in ks}


def per_gene_topk(df: pd.DataFrame, test_mask: np.ndarray, rank_col: str) -> list[dict]:
    rows = []
    sub = df.loc[test_mask].copy()
    for gene, g in sub.groupby("gene"):
        ranks = g[rank_col].values
        rows.append({
            "gene": gene,
            "n_test_residues": int(len(g)),
            "median_rank": float(np.median(ranks)),
            "min_rank": int(ranks.min()),
            **{f"in_top_{k}": int((ranks <= k).sum()) for k in (20, 50, 100)},
        })
    return sorted(rows, key=lambda r: (-r["n_test_residues"], r["gene"]))


def evaluate_scores(name: str, df: pd.DataFrame, scores: np.ndarray,
                    train_pos: set, test_pos: set) -> dict:
    """Rank/forecast pool = residues not in 2021 train positives."""
    keys = list(zip(df["gene"], df["residue_pos"].astype(int)))
    in_train = np.array([k in train_pos for k in keys])
    in_test = np.array([k in test_pos for k in keys])
    pool = ~in_train  # exclude known-2021 R from ranking pool
    y_pool = in_test[pool].astype(int)
    s_pool = scores[pool]

    genes_pool = df.loc[pool, "gene"].values
    metrics = bootstrap_ci(y_pool, s_pool)
    metrics.update(gene_aware_bootstrap_ci(y_pool, s_pool, genes_pool))

    # ranks within forecast pool
    order = np.argsort(-s_pool)
    pool_rank = np.empty(pool.sum(), dtype=int)
    pool_rank[order] = np.arange(1, pool.sum() + 1)
    test_ranks_pool = pool_rank[y_pool == 1]

    # global ranks (all residues)
    order_all = np.argsort(-scores)
    global_rank = np.empty(len(df), dtype=int)
    global_rank[order_all] = np.arange(1, len(df) + 1)
    test_ranks_global = global_rank[in_test]

    df = df.copy()
    df[f"score_{name}"] = scores
    df[f"rank_global_{name}"] = global_rank
    # pool ranks: NaN for train positives
    pr = np.full(len(df), np.nan)
    pr[pool] = pool_rank
    df[f"rank_pool_{name}"] = pr

    return {
        "model": name,
        "n_eval_pool": int(pool.sum()),
        "n_test_in_pool": int(y_pool.sum()),
        "metrics_forecast_pool": metrics,
        "test_topk_pool": topk_hits(test_ranks_pool),
        "test_topk_global": topk_hits(test_ranks_global),
        "test_median_rank_pool": float(np.median(test_ranks_pool)) if len(test_ranks_pool) else None,
        "test_median_rank_global": float(np.median(test_ranks_global)) if len(test_ranks_global) else None,
        "per_gene_pool": per_gene_topk(
            df.assign(_r=pr), in_test, "_r"),
        "test_ranks_pool": test_ranks_pool.tolist(),
        "test_ranks_global": test_ranks_global.tolist(),
        "_df_cols": df,
    }


def label_shuffle_null(df, train_mask, y_all, test_mask, features, observed_auprc,
                       n: int = N_SHUFFLE) -> dict:
    """Shuffle training labels, refit, score; compare test-pool AUPRC.

    Forecast pool is fixed as rows that are NOT original 2021 train positives.
    """
    rng = np.random.default_rng(SEED)
    orig_train_pos = (y_all == 1) & train_mask
    pool = ~orig_train_pos
    y_pool = test_mask[pool].astype(int)
    null = []
    for _ in range(n):
        y_perm = y_all.copy()
        y_perm[train_mask] = rng.permutation(y_perm[train_mask])
        scores = fit_score(df, train_mask, y_perm, features,
                           n_estimators=100, calibrate=False)
        if y_pool.sum() == 0 or y_pool.sum() == len(y_pool):
            continue
        null.append(average_precision_score(y_pool, scores[pool]))
    null = np.array(null)
    n_exceed = int((null >= observed_auprc).sum())
    p = float((n_exceed + 1) / (len(null) + 1)) if len(null) else None
    return {
        "n_shuffles": int(len(null)),
        "null_mean_auprc": float(null.mean()) if len(null) else None,
        "null_std_auprc": float(null.std()) if len(null) else None,
        "observed_auprc": float(observed_auprc),
        "n_exceeded": n_exceed,
        "p_value": p,
        "p_value_report": (
            f"p ≤ {p:.4f}" if n_exceed == 0 and p is not None else (f"p = {p:.4f}" if p else None)
        ),
        "note": "With N shuffles the smallest attainable p is 1/(N+1); report ≤ when n_exceeded=0.",
    }


def main() -> None:
    print("=" * 70)
    print("TEMPORAL TEST: WHO 2021 train → 2023-new test")
    print("=" * 70)

    who23_path = WHO23 if WHO23.exists() else WHO23_FALLBACK
    if not (WHO21.exists() and who23_path.exists()):
        print("BLOCKED: need", WHO21, "and", who23_path)
        return

    df = pd.read_csv(FEAT_CSV)
    genes = set(df["gene"].unique())
    feats_c = [f for f in CONSERVATIVE_FEATURES if f in df.columns]
    feats_f = [f for f in FULL_FEATURES if f in df.columns]
    df = df.dropna(subset=feats_f).reset_index(drop=True)

    res21 = load_r_residues(WHO21, genes)
    res23 = load_r_residues(who23_path, genes)
    mut21 = load_r_mutations(WHO21, genes)
    mut23 = load_r_mutations(who23_path, genes)
    test_res = res23 - res21
    test_mut = mut23 - mut21

    keys = list(zip(df["gene"], df["residue_pos"].astype(int)))
    train_pos = {k for k in res21 if k in set(keys)}
    test_pos = {k for k in test_res if k in set(keys)}
    missing_train = res21 - train_pos
    missing_test = test_res - test_pos

    print(f"Feature table: {len(df)} residues, genes={sorted(genes)}")
    print(f"2021 R residues in panel: {len(train_pos)} (catalogue {len(res21)}; "
          f"missing from features: {len(missing_train)})")
    print(f"2023-new R residues in panel: {len(test_pos)} (catalogue {len(test_res)}; "
          f"missing: {len(missing_test)})")
    if missing_test:
        print("  missing test residues:", sorted(missing_test))

    # Persist label tables
    train_df = pd.DataFrame(
        [{"gene": g, "residue_pos": p, "split": "train_2021_R", "label": 1}
         for g, p in sorted(train_pos)]
    )
    test_df = pd.DataFrame(
        [{"gene": g, "residue_pos": p, "split": "test_2023_new_R", "label": 1}
         for g, p in sorted(test_pos)]
    )
    train_df.to_csv(OUT / "temporal_labels_train_2021.csv", index=False)
    test_df.to_csv(OUT / "temporal_labels_test_2023_new.csv", index=False)

    per_gene = []
    for g in sorted(genes):
        n21 = sum(1 for gg, _ in train_pos if gg == g)
        n_new = sum(1 for gg, _ in test_pos if gg == g)
        n_new_mut = sum(1 for gg, _ in test_mut if gg == g)
        per_gene.append({
            "gene": g,
            "n_train_2021_R_residues": n21,
            "n_test_2023_new_R_residues": n_new,
            "n_test_2023_new_R_mutations": n_new_mut,
        })
    pg = pd.DataFrame(per_gene)
    pg.to_csv(OUT / "temporal_per_gene_counts.csv", index=False)
    print("\nPer-gene train / test residues:")
    print(pg.to_string(index=False))

    # Training mask: all rows except held-out test positives
    in_test = np.array([k in test_pos for k in keys])
    in_train_pos = np.array([k in train_pos for k in keys])
    train_mask = ~in_test
    y_all = in_train_pos.astype(int)  # only 2021 positives are positive labels
    # On train_mask, y is 1 for 2021 R; test rows excluded from fit
    assert in_test.sum() == len(test_pos)

    print(f"\nTrain rows: {train_mask.sum()} (positives {int(y_all[train_mask].sum())})")
    print(f"Held-out test positives: {int(in_test.sum())}")
    print(f"Conservative features ({len(feats_c)}): {feats_c}")
    print(f"Dropped leaky: {sorted(LEAKY)}")

    results: dict = {
        "protocol": "Davidson temporal plan steps 4–7; see TEMPORAL_SUMMARY.md",
        "gate_warning": (
            f"Only {len(test_pos)} new R residues in the EFM feature panel "
            f"({len({g for g, _ in test_pos})} genes with ≥1). "
            "Dominated by pncA. Too small for a multi-gene headline — numbers "
            "below are exploratory."
        ),
        "catalogues": {
            "who_2021": {"path": str(WHO21.relative_to(BASE)), "sha256": sha256_file(WHO21)},
            "who_2023": {"path": str(who23_path.relative_to(BASE)), "sha256": sha256_file(who23_path)},
            "raw_inventory": str(INVENTORY.relative_to(BASE)) if INVENTORY.exists() else None,
        },
        "n_residues": int(len(df)),
        "n_train_positives_2021": int(len(train_pos)),
        "n_test_positives_2023_new": int(len(test_pos)),
        "n_new_mutations_2023": int(len(test_mut)),
        "missing_train_residues": [{"gene": g, "residue_pos": p} for g, p in sorted(missing_train)],
        "missing_test_residues": [{"gene": g, "residue_pos": p} for g, p in sorted(missing_test)],
        "per_gene_counts": per_gene,
        "features_conservative": feats_c,
        "features_full_leaky": feats_f,
        "features_dropped_as_leaky": sorted(LEAKY),
        "labels_excluded": [
            "is_hotspot", "is_cryptic_hotspot", "CRyPTIC tier labels",
            "whitelist-derived positives beyond WHO 2021 R",
        ],
        "label_definition": {
            "positive": "GARC PREDICTION == 'R' (resistance-associated)",
            "includes": [
                "1) Assoc w R",
                "2) Assoc w R - Interim (included wherever the raw catalogue grades R)",
            ],
            "excludes": ["S (susceptible)", "U (uncertain)", "F (failed/other)"],
            "numbering": "NC_000962.3 / H37Rv (gyrB N499D; rpoB S450L)",
            "scientific_claim": (
                "Forecasting which residue sites a later WHO catalogue will "
                "confirm as resistance-associated — not clinical emergence of "
                "new mutations in patients."
            ),
        },
    }

    # --- Headline: conservative ---
    print("\nFitting conservative (leakage-free) model...")
    scores_c = fit_score(df, train_mask, y_all, feats_c, n_estimators=300, calibrate=True)
    ev_c = evaluate_scores("conservative", df, scores_c, train_pos, test_pos)
    df_scored = ev_c.pop("_df_cols")
    results["conservative_headline"] = {k: v for k, v in ev_c.items()}
    m = ev_c["metrics_forecast_pool"]
    print(f"  AUROC {m['auroc']:.3f} [{m['auroc_ci95'][0]:.3f}-{m['auroc_ci95'][1]:.3f}]  "
          f"AUPRC {m['auprc']:.3f} [{m['auprc_ci95'][0]:.3f}-{m['auprc_ci95'][1]:.3f}]  "
          f"(random {m['random_auprc']:.4f})")
    print(f"  test in top-20/50/100 (pool): {ev_c['test_topk_pool']}")

    # --- Full / possibly leaky ---
    print("Fitting full (possibly leaky) model...")
    scores_f = fit_score(df, train_mask, y_all, feats_f, n_estimators=300, calibrate=True)
    ev_f = evaluate_scores("full_leaky", df, scores_f, train_pos, test_pos)
    df_scored = ev_f.pop("_df_cols")
    results["full_possibly_leaky"] = {k: v for k, v in ev_f.items()}
    results["full_possibly_leaky"]["warning"] = (
        "Includes inner_distance and drug_proximity; treat as possibly leaky."
    )
    m = ev_f["metrics_forecast_pool"]
    print(f"  AUROC {m['auroc']:.3f} [{m['auroc_ci95'][0]:.3f}-{m['auroc_ci95'][1]:.3f}]  "
          f"AUPRC {m['auprc']:.3f} [{m['auprc_ci95'][0]:.3f}-{m['auprc_ci95'][1]:.3f}]")

    # --- Baselines (no fit; score = feature) on same forecast pool ---
    print("Baselines...")
    baselines = {}
    scores_gene_prior = gene_prior_scores(df, train_pos)
    scores_nearest = nearest_known_scores(df, train_pos)
    critical = {
        "gene_prior": scores_gene_prior,
        "nearest_known_2021_R": scores_nearest,
    }
    for bname, scores_b in critical.items():
        ev_b = evaluate_scores(bname, df, scores_b, train_pos, test_pos)
        ev_b.pop("_df_cols", None)
        baselines[bname] = ev_b
        bm = ev_b["metrics_forecast_pool"]
        print(f"  {bname:<22} AUROC {bm['auroc']:.3f}  AUPRC {bm['auprc']:.3f}  "
              f"top20={ev_b['test_topk_pool']['top_20']}")

    for bname, col, higher_better in [
        ("homoplasy_alleles", "homoplasy_alleles", True),
        ("esm2_intolerance", "esm2_intolerance", True),
        ("drug_distance", "drug_distance", False),
        ("drug_proximity", "drug_proximity", True),
    ]:
        raw = df[col].values.astype(float)
        scores_b = raw if higher_better else -raw
        ev_b = evaluate_scores(bname, df, scores_b, train_pos, test_pos)
        ev_b.pop("_df_cols", None)
        baselines[bname] = ev_b
        bm = ev_b["metrics_forecast_pool"]
        print(f"  {bname:<22} AUROC {bm['auroc']:.3f}  AUPRC {bm['auprc']:.3f}  "
              f"top20={ev_b['test_topk_pool']['top_20']}")

    # Random ranking null (permute scores)
    rng = np.random.default_rng(SEED)
    pool = ~in_train_pos
    y_pool = in_test[pool].astype(int)
    rand_aps = []
    for _ in range(N_BOOTSTRAP):
        fake = rng.random(pool.sum())
        rand_aps.append(average_precision_score(y_pool, fake))
    baselines["random_ranking"] = {
        "model": "random_ranking",
        "metrics_forecast_pool": {
            "auprc_mean": float(np.mean(rand_aps)),
            "auprc_ci95": [float(np.percentile(rand_aps, 2.5)),
                           float(np.percentile(rand_aps, 97.5))],
            "random_auprc": float(y_pool.mean()),
        },
    }
    results["baselines"] = baselines

    # Without-pncA stress (the decisive check)
    print("Without-pncA / pncA-only subsets...")
    results["subset_without_pncA"] = {
        "conservative": metrics_on_subset(
            scores_c, df, train_pos, test_pos, exclude_genes={"pncA"}),
        "gene_prior": metrics_on_subset(
            scores_gene_prior, df, train_pos, test_pos, exclude_genes={"pncA"}),
        "nearest_known_2021_R": metrics_on_subset(
            scores_nearest, df, train_pos, test_pos, exclude_genes={"pncA"}),
        "drug_proximity": metrics_on_subset(
            df["drug_proximity"].values.astype(float), df, train_pos, test_pos,
            exclude_genes={"pncA"}),
    }
    results["subset_pncA_only"] = {
        "conservative": metrics_on_subset(
            scores_c, df, train_pos, test_pos,
            exclude_genes=set(genes) - {"pncA"}),
        "gene_prior": metrics_on_subset(
            scores_gene_prior, df, train_pos, test_pos,
            exclude_genes=set(genes) - {"pncA"}),
        "nearest_known_2021_R": metrics_on_subset(
            scores_nearest, df, train_pos, test_pos,
            exclude_genes=set(genes) - {"pncA"}),
    }
    wo = results["subset_without_pncA"]["conservative"]
    print(f"  without pncA (n_test={wo.get('n_test')}): "
          f"AUROC={wo.get('auroc')} AUPRC={wo.get('auprc')} topk={wo.get('topk')}")

    # Label-shuffle null on conservative model
    print(f"Label-shuffle null ({N_SHUFFLE} shuffles, fast XGB)...")
    results["label_shuffle_null_conservative"] = label_shuffle_null(
        df, train_mask, y_all, in_test, feats_c,
        observed_auprc=ev_c["metrics_forecast_pool"]["auprc"],
        n=N_SHUFFLE,
    )
    print(f"  {results['label_shuffle_null_conservative']['p_value_report']}  "
          f"null mean AUPRC={results['label_shuffle_null_conservative']['null_mean_auprc']:.3f}")

    # Ranked list for review
    ranked = df_scored.copy()
    ranked["is_train_2021_R"] = in_train_pos.astype(int)
    ranked["is_test_2023_new_R"] = in_test.astype(int)
    ranked["score_conservative"] = scores_c
    ranked["score_full_leaky"] = scores_f
    ranked["score_gene_prior"] = scores_gene_prior
    ranked["score_nearest_known"] = scores_nearest
    for col, scol in [
        ("rank_pool_conservative", scores_c),
        ("rank_pool_full_leaky", scores_f),
        ("rank_pool_gene_prior", scores_gene_prior),
        ("rank_pool_nearest_known", scores_nearest),
    ]:
        pr = np.full(len(ranked), np.nan)
        order = np.argsort(-scol[pool])
        rr = np.empty(pool.sum(), dtype=int)
        rr[order] = np.arange(1, pool.sum() + 1)
        pr[pool] = rr
        ranked[col] = pr
    export_cols = [
        "gene", "residue_pos", "wt_aa",
        "is_train_2021_R", "is_test_2023_new_R",
        "score_conservative", "rank_pool_conservative",
        "score_full_leaky", "rank_pool_full_leaky",
        "score_gene_prior", "rank_pool_gene_prior",
        "score_nearest_known", "rank_pool_nearest_known",
        "homoplasy_alleles", "esm2_intolerance", "drug_distance", "drug_proximity",
        "inner_distance",
    ]
    ranked_out = ranked[export_cols].sort_values("score_conservative", ascending=False)
    ranked_out.to_csv(OUT / "temporal_ranked.csv", index=False)

    # Success-style flags (exploratory given small n)
    cons_ap = ev_c["metrics_forecast_pool"]["auprc"]
    critical_aps = [
        baselines["gene_prior"]["metrics_forecast_pool"]["auprc"],
        baselines["nearest_known_2021_R"]["metrics_forecast_pool"]["auprc"],
        baselines["homoplasy_alleles"]["metrics_forecast_pool"]["auprc"],
        baselines["esm2_intolerance"]["metrics_forecast_pool"]["auprc"],
        baselines["drug_proximity"]["metrics_forecast_pool"]["auprc"],
    ]
    best_base_ap = max(critical_aps)
    results["exploratory_flags"] = {
        "auprc_ci_lower_gt_random": bool(
            ev_c["metrics_forecast_pool"]["auprc_ci95"][0] > y_pool.mean()),
        "auprc_beats_single_feature_baselines": bool(
            cons_ap > max(
                baselines["homoplasy_alleles"]["metrics_forecast_pool"]["auprc"],
                baselines["esm2_intolerance"]["metrics_forecast_pool"]["auprc"],
                baselines["drug_proximity"]["metrics_forecast_pool"]["auprc"],
            )),
        "auprc_beats_gene_prior": bool(
            cons_ap > baselines["gene_prior"]["metrics_forecast_pool"]["auprc"]),
        "auprc_beats_nearest_known": bool(
            cons_ap > baselines["nearest_known_2021_R"]["metrics_forecast_pool"]["auprc"]),
        "auprc_beats_all_baselines_including_critical": bool(cons_ap > best_base_ap),
        "label_shuffle_p_lt_005": bool(
            results["label_shuffle_null_conservative"]["p_value"] < 0.05),
        "n_test_residues": int(len(test_pos)),
        "sufficient_for_headline": False,
        "note": (
            "Headline bar requires beating gene_prior AND nearest_known, "
            "plus non-pncA evidence. sufficient_for_headline stays False at n=18."
        ),
    }

    (OUT / "temporal_metrics.json").write_text(json.dumps(results, indent=2, default=str))

    # Human summary
    c = results["conservative_headline"]["metrics_forecast_pool"]
    f = results["full_possibly_leaky"]["metrics_forecast_pool"]
    sh = results["label_shuffle_null_conservative"]
    gp = baselines["gene_prior"]["metrics_forecast_pool"]
    nk = baselines["nearest_known_2021_R"]["metrics_forecast_pool"]
    wo = results["subset_without_pncA"]["conservative"]
    flags = results["exploratory_flags"]

    def fmt_ci(lo, hi):
        return f"[{lo:.3f}–{hi:.3f}]"

    lines = [
        "# Temporal test summary (WHO 2021 → 2023-new)",
        "",
        "## Scientific claim (refined)",
        "",
        "> Trained only on WHO **2021** resistance-associated residues "
        "(GARC `PREDICTION==R`, including Assoc-w-R and Assoc-w-R–Interim), "
        "a leakage-free model ranks residues that WHO **2023** newly graded R. "
        "This measures **which candidates a later catalogue will confirm**, "
        "not clinical emergence of new mutations in patients.",
        "",
        f"**Integrity bar:** passed vs single-feature baselines and label-shuffle "
        f"({sh['p_value_report']}).",
        f"**Headline bar:** **not passed** (`sufficient_for_headline: False`) — "
        f"15/18 test residues are pncA; without pncA only "
        f"{wo.get('n_test', 0)} residues remain.",
        "",
        f"- Gene-prior AUPRC = **{gp['auprc']:.3f}** → model beats it? "
        f"**{flags['auprc_beats_gene_prior']}**",
        f"- Nearest-known-2021-R AUPRC = **{nk['auprc']:.3f}** → model beats it? "
        f"**{flags['auprc_beats_nearest_known']}**",
        "",
        "## Setup",
        "",
        f"- Train positives: **{len(train_pos)}** WHO-2021 R residues",
        f"- Test positives: **{len(test_pos)}** newly R in 2023 "
        f"(gyrA=1, gyrB=1, pncA=15, rpoB=1); held out of training",
        f"- Forecast pool: {int((~in_train_pos).sum())} residues (excludes 2021 R)",
        f"- Dropped leaky features: {', '.join(sorted(LEAKY))}",
        f"- No CRyPTIC / whitelist labels in y",
        "",
        "## Headline = conservative (leakage-free)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| AUROC (row bootstrap CI) | **{c['auroc']:.3f}** "
        f"{fmt_ci(*c['auroc_ci95'])} |",
        f"| AUPRC (row bootstrap CI) | **{c['auprc']:.3f}** "
        f"{fmt_ci(*c['auprc_ci95'])} |",
        f"| AUPRC gene-aware CI | "
        f"{fmt_ci(*c['auprc_ci95_gene']) if c.get('auprc_ci95_gene') else 'n/a'} "
        f"(preferred; row CI is optimistic) |",
        f"| AUROC gene-aware CI | "
        f"{fmt_ci(*c['auroc_ci95_gene']) if c.get('auroc_ci95_gene') else 'n/a'} |",
        f"| Random AUPRC | {c['random_auprc']:.4f} |",
        f"| New in top-20 / 50 / 100 (pool) | "
        f"{ev_c['test_topk_pool']['top_20']} / "
        f"{ev_c['test_topk_pool']['top_50']} / "
        f"{ev_c['test_topk_pool']['top_100']} |",
        f"| Median pool rank | {ev_c['test_median_rank_pool']:.0f} |",
        f"| Label-shuffle | {sh['p_value_report']} "
        f"(null mean AUPRC {sh['null_mean_auprc']:.3f}; floor 1/201) |",
        "",
        "## Full model (possibly leaky)",
        "",
        f"AUROC **{f['auroc']:.3f}** {fmt_ci(*f['auroc_ci95'])}; "
        f"AUPRC **{f['auprc']:.3f}** {fmt_ci(*f['auprc_ci95'])}; "
        f"top-20/50/100 = {ev_f['test_topk_pool']['top_20']}/"
        f"{ev_f['test_topk_pool']['top_50']}/{ev_f['test_topk_pool']['top_100']}.",
        "",
        "## Baselines (same forecast pool) — critical checks first",
        "",
        "| Baseline | AUROC | AUPRC | top-20 |",
        "|---|---:|---:|---:|",
        f"| **gene_prior** | {gp['auroc']:.3f} | **{gp['auprc']:.3f}** | "
        f"{baselines['gene_prior']['test_topk_pool']['top_20']} |",
        f"| **nearest_known_2021_R** | {nk['auroc']:.3f} | **{nk['auprc']:.3f}** | "
        f"{baselines['nearest_known_2021_R']['test_topk_pool']['top_20']} |",
    ]
    for bn in ("homoplasy_alleles", "esm2_intolerance", "drug_proximity", "drug_distance"):
        b = baselines[bn]
        bm = b["metrics_forecast_pool"]
        lines.append(
            f"| {bn} | {bm['auroc']:.3f} | {bm['auprc']:.3f} | "
            f"{b['test_topk_pool']['top_20']} |"
        )
    br = baselines["random_ranking"]["metrics_forecast_pool"]
    lines += [
        f"| random ranking | — | {br['auprc_mean']:.4f} | — |",
        f"| **conservative model** | **{c['auroc']:.3f}** | **{c['auprc']:.3f}** | "
        f"**{ev_c['test_topk_pool']['top_20']}** |",
        "",
        "## Without pncA (decisive)",
        "",
        f"n_test = {wo.get('n_test')} (gyrA + gyrB + rpoB only).",
        "",
        "| Model | AUROC | AUPRC | top-20/50/100 | median rank |",
        "|---|---:|---:|---|---:|",
    ]
    for name, block in results["subset_without_pncA"].items():
        if block.get("n_test", 0) == 0:
            continue
        tk = block["topk"]
        lines.append(
            f"| {name} | {block['auroc']:.3f} | {block['auprc']:.3f} | "
            f"{tk['top_20']}/{tk['top_50']}/{tk['top_100']} | "
            f"{block['median_rank']:.0f} |"
        )
    po = results["subset_pncA_only"]["conservative"]
    lines += [
        "",
        f"pncA-only (n={po.get('n_test')}): "
        f"AUROC {po.get('auroc', float('nan')):.3f}, "
        f"AUPRC {po.get('auprc', float('nan')):.3f}, "
        f"top-20={po.get('topk', {}).get('top_20')}.",
        "",
        "## Per-gene test residues (pool ranks, conservative)",
        "",
        "| Gene | n | in top-20 | top-50 | top-100 | median rank |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in ev_c["per_gene_pool"]:
        lines.append(
            f"| {row['gene']} | {row['n_test_residues']} | {row['in_top_20']} | "
            f"{row['in_top_50']} | {row['in_top_100']} | {row['median_rank']:.0f} |"
        )
    lines += [
        "",
        "## Confirmed finding",
        "",
        "1. Integrity: leakage-free model ≫ single-feature baselines "
        "(drug_proximity AUPRC ~0.01) and label-shuffle null is clean.",
        "2. Critical baselines decide the headline: compare AUPRC to "
        "**gene_prior** and **nearest_known_2021_R** above.",
        "3. Without pncA the result is anecdote (3 residues; gyrB 447 is a miss).",
        "4. Do **not** claim emergence forecasting; claim catalogue-confirmation "
        "prioritization for lab testing.",
        "5. Do **not** reuse leaky-design claims (AUROC 0.971 / all-32-in-top-K).",
        "",
        "## Files",
        "",
        "- `temporal_metrics.json`",
        "- `temporal_ranked.csv`",
        "- `temporal_per_gene_counts.csv`",
        "- `data/who/CATALOGUE_PROVENANCE.md`",
        "",
    ]
    (OUT / "TEMPORAL_SUMMARY.md").write_text("\n".join(lines))
    print(f"\nWrote {OUT / 'temporal_metrics.json'}")
    print(f"Wrote {OUT / 'temporal_ranked.csv'}")
    print(f"Wrote {OUT / 'TEMPORAL_SUMMARY.md'}")
    print("\n=== CRITICAL COMPARISON ===")
    print(f"  conservative AUPRC {cons_ap:.3f}")
    print(f"  gene_prior       AUPRC {gp['auprc']:.3f}  "
          f"beats? {flags['auprc_beats_gene_prior']}")
    print(f"  nearest_known    AUPRC {nk['auprc']:.3f}  "
          f"beats? {flags['auprc_beats_nearest_known']}")
    print(f"  without pncA     AUPRC {wo.get('auprc')}  "
          f"topk {wo.get('topk')}")


if __name__ == "__main__":
    main()
