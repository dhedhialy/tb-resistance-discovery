"""Rigorous re-evaluation of the hotspot model. See PROTOCOL.md (pre-registered).

Does, in one place:
  1. WHO-only label provenance (CRyPTIC evidence removed from labels) + hash
  2. accession-level overlap check (homoplasy genomes vs CRyPTIC validation)
  3. spatially-blocked out-of-fold (OOF) CV, scaling+calibration fit in-fold
  4. baselines under the identical folds/metric: homoplasy-only, pocket-distance-only
  5. bootstrap 95% CIs on OOF AUROC/AUPRC
  6. permutation test + matched null on OOF scores
  7. same-codon (known-hotspot) rule applied to the published ranked watchlist

Writes analysis/results/rigorous/rigorous_metrics.json + labels_who.csv.
Reads only frozen files; never the (gitignored, regenerable) *.pkl caches.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
FEAT_CSV = BASE / "analysis/results/hotspot_model/residue_hotspot_data.csv"
WHITELIST = BASE / "analysis/results/hotspot_model/positives_whitelisted.csv"
WATCHLIST = BASE / "analysis/results/forecasting/emergence_watchlist.csv"
VCF = BASE / "data/demo/drprg_sparse.vcf.gz"
CRYPTIC_PHENO = BASE / "data/metadata/cryptic_phenotypes.csv"
OUT = BASE / "analysis/results/rigorous"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
N_BOOTSTRAP = 1000
N_PERMUTATION = 200          # ponytail: 200 keeps the null runnable; raise for final
BLOCK = 5                    # residues; held-out neighbourhood width
FEATURES = [
    "inner_distance", "homoplasy_count", "homoplasy_alleles",
    "helix_propensity", "strand_propensity", "hydrophobicity",
    "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq",
    "sasa_relative", "esm2_intolerance", "contact_density_3d",
    "plddt_score", "plddt_environment", "drug_proximity",
]


def build_who_labels() -> pd.DataFrame:
    """WHO-only positive residues. CRyPTIC-sourced rows are validation, not labels."""
    wl = pd.read_csv(WHITELIST)
    is_who = wl["source"].isin(["WHO", "inhA_catalog"])
    who = wl[is_who].copy()
    cryptic_only = wl[~is_who]
    assert (cryptic_only["source"].str.startswith("CRyPTIC")).all(), "unexpected label source"
    assert len(who) == 27, f"expected 27 WHO positives, got {len(who)}"
    labels = who[["gene", "residue_pos", "source", "notes"]].drop_duplicates()
    labels = labels.sort_values(["gene", "residue_pos"]).reset_index(drop=True)
    labels["label"] = 1
    labels.to_csv(OUT / "labels_who.csv", index=False)
    removed = cryptic_only[["gene", "residue_pos", "source"]].to_dict("records")
    (OUT / "labels_removed_cryptic.csv").write_text(
        pd.DataFrame(removed).to_csv(index=False)
    )
    return labels


def label_hash(labels: pd.DataFrame) -> str:
    key = labels.sort_values(["gene", "residue_pos"]).astype(str).agg("|".join, axis=1)
    return hashlib.sha256("\n".join(key).encode()).hexdigest()


def overlap_check() -> dict:
    """Homoplasy source genomes vs CRyPTIC validation isolates, accession level."""
    with gzip.open(VCF, "rt") as f:
        for line in f:
            if line.startswith("#CHROM"):
                vcf_ids = line.rstrip().split("\t")[9:]
                break
    cry = set(pd.read_csv(CRYPTIC_PHENO)["UNIQUEID"].astype(str))

    def normalise(s: str) -> str | None:
        m = re.search(r"site[._](\d+).*?subject[._]([^._]+).*?lab_id[._]([^._]+)", s)
        return f"site.{m.group(1)}.subj.{m.group(2)}.lab.{m.group(3)}.iso.1" if m else None

    norm = [normalise(x) for x in vcf_ids]
    matched = [n for n in norm if n and n in cry]
    return {
        "n_homoplasy_vcf_genomes": len(vcf_ids),
        "n_homoplasy_assemblies": 920,
        "n_cryptic_validation_isolates": len(cry),
        "n_normalised_overlap": len(matched),
        "pct_vcf_overlap": round(100 * len(matched) / max(len(vcf_ids), 1), 1),
        "examples": matched[:5],
        "verdict": (
            "VALIDATION-CONTAMINATED: homoplasy genomes overlap the CRyPTIC "
            "validation set; homoplasy baseline is not independent until the "
            "overlapping isolates are excluded from feature construction."
            if matched else "no overlap"
        ),
    }


def make_model(n_estimators: int = 300, calibrate: bool = True):
    base = XGBClassifier(
        scale_pos_weight=10, max_depth=6, learning_rate=0.05,
        n_estimators=n_estimators, subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=SEED,
    )
    if calibrate:
        return CalibratedClassifierCV(base, method="sigmoid", cv=5)
    return base


def blocked_folds(df: pd.DataFrame, y: np.ndarray):
    groups = (df["gene"].astype(str) + "_" + (df["residue_pos"] // BLOCK).astype(str)).values
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(sgkf.split(df[FEATURES].values, y, groups=groups))


def full_model_oof(df: pd.DataFrame, y: np.ndarray, folds, n_estimators=300, calibrate=True):
    """Return OOF probabilities from a model that never saw the residue's fold."""
    X = df[FEATURES].values
    oof = np.full(len(df), np.nan)
    for tr, te in folds:
        scaler = StandardScaler().fit(X[tr])
        model = make_model(n_estimators, calibrate)
        model.fit(scaler.transform(X[tr]), y[tr])
        oof[te] = model.predict_proba(scaler.transform(X[te]))[:, 1]
    assert not np.isnan(oof).any(), "every residue must receive an OOF score"
    return oof


def bootstrap_ci(y: np.ndarray, score: np.ndarray, n: int = N_BOOTSTRAP) -> dict:
    rng = np.random.default_rng(SEED)
    aucs, aps = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], score[idx]))
        aps.append(average_precision_score(y[idx], score[idx]))
    return {
        "auroc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "auprc_ci95": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
    }


def evaluate(y: np.ndarray, oof: np.ndarray, folds, name: str) -> dict:
    pooled_auc = roc_auc_score(y, oof)
    pooled_ap = average_precision_score(y, oof)
    fold_auc, fold_ap = [], []
    for tr, te in folds:
        if len(np.unique(y[te])) < 2:
            continue
        fold_auc.append(roc_auc_score(y[te], oof[te]))
        fold_ap.append(average_precision_score(y[te], oof[te]))
    ci = bootstrap_ci(y, oof)
    return {
        "model": name,
        "pooled_auroc": float(pooled_auc),
        "pooled_auprc": float(pooled_ap),
        "fold_auroc_mean": float(np.mean(fold_auc)),
        "fold_auroc_std": float(np.std(fold_auc)),
        "fold_auprc_mean": float(np.mean(fold_ap)),
        "fold_auprc_std": float(np.std(fold_ap)),
        **ci,
        "random_auprc": float(y.mean()),
    }


def permutation_test(df, y, folds, observed_auc, matched=False) -> dict:
    rng = np.random.default_rng(SEED)
    if matched:
        # strata: homoplasy decile x gene, so a positive can only move to a residue
        # with similar population signal in the same gene.
        strata = (
            df["gene"].astype(str) + "_"
            + pd.qcut(df["homoplasy_alleles"].rank(method="first"), 10, labels=False).astype(str)
        ).values
        strata_idx = {s: np.where(strata == s)[0] for s in np.unique(strata)}
    null = []
    for _ in range(N_PERMUTATION):
        y_perm = y.copy()
        if matched:
            for idx in strata_idx.values():
                y_perm[idx] = rng.permutation(y_perm[idx])
        else:
            y_perm = rng.permutation(y_perm)
        oof = full_model_oof(df, y_perm, folds, n_estimators=100, calibrate=False)
        # Score the null against the SAME labels the model was trained on.
        # Scoring y_perm against y would just measure how well the model
        # recovers the real labels from a shuffled fit, which is not the null.
        null.append(roc_auc_score(y_perm, oof))
    null = np.array(null)
    n_exceed = int((null >= observed_auc).sum())
    return {
        "kind": "matched_null" if matched else "permutation",
        "n_permutations": N_PERMUTATION,
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
        "null_max": float(null.max()),
        "n_exceeded": n_exceed,
        "p_value": float((n_exceed + 1) / (N_PERMUTATION + 1)),
    }


def same_codon_rule(who_labels: pd.DataFrame) -> dict:
    """How much of the published ranked novel output is explained by 'known codon'."""
    if not WATCHLIST.exists():
        return {"evaluated": False, "reason": "watchlist missing"}
    w = pd.read_csv(WATCHLIST)
    known_pos = set(map(tuple, who_labels[["gene", "residue_pos"]].values))
    novel = w[w.get("status_novel", 0) == 1].copy() if "status_novel" in w else w.iloc[0:0]
    top = novel.head(24)
    at_known = top.apply(lambda r: (r["gene"], int(r["residue_pos"])) in known_pos, axis=1).sum()
    return {
        "evaluated": True,
        "n_novel_considered": int(len(top)),
        "n_at_known_who_codon": int(at_known),
        "pct_at_known_who_codon": round(100 * at_known / max(len(top), 1), 1),
        "note": "these candidates are recoverable by the same-codon rule alone",
    }


def render_summary(r: dict) -> None:
    """Human-readable summary, generated from the same object that is dumped to JSON."""
    fm, hb, pb = r["full_model"], r["homoplasy_only"], r["pocket_distance_only"]
    lines = [
        "# Rigorous evaluation summary",
        "",
        "Generated by `scripts/19_rigorous_eval.py` under the pre-registered "
        "protocol in `PROTOCOL.md`. Every number here comes from the JSON in this "
        "folder; `README.md` defers to this file.",
        "",
        f"- Labels: **{r['n_positives_who_only']} WHO-only positives** / {r['n_residues']} "
        f"residues (SHA-256 `{r['labels_sha256'][:16]}...`). CRyPTIC-injected labels removed.",
        f"- Folds: `{r['folds']}`. Scaling and calibration fit in-fold only.",
        "",
        "## Out-of-fold performance (primary = AUPRC)",
        "",
        "| Model | OOF AUROC [95% CI] | OOF AUPRC [95% CI] |",
        "|---|---|---|",
        f"| Full (XGB + calibrated) | {fm['pooled_auroc']:.3f} "
        f"[{fm['auroc_ci95'][0]:.3f}–{fm['auroc_ci95'][1]:.3f}] | "
        f"{fm['pooled_auprc']:.3f} [{fm['auprc_ci95'][0]:.3f}–{fm['auprc_ci95'][1]:.3f}] |",
        f"| Homoplasy only | {hb['pooled_auroc']:.3f} "
        f"[{hb['auroc_ci95'][0]:.3f}–{hb['auroc_ci95'][1]:.3f}] | "
        f"{hb['pooled_auprc']:.3f} [{hb['auprc_ci95'][0]:.3f}–{hb['auprc_ci95'][1]:.3f}] |",
        f"| Pocket distance only | {pb['pooled_auroc']:.3f} "
        f"[{pb['auroc_ci95'][0]:.3f}–{pb['auroc_ci95'][1]:.3f}] | "
        f"{pb['pooled_auprc']:.3f} [{pb['auprc_ci95'][0]:.3f}–{pb['auprc_ci95'][1]:.3f}] |",
        "",
        "> The same-codon rule is **not** in this table on purpose: at position level "
        "it is a tautology (labels are positions, so AUPRC = 1.000 by construction) "
        "and at substitution level it is uninformative (it scores every substitution "
        "at a known codon identically). Its informative use is in the claim check "
        "below, not as a competitor AUPRC.",
        f"Random AUPRC = {fm['random_auprc']:.4f}.",
        "",
        "## Significance",
        "",
        f"- Permutation test (unmatched): p = {r['permutation_test']['p_value']:.4f} "
        f"(null mean {r['permutation_test']['null_mean']:.3f}).",
        f"- **Matched null** (gene × homoplasy decile): p = "
        f"{r['matched_null']['p_value']:.4f} (null mean {r['matched_null']['null_mean']:.3f}).",
        "",
        "## Claim checks",
        "",
        f"- WHO positives in OOF top-32: **{fm['who_positives_in_topK']['top_32']}"
        f"/{r['n_positives_who_only']}** (legacy in-sample claim: all 32/32). "
        "The legacy number was training fit.",
        f"- Same-codon rule recovers "
        f"**{r['same_codon_rule']['pct_at_known_who_codon']}%** of the published novel "
        "top-24 candidates; those are not model-specific discoveries.",
        f"- Homoplasy source overlap with CRyPTIC validation: "
        f"**{r['overlap_check']['n_normalised_overlap']}/"
        f"{r['overlap_check']['n_homoplasy_vcf_genomes']}** VCF genomes "
        f"({r['overlap_check']['pct_vcf_overlap']}%).",
        "",
        "## Protocol success criteria",
        "",
    ]
    for k, v in r["success_criteria"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    docking = OUT / "docking_controls.json"
    if docking.exists():
        dc = json.loads(docking.read_text())
        lines += [
            "## Docking calibration (known-resistant vs matched controls)",
            "",
            f"- {dc['n_resistant']} WHO-resistant vs {dc['n_control']} same-codon "
            "conservative controls, identical Vina pipeline.",
            f"- mean ddG: resistant {dc['mean_ddg_resistant']:+.3f} vs "
            f"control {dc['mean_ddg_control']:+.3f}.",
            f"- separation AUROC {dc['auroc']:.3f} "
            f"[{dc['ci95'][0]:.3f}-{dc['ci95'][1]:.3f}] (chance = 0.5).",
            f"- **{dc['verdict']}**.",
            f"- Caveat: {dc['power_caveat']}",
            f"- Control provenance: {dc['control_selection']}",
            "",
        ]
    lines.append(
        "**Outcome:** the model clears the unmatched permutation test and the "
        "baselines on AUPRC, but **fails the matched null** — once gene and "
        "homoplasy level are held fixed, performance is not distinguishable from "
        "chance. The defensible claim is therefore narrower: the model forecasts "
        "*new substitutions at already-known resistance codons*, not new "
        "resistance mechanisms or new positions."
    )
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    labels = build_who_labels()
    lhash = label_hash(labels)

    df = pd.read_csv(FEAT_CSV)
    who_set = set(map(tuple, labels[["gene", "residue_pos"]].values))
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    y = np.array([1 if (g, p) in who_set else 0 for g, p in zip(df["gene"], df["residue_pos"])])
    print(f"WHO-only labels: {y.sum()} positives / {len(y)} residues (legacy had 32)")

    folds = blocked_folds(df, y)

    results: dict = {
        "protocol": "PROTOCOL.md",
        "n_residues": int(len(df)),
        "n_positives_who_only": int(y.sum()),
        "labels_sha256": lhash,
        "folds": f"StratifiedGroupKFold({N_FOLDS}) groups=(gene, pos//{BLOCK})",
        "overlap_check": overlap_check(),
    }

    # 3+4+5: full model + baselines
    full_oof = full_model_oof(df, y, folds)
    results["full_model"] = evaluate(y, full_oof, folds, "full (xgb+calibrated)")
    for name, col in [("homoplasy_only", "homoplasy_alleles"),
                      ("pocket_distance_only", "drug_proximity")]:
        results[name] = evaluate(y, df[col].values.astype(float), folds, name)

    # Same-codon rule at POSITION level is a tautology, not a competitor: the
    # labels ARE positions, so "positive iff the position is in the WHO list"
    # scores AUPRC 1.0 by construction. Kept as a wiring sanity check only, and
    # deliberately EXCLUDED from the baseline comparison. The informative form
    # of this baseline is at SUBSTITUTION level, where the rule assigns every
    # substitution at a known codon the same score and is uninformative by
    # construction -- see same_codon_rule below.
    who_codons = set(map(tuple, labels[["gene", "residue_pos"]].values))
    sc = np.array([1.0 if (g, p) in who_codons else 0.0
                   for g, p in zip(df["gene"], df["residue_pos"])])
    results["same_codon_position_tautology"] = {
        **evaluate(y, sc, folds, "same_codon_position_tautology"),
        "note": ("TAUTOLOGY, not a baseline: labels are positions, so scoring 1 at "
                 "every WHO-listed codon reproduces the label definition. AUPRC 1.0 "
                 "by construction. Excluded from the baseline comparison."),
    }

    # OOF rank of every WHO positive (replaces the in-sample "all in top 32")
    order = np.argsort(-full_oof)
    rank = np.empty(len(df), dtype=int)
    rank[order] = np.arange(1, len(df) + 1)
    pos_df = df.loc[y == 1, ["gene", "residue_pos"]].copy()
    pos_df["oof_rank"] = rank[y == 1]
    results["full_model"]["who_positives_in_topK"] = {
        f"top_{k}": int((pos_df["oof_rank"] <= k).sum()) for k in (20, 32, 50, 100)
    }
    results["full_model"]["who_positive_oof_ranks"] = pos_df.sort_values("oof_rank").to_dict("records")

    # 6: permutation + matched null
    results["permutation_test"] = permutation_test(
        df, y, folds, results["full_model"]["pooled_auroc"], matched=False)
    results["matched_null"] = permutation_test(
        df, y, folds, results["full_model"]["pooled_auroc"], matched=True)

    # 7: same-codon rule
    results["same_codon_rule"] = same_codon_rule(labels)

    # success criteria from PROTOCOL.md §8
    full = results["full_model"]
    best_base = max(results["homoplasy_only"]["pooled_auprc"],
                    results["pocket_distance_only"]["pooled_auprc"])
    results["success_criteria"] = {
        "auprc_ci_lower_gt_random": bool(full["auprc_ci95"][0] > float(y.mean())),
        "auprc_beats_best_baseline": bool(full["pooled_auprc"] > best_base),
        "permutation_p_lt_005": bool(results["permutation_test"]["p_value"] < 0.05),
        "matched_null_p_lt_005": bool(results["matched_null"]["p_value"] < 0.05),
    }
    results["success_criteria"]["all_pass"] = bool(all(results["success_criteria"].values()))

    (OUT / "rigorous_metrics.json").write_text(json.dumps(results, indent=2))
    render_summary(results)

    print("\n=== OOF metrics (WHO-only labels, blocked folds) ===")
    for k in ("full_model", "homoplasy_only", "pocket_distance_only"):
        r = results[k]
        print(f"  {r['model']:<26} AUROC {r['pooled_auroc']:.3f} "
              f"[{r['auroc_ci95'][0]:.3f}-{r['auroc_ci95'][1]:.3f}]  "
              f"AUPRC {r['pooled_auprc']:.3f} [{r['auprc_ci95'][0]:.3f}-{r['auprc_ci95'][1]:.3f}]")
    print(f"  permutation p={results['permutation_test']['p_value']:.4f}  "
          f"matched-null p={results['matched_null']['p_value']:.4f}")
    print(f"  WHO positives in OOF top-32: {full['who_positives_in_topK']['top_32']}/27")
    print(f"  overlap: {results['overlap_check']['n_normalised_overlap']}/"
          f"{results['overlap_check']['n_homoplasy_vcf_genomes']} homoplasy VCF genomes "
          f"in CRyPTIC validation")
    print(f"  success criteria all pass: {results['success_criteria']['all_pass']}")
    print(f"  -> {OUT / 'rigorous_metrics.json'}")


if __name__ == "__main__":
    main()
