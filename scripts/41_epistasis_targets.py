"""
Finer-target evaluation for the RNAP epistasis project (EPISTASIS_PLAN.md §6
sensitivity (b), extended to out-of-fold scores).

Why: the binary label is `OR >= 2 and Fisher p < 0.01`, a hard threshold on
(n_cases, n_controls). That throws away most of the information: 95 of 127
variants are positive and 32 are not, so AUC on the threshold is coarse and the
models all land near 0.5. Here we ask the same question on the continuous
quantity the threshold is cut from, using the SAME fold structure
(StratifiedGroupKFold grouped by residue position) so the comparison is like
for like:

  - binary label           (the frozen label, for reference)
  - log odds ratio         Spearman across all variants
  - prevalence difference  Spearman across all variants
  - OOF-recomputed label   the enrichment rule recomputed on each fold's
                           TRAINING rows only, then applied to the held-out ones

The OOF-recomputed label matters because the stored label uses counts summed
over the whole cohort, including the row being labelled. Recomputing it from
training rows only shows how much of the "predictability" is an artifact of
that.

Reads only frozen files. Writes analysis/results/rigorous/epistasis_targets.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results", "rigorous")
V = os.path.join(RES, "rpoabc_variants.csv")
OUT = os.path.join(RES, "epistasis_targets.json")
SEED = 42
N_FOLDS = 5


def folds(v, y):
    return list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                .split(v, y, groups=v.residue_pos.values))


def oof_proba(X, y, fold_list):
    out = np.full(len(y), np.nan)
    for tr, te in fold_list:
        if len(np.unique(y[tr])) < 2:
            continue
        m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out


def oof_enrichment(v, fold_list, thr_or=2.0, thr_p=0.01):
    """Recompute OR/Fisher p using only the fold's TRAINING rows as the totals."""
    oof_or = np.full(len(v), np.nan)
    oof_p = np.full(len(v), np.nan)
    nc, ns = v.n_cases.values, v.n_controls.values
    for tr, te in fold_list:
        a_all, c_all = nc[tr].sum(), ns[tr].sum()
        for i in te:
            a, c = nc[i], ns[i]
            b, d = a_all - a, c_all - c
            oof_or[i] = (a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5))
            oof_p[i] = fisher_exact([[a, b], [c, d]])[1]
    return ((oof_or >= thr_or) & (oof_p < thr_p)).astype(int), oof_or, oof_p


def main():
    v = pd.read_csv(V)
    y = v.label.values
    fl = folds(v, y)
    v = v.assign(total=v.n_cases + v.n_controls)
    v = v.assign(frac=v.n_cases / v.total)
    log_or = np.log(v.odds_ratio.values)
    out = {"n_variants": int(len(v)), "n_positive": int(y.sum()),
           "n_positions": int(v.residue_pos.nunique()),
           "targets": {},
           "note": ("A model is only as meaningful as its target. If the continuous "
                    "targets are themselves only weakly recoverable out-of-fold, a "
                    "binary AUROC near 0.5 is a property of the data, not of the model.")}

    # 1. how predictable is each target from the raw counts alone (the upper bound)
    count_proxies = {
        "frac_only": ["frac"],
        "frac_plus_total": ["frac", "total"],
        "esm_plus_counts": ["esm_prior", "frac", "total"],
    }
    for name, feats in count_proxies.items():
        X = v[feats].values.astype(float)
        s = oof_proba(X, y, fl)
        out["targets"][f"binary_label__{name}"] = {
            "auroc": float(roc_auc_score(y, s)),
            "auprc": float(average_precision_score(y, s)),
        }

    # 2. continuous targets, Spearman against the stored OOF-style scores the
    #    benchmark reported (prior + GAT). We only have the benchmark's OOF
    #    scores for the models it wrote; re-derive the two cheap ones here.
    X_prior = v[["esm_prior"]].values.astype(float)
    s_prior = X_prior[:, 0]
    X_full = v[["esm_prior", "frac", "total"]].values.astype(float)
    s_full = oof_proba(X_full, y, fl)
    for target_name, tval in [("log_odds_ratio", log_or),
                              ("prevalence_diff", v.prev_cases.values - v.prev_controls.values),
                              ("frac", v.frac.values)]:
        out["targets"][f"spearman__{target_name}"] = {
            "esm_prior": float(spearmanr(s_prior, tval).statistic),
            "esm_plus_counts_oof": float(spearmanr(s_full, tval).statistic),
        }

    # 3. OOF-recomputed enrichment label: is the stored label itself reproducible
    #    without the row's own counts?
    oof_label, oof_or, oof_p = oof_enrichment(v, fl)
    out["oof_recomputed_label"] = {
        "agreement_with_stored_label": float((oof_label == y).mean()),
        "n_positive_oof": int(oof_label.sum()),
        "auroc_of_oof_label_vs_stored": float(roc_auc_score(y, oof_label)),
        "esm_prior_spearman_vs_oof_log_or": float(spearmanr(s_prior, np.log(oof_or)).statistic),
    }

    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
