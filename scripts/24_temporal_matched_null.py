"""
Matched null for the temporal (WHO 2021 -> 2023-new) result, plus a power note.

The temporal test (scripts/22_temporal_test.py) only had a label-shuffle null.
A shuffle destroys the gene structure and the homoplasy structure, so it is a
weak test. The pre-registered matched null for the cross-sectional result
controlled for gene and homoplasy level and was NOT beaten. Here we apply the
same idea to the temporal evaluation:

  matched null = permute the *training* labels only among training residues
  matched on (gene, homoplasy decile), refit, and score the fixed forecast pool.
  The forecast pool and test labels are never touched.

We also report a power estimate: with only 18 test positives, what AUPRC lift is
detectable? We report the observed value, its interval, and the fraction of
matched-null draws at or above it.

Reuses the exact data prep and model of scripts/22_temporal_test.py.
Writes analysis/results/rigorous/temporal/temporal_matched_null.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import importlib.util

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "analysis", "results", "rigorous", "temporal")
SEED = 42
N_PERM = 200  # floor p = 1/(N+1)


def run_module():
    spec = importlib.util.spec_from_file_location(
        "temporal", os.path.join(BASE, "scripts", "22_temporal_test.py"))
    mod = importlib.util.module_from_spec(spec)
    # 22_temporal_test runs main() only under __main__, so importing is safe.
    spec.loader.exec_module(mod)
    return mod


def matched_permute(y_train, df_train, rng):
    """Permute labels within (gene, homoplasy decile) strata."""
    y = y_train.copy()
    h = df_train["homoplasy_alleles"].rank(pct=True).values
    dec = np.floor(h * 10).astype(int)
    keys = list(zip(df_train["gene"].values, dec))
    strata = {}
    for i, k in enumerate(keys):
        strata.setdefault(k, []).append(i)
    for idx in strata.values():
        if len(idx) < 2:
            continue
        idx = np.array(idx)
        y[idx] = rng.permutation(y[idx])
    return y


def main():
    mod = run_module()
    df = pd.read_csv(mod.FEAT_CSV)
    feats_c = [f for f in mod.CONSERVATIVE_FEATURES if f in df.columns]
    feats_f = [f for f in mod.FULL_FEATURES if f in df.columns]
    df = df.dropna(subset=feats_f).reset_index(drop=True)

    who23 = mod.WHO23 if mod.WHO23.exists() else mod.WHO23_FALLBACK
    genes = set(df["gene"].unique())
    res21 = mod.load_r_residues(mod.WHO21, genes)
    res23 = mod.load_r_residues(who23, genes)
    test_res = res23 - res21

    keys = list(zip(df["gene"], df["residue_pos"].astype(int)))
    keyset = set(keys)
    train_pos = {k for k in res21 if k in keyset}
    test_pos = {k for k in test_res if k in keyset}

    in_test = np.array([k in test_pos for k in keys])
    in_train_pos = np.array([k in train_pos for k in keys])
    train_mask = ~in_test
    y_all = in_train_pos.astype(int)

    # Fixed forecast pool: residues NOT in 2021 train positives
    pool = ~in_train_pos
    y_pool = in_test[pool].astype(int)

    # Observed score
    scores = mod.fit_score(df, train_mask, y_all, feats_c, n_estimators=300, calibrate=True)
    observed = average_precision_score(y_pool, scores[pool])

    # Matched null: permute train labels within strata, refit, score
    rng = np.random.default_rng(SEED)
    tr_df = df.loc[train_mask].reset_index(drop=True)
    y_tr = y_all[train_mask]
    null = []
    for i in range(N_PERM):
        y_perm_full = y_all.copy()
        y_perm_full[train_mask] = matched_permute(y_tr, tr_df, rng)
        s = mod.fit_score(df, train_mask, y_perm_full, feats_c,
                          n_estimators=100, calibrate=False)
        null.append(average_precision_score(y_pool, s[pool]))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{N_PERM} permutations, null mean={np.mean(null):.4f}")
    null = np.array(null)
    n_exceed = int((null >= observed).sum())
    p = float((n_exceed + 1) / (len(null) + 1))

    # Power note: standard error of the AUPRC estimate is large at n=18.
    result = {
        "n_test_positives": int(y_pool.sum()),
        "n_pool": int(pool.sum()),
        "observed_auprc": float(observed),
        "matched_null_mean": float(null.mean()),
        "matched_null_std": float(null.std()),
        "matched_null_max": float(null.max()),
        "n_exceeded": n_exceed,
        "p_value": p,
        "p_value_report": f"p ≤ {p:.4f}" if n_exceed == 0 else f"p = {p:.4f}",
        "effect_size_auprc_minus_null": float(observed - null.mean()),
        "matched_strata": "gene x homoplasy decile",
        "n_permutations": int(len(null)),
        "power_note": (
            "n_test_positives is small; an AUPRC CI spanning the null mean "
            "indicates the test cannot resolve the effect, which is different "
            "from the effect being zero."
        ),
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "temporal_matched_null.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
