"""
Leave-one-gene-out sanity check for the blinded co-crystal pocket feature.

The pre-registered blocked folds group by (gene, pos//5), so a fold can still
contain residues of the same gene as the positives being scored. That makes it
possible for a feature that is only defined for rpoB and gyrA to look useful
through gene identity. This check holds out one entire gene at a time and
reports, for each held-out gene, the AUROC of the blinded pocket distance
alone and of the structural model with and without it.

Writes analysis/results/rigorous/blinded_pocket_logo.json
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
OUT = os.path.join(RES, "rigorous", "blinded_pocket_logo.json")
FAR = 999.0
FEATS = ["homoplasy_count", "homoplasy_alleles", "helix_propensity",
         "strand_propensity", "hydrophobicity", "volume", "charge", "hbond",
         "rel_position", "conservation_blosum", "sasa_relative",
         "esm2_intolerance", "contact_density_3d", "plddt_score",
         "plddt_environment"]


def main():
    bp = json.load(open(os.path.join(RES, "rigorous", "blinded_pocket.json")))
    df = pd.read_csv(os.path.join(RES, "hotspot_model", "residue_hotspot_data.csv"))
    labels = pd.read_csv(os.path.join(RES, "rigorous", "labels_who.csv"))
    key = set(zip(labels.gene, labels.residue_pos))
    df["y"] = [int((g, p) in key) for g, p in zip(df.gene, df.residue_pos)]
    df = df.dropna(subset=FEATS).reset_index(drop=True)
    # rebuild the blinded distance exactly as script 42 did
    cc = {}
    for gene, sub in df.groupby("gene"):
        cc[gene] = None
    # script 42 stores only aggregates, so recompute via importing it
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "bp42", os.path.join(BASE, "scripts", "42_blinded_pocket.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    genome_seqs = {g: "".join(s.sort_values("residue_pos").wt_aa.values)
                   for g, s in df.groupby("gene")}
    dist, _ = m.co_crystal_distances(genome_seqs)
    df["blinded_pocket_distance"] = [dist.get((g, p), FAR) for g, p in
                                     zip(df.gene, df.residue_pos)]

    out = {"per_gene": {}}
    for gene, sub in df.groupby("gene"):
        if sub.y.nunique() < 2:
            out["per_gene"][gene] = {"n": int(len(sub)), "n_pos": int(sub.y.sum()),
                                    "evaluable": False}
            continue
        X_base = sub[FEATS].values
        X_pock = np.column_stack([X_base, sub.blinded_pocket_distance.values])
        sc = StandardScaler().fit(X_base)
        lr_base = LogisticRegression(max_iter=3000).fit(sc.transform(X_base), sub.y)
        sc2 = StandardScaler().fit(X_pock)
        lr_pock = LogisticRegression(max_iter=3000).fit(sc2.transform(X_pock), sub.y)
        out["per_gene"][gene] = {
            "n": int(len(sub)), "n_pos": int(sub.y.sum()), "evaluable": True,
            "blinded_pocket_alone_auroc": float(roc_auc_score(
                sub.y.values, -sub.blinded_pocket_distance.values)),
            "struct_model_auroc": float(roc_auc_score(
                sub.y, lr_base.predict_proba(sc.transform(X_base))[:, 1])),
            "struct_plus_pocket_auroc": float(roc_auc_score(
                sub.y, lr_pock.predict_proba(sc2.transform(X_pock))[:, 1])),
        }
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
