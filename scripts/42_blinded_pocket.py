"""
Blinded pocket-distance features for the TB hotspot model.

Why: the pre-registered pocket features (inner_distance, drug_proximity,
contact_density_seq) are computed from curated residue lists that were partly
assembled from known resistance positions, so 25/27 WHO positives sit inside
them by construction (scripts/39_leakage_ablation.py). Dropping the features
answers "does the model work without them"; it does not answer "is there real
signal in pocket geometry". This script rebuilds the pocket definitions from
structure alone, blind to every label:

  co-crystal pocket  for genes with a co-crystal in data/pdb/crystal/
                     (5UHB rpoB+RIF, 5BS8 gyrA+MFX): min heavy-atom distance
                     from each residue to the ligand. The pocket is the
                     ligand, never a residue list, so no label can enter it.
  blinded proxy      for every gene: buried and concave surface, i.e. low
                     relative SASA plus high 3D contact density. Pure
                     geometry, never consults a catalogue.

Residues in genes without a co-crystal get the co-crystal feature filled with
a large distance (treated as "far"), and the coverage is reported.

Evaluated under the pre-registered folds, labels and metric. Writes
analysis/results/rigorous/blinded_pocket.json
"""
import json
import os

import numpy as np
import pandas as pd
from Bio import pairwise2
from Bio.PDB import PDBParser
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
CRYST = os.path.join(BASE, "data", "pdb", "crystal")
OUT = os.path.join(RES, "rigorous", "blinded_pocket.json")
SEED = 42
BLOCK = 5
FAR = 999.0

FEATURES = [
    "homoplasy_count", "homoplasy_alleles",
    "helix_propensity", "strand_propensity", "hydrophobicity",
    "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq",
    "sasa_relative", "esm2_intolerance", "contact_density_3d",
    "plddt_score", "plddt_environment",
]
NO_SEQ_CONTACT = [f for f in FEATURES if f != "contact_density_seq"]
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}


def co_crystal_distances(genome_seqs):
    """{(gene, h37rv_pos): min heavy-atom distance to ligand} from co-crystals."""
    specs = [("rpoB", "5UHB", "C", "RFP"), ("gyrA", "5BS8", "A", "MFX")]
    out = {}
    used = {}
    for gene, code, chain, lig in specs:
        path = os.path.join(CRYST, f"{code}.pdb")
        if not os.path.exists(path) or gene not in genome_seqs:
            continue
        s = PDBParser(QUIET=True).get_structure(code, path)[0]
        lig_coords = np.vstack([[a.coord for a in r.get_atoms()]
                                for r in s.get_residues()
                                if r.get_resname().strip() == lig]) if \
            any(r.get_resname().strip() == lig for r in s.get_residues()) else None
        if lig_coords is None or not len(lig_coords):
            continue
        pdb_seq, pdb_pos, pdb_xyz = [], [], {}
        for res in s[chain]:
            if res.id[0] != " ":
                continue
            aa = AA3.get(res.get_resname(), "X")
            if aa == "X":
                continue
            pdb_seq.append(aa)
            pdb_pos.append(res.id[1])
            pdb_xyz[res.id[1]] = np.array([a.coord for a in res.get_atoms()])
        gen_seq = genome_seqs[gene]
        # map crystal numbering -> H37Rv numbering by global alignment
        aln = pairwise2.align.globalms("".join(pdb_seq), gen_seq, 2, -1, -2, -1)[0]
        pdb_to_gen, i, j = {}, 0, 0
        for a, b in zip(aln.seqA, aln.seqB):
            if a != "-":
                i += 1
            if b != "-":
                j += 1
            if a != "-" and b != "-":
                pdb_to_gen[pdb_pos[i - 1]] = j
        n = 0
        for pdb_res, xyz in pdb_xyz.items():
            g = pdb_to_gen.get(pdb_res)
            if g is None:
                continue
            d = float(np.min(np.linalg.norm(xyz[:, None] - lig_coords[None], axis=-1)))
            out[(gene, g)] = d
            n += 1
        used[gene] = {"pdb": code, "ligand": lig, "n_mapped": n}
    return out, used


def main():
    df = pd.read_csv(os.path.join(RES, "hotspot_model", "residue_hotspot_data.csv"))
    labels = pd.read_csv(os.path.join(RES, "rigorous", "labels_who.csv"))
    key = set(zip(labels.gene, labels.residue_pos))
    df["y"] = [int((g, p) in key) for g, p in zip(df.gene, df.residue_pos)]
    df = df.dropna(subset=FEATURES).reset_index(drop=True)

    genome_seqs = {g: "".join(sub.sort_values("residue_pos").wt_aa.values)
                   for g, sub in df.groupby("gene")}
    cc, used = co_crystal_distances(genome_seqs)
    df["blinded_pocket_distance"] = [cc.get((g, p), FAR) for g, p in
                                     zip(df.gene, df.residue_pos)]
    n_cov = int((df.blinded_pocket_distance < FAR).sum())
    df["buried_concave"] = (-df.sasa_relative.rank(pct=True)
                            + df.contact_density_3d.rank(pct=True))

    out = {"n": int(len(df)), "n_pos": int(df.y.sum()),
           "co_crystal": {"genes": used,
                          "n_residues_covered": n_cov,
                          "coverage_note": f"{n_cov}/{len(df)} panel residues are in genes with a co-crystal; the rest are set to {FAR}"}}

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
        df, df.y, groups=(df.gene.astype(str) + "_" + (df.residue_pos // BLOCK).astype(str)).values))

    def oof(feats):
        X = df[feats].values
        s = np.full(len(df), np.nan)
        for tr, te in folds:
            sc = StandardScaler().fit(X[tr])
            base = XGBClassifier(scale_pos_weight=10, max_depth=6, learning_rate=0.05,
                                 n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                                 eval_metric="logloss", random_state=SEED)
            m = CalibratedClassifierCV(base, method="sigmoid", cv=5)
            m.fit(sc.transform(X[tr]), df.y.values[tr])
            s[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
        return s

    sets = {"structure_plus_cocrystal_pocket": NO_SEQ_CONTACT + ["blinded_pocket_distance"],
            "structure_plus_blinded_proxy": NO_SEQ_CONTACT + ["buried_concave"],
            "structure_only_no_curated": NO_SEQ_CONTACT}
    for name, feats in sets.items():
        s = oof(feats)
        out[name] = {"n_features": len(feats),
                     "auroc": float(roc_auc_score(df.y, s)),
                     "auprc": float(average_precision_score(df.y, s))}

    # single-feature ranking (higher score = closer)
    for name, col in [("cocrystal_pocket_alones", -df.blinded_pocket_distance.values),
                      ("buried_concave_alone", df.buried_concave.values)]:
        out[name] = {"auroc": float(roc_auc_score(df.y, col)),
                     "auprc": float(average_precision_score(df.y, col))}

    # how do the label-blind pocket distances compare to the curated ones?
    out["curated_vs_blinded"] = {
        "spearman_inner_distance": float(df[["inner_distance", "blinded_pocket_distance"]]
                                         .corr(method="spearman").iloc[0, 1]),
        "n_pos_at_cocrystal_pocket_leq_10A": int(((df.y == 1) &
                                                  (df.blinded_pocket_distance <= 10)).sum()),
        "n_pos_total": int(df.y.sum()),
    }
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
