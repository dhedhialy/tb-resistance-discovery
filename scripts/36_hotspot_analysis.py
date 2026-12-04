"""
Structural hotspot analysis for S450L-specific compensatory variants.

1. Rebuild the case/control cohorts from CRyPTIC.
2. Cluster enriched residues in 3D (DBSCAN, 15 A) within each subunit.
3. Test spatial clustering against gene-matched and within-gene nulls.
4. Compute isolate-level enrichment for each hotspot.
5. Save analysis/results/rigorous/epistasis_hotspots.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import fisher_exact
from sklearn.cluster import DBSCAN

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results", "rigorous")
STRUCT = os.path.join(BASE, "data", "structures")
OUT = os.path.join(RES, "epistasis_hotspots.json")

EPS = 15.0
MIN_SAMPLES = 2
N_PERM = 5000


def cohorts():
    d = pd.read_parquet(os.path.join(BASE, "data", "cryptic", "rpoABC_mutations.parquet"))
    ns = d[d.IS_NONSYNONYMOUS]
    rb = ns[ns.GENE == "rpoB"].groupby("UNIQUEID").MUTATION.apply(
        lambda s: ";".join(sorted(set(s))))
    single = rb[~rb.str.contains(";")]
    cases = set(single[single == "S450L"].index)
    controls = set(single[single != "S450L"].index)
    return ns, cases, controls


def main():
    ns, cases, controls = cohorts()
    variants = pd.read_csv(os.path.join(RES, "rpoabc_variants.csv"))
    nodes = pd.read_csv(os.path.join(STRUCT, "rpoabc_iface.csv")).dropna(subset=["x"])
    v = variants.merge(nodes[["gene", "residue_pos", "x", "y", "z", "iface_atom",
                              "dist_to_S450", "rel_position"]],
                       on=["gene", "residue_pos"], how="left").dropna(subset=["x"])

    # residue -> variants
    var_by_res = v.groupby(["gene", "residue_pos"]).mutation.apply(list).to_dict()
    iso_by_mut = ns.groupby("MUTATION").UNIQUEID.apply(set).to_dict()

    enriched = v[v.label == 1].drop_duplicates(["gene", "residue_pos"]).copy()
    clusters = []
    for gene in ["rpoA", "rpoC"]:
        p = enriched[enriched.gene == gene].copy()
        X = p[["x", "y", "z"]].values
        lab = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit_predict(X)
        p["cluster"] = lab
        for c in sorted(set(lab)):
            if c == -1:
                continue
            s = p[p.cluster == c]
            muts = [m for r in s.itertuples() for m in var_by_res[(r.gene, r.residue_pos)]]
            # isolate-level carriage
            carry = set().union(*[iso_by_mut[m] for m in muts])
            a = len(carry & cases)
            b = len(cases) - a
            cc = len(carry & controls)
            dd = len(controls) - cc
            orr = (a + 0.5) * (dd + 0.5) / ((b + 0.5) * (cc + 0.5))
            pval = fisher_exact([[a, b], [cc, dd]])[1]
            clusters.append(dict(
                gene=gene, cluster=int(c), n_residues=len(s),
                residues=s.sort_values("residue_pos").residue_pos.tolist(),
                mutations=sorted(muts), n_variants=len(muts),
                mean_pairwise_A=float(pdist(s[["x", "y", "z"]].values).mean()) if len(s) > 1 else 0.0,
                max_pairwise_A=float(pdist(s[["x", "y", "z"]].values).max()) if len(s) > 1 else 0.0,
                cases_with=int(a), controls_with=int(cc),
                odds_ratio=float(orr), fisher_p=float(pval),
                dist_to_S450_median=float(s.dist_to_S450.median()),
                interface_frac=float((s.iface_atom <= 5).mean()),
            ))

    clusters = sorted(clusters, key=lambda x: -x["n_residues"])
    for i, c in enumerate(clusters):
        c["hotspot_id"] = f"H{i+1}"

    # clustering permutation tests
    rng = np.random.default_rng(7)
    def mp(df):
        return float(pdist(df[["x", "y", "z"]].values).mean()) if len(df) > 1 else np.nan
    tests = {}
    for gene in ["rpoA", "rpoC"]:
        p = enriched[enriched.gene == gene]
        bg = nodes[nodes.gene == gene]
        obs = mp(p)
        null = np.array([mp(bg.sample(len(p), random_state=rng.integers(1e9))) for _ in range(N_PERM)])
        tests[gene] = dict(n_residues=int(len(p)), observed_mean_pairwise_A=obs,
                           null_mean=float(null.mean()), null_sd=float(null.std()),
                           p=float((1 + (null <= obs).sum()) / (N_PERM + 1)))
    # gene-matched combined null
    obs = mp(enriched)
    na = enriched.gene.value_counts().to_dict()
    null = []
    for _ in range(N_PERM):
        parts = [nodes[nodes.gene == g].sample(na.get(g, 0), random_state=rng.integers(1e9))
                 for g in ["rpoA", "rpoC"]]
        null.append(mp(pd.concat(parts)))
    null = np.array(null)
    tests["combined_gene_matched"] = dict(n_residues=int(len(enriched)),
                                          observed_mean_pairwise_A=obs,
                                          null_mean=float(null.mean()),
                                          null_sd=float(null.std()),
                                          p=float((1 + (null <= obs).sum()) / (N_PERM + 1)))

    out = dict(eps_A=EPS, min_samples=MIN_SAMPLES, n_permutations=N_PERM,
               n_cases=len(cases), n_controls=len(controls),
               n_enriched_residues=int(len(enriched)),
               n_enriched_variants=int((v.label == 1).sum()),
               clusters=clusters, clustering_tests=tests)
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
