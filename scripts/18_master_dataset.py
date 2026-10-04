"""Master dataset: the paper's full mutation search space, clustering-ready.

Grain: one row per SNV-accessible nucleotide change across all residues of the
13 resistance genes — the exact hypothesis space 04e enumerated and the paper
mined ("search space of 44,016 SNVs", paper.tex). Watchlist members carry
their official rank/scores; observed carriers come from the in-repo CRyPTIC
sample joined to phenotypes.

Columns:
  - identity: gene, locus, residue_pos, codon position, ref/alt nt, codons,
    wt/mut aa, mutation (AA notation), is_transition
  - mutation features: computed with 04e's own functions (blosum62,
    charge/size/hydrophobicity changes, ddG proxy, grantham proxy,
    fitness/resistance scores)
  - residue features: every column of the Stage-2 training table
    (residue_hotspot_data_with_docking.csv) verbatim, incl. is_hotspot +
    hotspot_probability
  - pipeline outcomes: on_watchlist, overall_rank, emergence_score,
    tier/label/pvalue_fdr (blank when not applicable — never fabricated)
  - observation: n_carriers + per-drug R/S tallies from the CRyPTIC sample
  - embedding: z-scored (mean-imputed), L2-normalized numeric feature vector
    -> Euclidean distance == monotone cosine, no NaNs: ready for k-means/DBSCAN

Output: analysis/results/master_dataset.csv  (target >= 40 MB)
"""
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF_GFF = ROOT / "reference/H37Rv.gff"
REF_FASTA = ROOT / "reference/H37Rv.fna"
RESIDUE = ROOT / "analysis/results/hotspot_model/residue_hotspot_data_with_docking.csv"
TIERS = ROOT / "analysis/results/forecasting/cryptic_tiered_validation.csv"
WATCHLIST = ROOT / "analysis/results/forecasting/emergence_watchlist.csv"
TAR = ROOT / "data/cryptic_supplement.tar.gz"
PHENO = ROOT / "data/metadata/cryptic_phenotypes.csv"
OUT = ROOT / "analysis/results/master_dataset.csv"
EMB_DP = 14

DRUGS = ["AMI", "BDQ", "CFZ", "DLM", "EMB", "ETH", "INH", "KAN",
         "LEV", "LZD", "MXF", "RIF", "RFB"]
TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}

spec = importlib.util.spec_from_file_location(
    "forecast04e", ROOT / "scripts/04e_mutation_forecasting.py")
m04e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04e)

# Defined inside 04e's main(); copied verbatim.
GENE_LOCUS = {
    "rpoB": "Rv0667", "katG": "Rv1908c", "embB": "Rv3795",
    "gyrA": "Rv0006", "gyrB": "Rv0005", "pncA": "Rv2043c",
    "rpsL": "Rv0682", "eis": "Rv2416c", "tap": "Rv1258c",
    "mmpR5": "Rv0678", "mmpL5": "Rv2680", "tlyA": "Rv1694",
    "inhA": "Rv1484",
}

# --- Enumerate the full search space (04e machinery + nt-level detail) ----
gff_genes = m04e.parse_gff_genes(REF_GFF)
genome = m04e.load_reference_genome(REF_FASTA)
res = pd.read_csv(RESIDUE)

cds_cache = {}
rows = []
for _, r in res.iterrows():
    gene, pos = r["gene"], int(r["residue_pos"])
    if gene not in cds_cache:
        locus = GENE_LOCUS.get(gene)
        cds_cache[gene] = m04e.extract_cds(gff_genes, genome, locus) if locus else (None, None)
    cds, prot = cds_cache[gene]
    if cds is None or pos < 1 or (pos - 1) * 3 + 3 > len(cds):
        continue
    wt_codon = cds[(pos - 1) * 3:(pos - 1) * 3 + 3]
    wt_aa = m04e.GENETIC_CODE.get(wt_codon, "X")
    if wt_aa in ("*", "X"):
        continue
    inner_dist = min(abs(pos - p) for p in m04e.CORE_BINDING.get(gene, set())) \
        if m04e.CORE_BINDING.get(gene) else 100
    dd = r.get("drug_distance", np.nan)
    drug_dist = None if pd.isna(dd) else float(dd)

    for cp in range(3):
        for nt in "ATGC":
            if nt == wt_codon[cp]:
                continue
            mut_codon = wt_codon[:cp] + nt + wt_codon[cp + 1:]
            mut_aa = m04e.GENETIC_CODE.get(mut_codon, "X")
            if mut_aa == wt_aa or mut_aa in ("*", "X"):
                continue
            m = {"wt_aa": wt_aa, "mut_aa": mut_aa,
                 "mutation": f"{wt_aa}{pos}{mut_aa}",
                 "is_transition": int((wt_codon[cp], nt) in TRANSITIONS)}
            feats = m04e.compute_mutation_features(m, inner_dist, drug_dist)
            rows.append({
                "gene": gene, "locus": GENE_LOCUS[gene], "residue_pos": pos,
                "codon_wt": wt_codon, "codon_mut": mut_codon,
                "codon_position": cp, "ref_nt": wt_codon[cp], "alt_nt": nt,
                **m, **feats,
            })

df = pd.DataFrame(rows)
print(f"enumerated SNV paths: {len(df)} (paper cites a 44,016-SNV search space)")

# --- Join residue features verbatim ---------------------------------------
# Join on (gene, residue_pos): the training table carries quirks (rpoB 1-31
# have wt_aa='0'; one trailing stop-position row per gene; mmpR5 rows beyond
# protein length). Enumerated wt_aa comes from the actual CDS; disagreements
# are flagged, not hidden.
res_no_rank = res.drop(columns=[c for c in ("rank", "hotspot_score", "locus")
                                if c in res.columns])
res_no_rank = res_no_rank.rename(columns={"wt_aa": "wt_aa_ref"})
df = df.merge(res_no_rank, on=["gene", "residue_pos"], how="left")
df["wt_aa_match"] = (df.wt_aa == df.wt_aa_ref).astype(int)
df = df.drop(columns=["wt_aa_ref"])
assert df["is_hotspot"].notna().all(), "residue join dropped rows"

# --- Pipeline outcomes (official values only; blank otherwise) ------------
wl = pd.read_csv(WATCHLIST)[["gene", "mutation", "overall_rank", "emergence_score"]]
df = df.merge(wl, on=["gene", "mutation"], how="left")
df["on_watchlist"] = df.overall_rank.notna().astype(int)

tiers = pd.read_csv(TIERS)[["tier", "label", "mutation", "gene",
                            "pvalue_fdr"]].drop_duplicates(["gene", "mutation"])
df = df.merge(tiers, on=["gene", "mutation"], how="left")

# --- Observed carriers from the in-repo CRyPTIC sample --------------------
import tarfile
with tarfile.open(TAR, "r:gz") as tar:
    member = next(m for m in tar.getmembers() if m.name.endswith("MUTATIONS_SAMPLE.csv.gz"))
    mut = pd.read_csv(
        gzip.GzipFile(fileobj=tar.extractfile(member)),
        usecols=["UNIQUEID", "GENE", "MUTATION"], low_memory=False)
pheno = pd.read_csv(PHENO, usecols=["UNIQUEID"] +
                    [f"{d}_BINARY_PHENOTYPE" for d in DRUGS])
mut = mut.merge(pheno, on="UNIQUEID", how="left")
obs = mut.groupby(["GENE", "MUTATION"], as_index=False).agg(
    n_carriers=("UNIQUEID", "size"),
    **{f"{d}_R": (f"{d}_BINARY_PHENOTYPE", lambda s: (s == "R").sum()) for d in DRUGS},
    **{f"{d}_S": (f"{d}_BINARY_PHENOTYPE", lambda s: (s == "S").sum()) for d in DRUGS},
).rename(columns={"GENE": "gene", "MUTATION": "mutation"})
df = df.merge(obs, on=["gene", "mutation"], how="left")
tally_cols = ["n_carriers"] + [f"{d}_{s}" for d in DRUGS for s in ("R", "S")]
df[tally_cols] = df[tally_cols].fillna(0).astype(int)

# --- Clustering-ready embedding -------------------------------------------
# Numeric features only; labels/outcomes excluded so clusters describe
# biology, not the answers.
exclude = {"is_hotspot", "is_cryptic_hotspot", "hotspot_probability",
           "on_watchlist", "overall_rank", "emergence_score", "tier",
           "wt_aa_match"} | set(tally_cols)
# Identity fields are not biology: keep them out of the clustering space.
exclude |= {"residue_pos", "codon_position", "is_transition"}
vec_cols = [c for c in df.select_dtypes("number").columns if c not in exclude]
X = df[vec_cols].to_numpy(dtype=float)
mean, std = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
Xs = (X - mean) / np.where(std == 0, 1, std)
norms = np.linalg.norm(np.nan_to_num(Xs), axis=1, keepdims=True)
Xs = np.nan_to_num(Xs / np.where(norms == 0, 1, norms))
df["embedding"] = [json.dumps([round(v, EMB_DP) for v in row]) for row in Xs]

id_cols = ["gene", "locus", "residue_pos", "codon_position", "ref_nt", "alt_nt",
           "codon_wt", "codon_mut", "wt_aa", "mut_aa", "mutation",
           "is_transition", "wt_aa_match"]
out_cols = (id_cols + vec_cols
            + ["is_hotspot", "hotspot_probability", "on_watchlist",
               "overall_rank", "emergence_score", "tier", "label", "pvalue_fdr"]
            + tally_cols + ["embedding"])
df[out_cols].to_csv(OUT, index=False)

# --- Self-checks -----------------------------------------------------------
size_mb = OUT.stat().st_size / 1e6
assert np.allclose(np.linalg.norm(Xs, axis=1), 1, atol=1e-4), "embeddings must be unit-norm"
spot = df[(df.gene == "rpoB") & (df.mutation == "S450L")]
assert len(spot) == 1 and spot.on_watchlist.iloc[0] == 1 and spot.n_carriers.iloc[0] > 0
q = df[(df.gene == "gyrB") & (df.mutation == "Q538L")]
assert len(q) == 1 and q.tier.iloc[0] == 4
a90t = df[(df.gene == "gyrA") & (df.mutation == "A90T")]
assert a90t.overall_rank.iloc[0] == 2
print(f"{OUT}\n  rows={len(df)} dims={len(vec_cols)} watchlist={int(df.on_watchlist.sum())} "
      f"observed={int((df.n_carriers > 0).sum())} size_MB={size_mb:.1f}")
