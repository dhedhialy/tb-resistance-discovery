"""
Foundation-model variant prior + variant table for the RNAP epistasis project.

AlphaMissense was trained and released for the human proteome only; there is no
M. tuberculosis AlphaMissense table.  The open, locally reproducible equivalent
used here is the ESM-2 masked-marginal log-likelihood ratio:

    prior(v) = log p(mut | context) - log p(wt | context)

with a single residue masked.  This is the same "isolated variant effect"
quantity AlphaMissense provides (pathogenicity of a substitution considered
alone), computed from the protein language model rather than a human-trained
supervised head.

Outputs
    data/structures/rpoabc_sequences.json
    analysis/results/rigorous/rpoabc_variants.csv      (features + label + prior)
"""
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.stats import fisher_exact
from transformers import AutoModelForMaskedLM, AutoTokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
STRUCT = os.path.join(BASE, "data", "structures")
MODEL = "facebook/esm2_t33_650M_UR50D"
CACHE = os.path.join(RES, "rigorous", "esm_prior_cache.json")
OUT = os.path.join(RES, "rigorous", "rpoabc_variants.csv")

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
STANDARD = set(AA3.values())


# --------------------------------------------------------------------------
# 1. H37Rv protein sequences
# --------------------------------------------------------------------------
def extract_sequences():
    out_path = os.path.join(STRUCT, "rpoabc_sequences.json")
    if os.path.exists(out_path):
        return json.load(open(out_path))

    seq = []
    for line in open(os.path.join(BASE, "reference", "H37Rv.fna")):
        if line.startswith(">"):
            continue
        seq.append(line.strip())
    genome = "".join(seq)

    table = {}
    bases = "TCAG"
    aas = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
    code = {}
    i = 0
    for a in bases:
        for b in bases:
            for c in bases:
                code[a + b + c] = aas[i]
                i += 1

    targets = {"rpoA": "Rv3457c", "rpoB": "Rv0667", "rpoC": "Rv0668"}
    for line in open(os.path.join(BASE, "reference", "H37Rv.gff")):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 9 or f[2] != "CDS":
            continue
        for gene, rv in targets.items():
            if rv in f[8] and "pseudo" not in f[8]:
                s, e, strand = int(f[3]), int(f[4]), f[6]
                nt = genome[s - 1:e]
                if strand == "-":
                    nt = nt.translate(str.maketrans("ACGT", "TGCA"))[::-1]
                prot = "".join(code.get(nt[j:j + 3], "X") for j in range(0, len(nt) - 2, 3))
                if prot.endswith("*"):
                    prot = prot[:-1]
                table[gene] = prot
    assert set(table) == {"rpoA", "rpoB", "rpoC"}, table.keys()
    json.dump(table, open(out_path, "w"))
    return table


# --------------------------------------------------------------------------
# 2. Variant table + case-case enrichment label
# --------------------------------------------------------------------------
def parse_mut(m):
    mt = re.fullmatch(r"([A-Z])(\d+)([A-Z])", str(m).strip())
    if not mt:
        return None
    wt, pos, mut = mt.group(1), int(mt.group(2)), mt.group(3)
    if wt not in STANDARD or mut not in STANDARD:
        return None
    return wt, pos, mut


def build_variants(seqs):
    d = pd.read_parquet(os.path.join(BASE, "data", "cryptic", "rpoABC_mutations.parquet"))
    ns = d[d.IS_NONSYNONYMOUS]
    rb = ns[ns.GENE == "rpoB"].groupby("UNIQUEID").MUTATION.apply(
        lambda s: ";".join(sorted(set(s))))
    single = rb[~rb.str.contains(";")]
    cases = set(single[single == "S450L"].index)
    controls = set(single[single != "S450L"].index)

    rows = []
    for gene in ["rpoA", "rpoC"]:
        sub = ns[ns.GENE == gene]
        ids = sub.groupby("MUTATION").UNIQUEID.apply(set)
        for mut, iso in ids.items():
            parsed = parse_mut(mut)
            if parsed is None:
                continue
            wt, pos, alt = parsed
            seq = seqs[gene]
            if pos > len(seq) or seq[pos - 1] != wt:
                continue
            a = len(iso & cases)
            c = len(iso & controls)
            if a + c < 10:
                continue
            b = len(cases) - a
            dd = len(controls) - c
            orr = (a + 0.5) * (dd + 0.5) / ((b + 0.5) * (c + 0.5))
            p = fisher_exact([[a, b], [c, dd]])[1]
            rows.append(dict(gene=gene, residue_pos=pos, wt_aa=wt, mut_aa=alt,
                             mutation=mut, n_cases=a, n_controls=c,
                             prev_cases=a / len(cases), prev_controls=c / len(controls),
                             odds_ratio=orr, fisher_p=p))
    v = pd.DataFrame(rows)
    v["label"] = ((v.odds_ratio >= 2) & (v.fisher_p < 0.01)).astype(int)
    return v


# --------------------------------------------------------------------------
# 3. ESM-2 masked-marginal prior
# --------------------------------------------------------------------------
@torch.no_grad()
def esm_priors(seqs, variants):
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = []
    for _, r in variants.iterrows():
        key = f"{r.gene}:{r.residue_pos}:{r.wt_aa}:{r.mut_aa}"
        if key not in cache:
            todo.append(key)
    todo = sorted(set(todo))

    if todo:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForMaskedLM.from_pretrained(MODEL).to(device).eval()
        mask_id = tok.mask_token_id

        # group by gene so each sequence is encoded once
        by_gene = {}
        for key in todo:
            gene, pos, wt, mut = key.split(":")
            by_gene.setdefault(gene, []).append((int(pos), wt, mut, key))

        for gene, items in by_gene.items():
            seq = seqs[gene]
            enc = tok(seq, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            pos_list = sorted({p for p, _, _, _ in items})
            # batch masked copies
            B = 8
            logprobs = {}
            for i in range(0, len(pos_list), B):
                chunk = pos_list[i:i + B]
                ids = input_ids.repeat(len(chunk), 1)
                am = attn.repeat(len(chunk), 1)
                for j, p in enumerate(chunk):
                    ids[j, p] = mask_id  # token 0 is <cls>, residue p is at index p
                out = model(input_ids=ids, attention_mask=am).logits
                lp = torch.log_softmax(out.float(), dim=-1)
                for j, p in enumerate(chunk):
                    logprobs[p] = lp[j, p].cpu()
                del out, lp
                if device == "mps":
                    torch.mps.empty_cache()
            for p, wt, mut, key in items:
                row = logprobs[p]
                wt_id = tok.convert_tokens_to_ids(wt)
                mut_id = tok.convert_tokens_to_ids(mut)
                cache[key] = float(row[mut_id] - row[wt_id])
                cache[key + ":wt"] = float(row[wt_id])
        json.dump(cache, open(CACHE, "w"))

    variants["esm_prior"] = [
        cache[f"{r.gene}:{r.residue_pos}:{r.wt_aa}:{r.mut_aa}"]
        for _, r in variants.iterrows()]
    return variants


def main():
    seqs = extract_sequences()
    for g, s in seqs.items():
        print(g, len(s))
    v = build_variants(seqs)
    print("variants:", len(v), "positives:", int(v.label.sum()))
    v = esm_priors(seqs, v)
    v.to_csv(OUT, index=False)
    print("wrote", OUT)
    print(v.groupby(["gene", "label"]).size().to_string())


if __name__ == "__main__":
    main()
