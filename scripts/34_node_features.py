"""
Per-residue node features for the RNAP graph.

  - relative solvent accessibility (Shrake-Rupley on 5UHC)
  - ESM-2 masked wild-type log-probability (conservation proxy, uniform across
    all three subunits; no external MSA required)
  - Kyte-Doolittle hydrophobicity, residue volume, formal charge, helix/strand
    propensity, H-bond capacity
  - graph degree and interface flag from the 8 A contact map

Output: data/structures/rpoabc_node_features.csv
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from transformers import AutoModelForMaskedLM, AutoTokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRUCT = os.path.join(BASE, "data", "structures")
PDB = os.path.join(STRUCT, "5UHC.pdb")
NODES = os.path.join(STRUCT, "rpoabc_nodes.csv")
OUT = os.path.join(STRUCT, "rpoabc_node_features.csv")
CACHE = os.path.join(STRUCT, "esm_wt_logprob.json")
MODEL = "facebook/esm2_t33_650M_UR50D"

KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2,
          I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9,
          Y=-1.3, V=4.2)
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1,
           H=153.2, I=166.7, L=166.7, K=168.6, M=162.9, F=189.9, P=112.7,
           S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
CHARGE = dict(A=0, R=1, N=0, D=-1, C=0, Q=0, E=-1, G=0, H=0.1, I=0, L=0, K=1,
              M=0, F=0, P=0, S=0, T=0, W=0, Y=0, V=0)
HELIX = dict(A=1.42, R=0.98, N=0.67, D=1.01, C=0.70, Q=1.11, E=1.51, G=0.57,
             H=1.00, I=1.08, L=1.21, K=1.16, M=1.45, F=1.13, P=0.57, S=0.77,
             T=0.83, W=1.08, Y=0.69, V=1.06)
STRAND = dict(A=0.83, R=0.93, N=0.89, D=0.54, C=1.19, Q=1.10, E=0.37, G=0.75,
              H=0.87, I=1.60, L=1.30, K=0.74, M=1.05, F=1.38, P=0.55, S=0.75,
              T=1.19, W=1.37, Y=1.47, V=1.70)
HBOND = dict(A=0, R=1, N=1, D=1, C=1, Q=1, E=1, G=0, H=1, I=0, L=0, K=1,
             M=0, F=0, P=0, S=1, T=1, W=1, Y=1, V=0)

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}


def sasa():
    p = PDBParser(QUIET=True)
    s = p.get_structure("5uhc", PDB)[0]
    ShrakeRupley().compute(s, level="R")
    out = {}
    for chain in ["A", "C", "D"]:
        for res in s[chain]:
            if res.id[0] != " ":
                continue
            out[(chain, res.id[1])] = res.sasa
    return out


@torch.no_grad()
def wt_logprob(seqs):
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = {g: [p for p in range(1, len(s) + 1)
                if f"{g}:{p}" not in cache] for g, s in seqs.items()}
    if any(todo.values()):
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForMaskedLM.from_pretrained(MODEL).to(device).eval()
        mask_id = tok.mask_token_id
        for g, positions in todo.items():
            if not positions:
                continue
            seq = seqs[g]
            enc = tok(seq, return_tensors="pt")
            ids0 = enc["input_ids"].to(device)
            am0 = enc["attention_mask"].to(device)
            B = 8
            for i in range(0, len(positions), B):
                chunk = positions[i:i + B]
                ids = ids0.repeat(len(chunk), 1)
                am = am0.repeat(len(chunk), 1)
                for j, p in enumerate(chunk):
                    ids[j, p] = mask_id
                lp = torch.log_softmax(model(input_ids=ids, attention_mask=am).logits.float(), -1)
                for j, p in enumerate(chunk):
                    wt = seq[p - 1]
                    cache[f"{g}:{p}"] = float(lp[j, p, tok.convert_tokens_to_ids(wt)])
                del lp
                if device == "mps":
                    torch.mps.empty_cache()
        json.dump(cache, open(CACHE, "w"))
    return cache


def main():
    nodes = pd.read_csv(NODES)
    seqs = json.load(open(os.path.join(STRUCT, "rpoabc_sequences.json")))
    sa = sasa()
    lp = wt_logprob(seqs)

    nodes["sasa"] = [sa.get((r.chain, r.residue_pos), np.nan) for r in nodes.itertuples()]
    nodes["esm_wt_logprob"] = [lp[f"{r.gene}:{r.residue_pos}"] for r in nodes.itertuples()]
    nodes["wt_aa"] = [seqs[r.gene][r.residue_pos - 1] for r in nodes.itertuples()]

    # relative SASA: normalise by max observed for that residue type
    nodes["sasa_relative"] = nodes.groupby("wt_aa").sasa.transform(
        lambda s: s / s.max() if s.notna().any() and s.max() > 0 else s)

    for name, table in [("hydrophobicity", KD), ("volume", VOL), ("charge", CHARGE),
                        ("helix_propensity", HELIX), ("strand_propensity", STRAND),
                        ("hbond", HBOND)]:
        nodes[name] = nodes.wt_aa.map(table)

    nodes.to_csv(OUT, index=False)
    print(nodes[["sasa", "sasa_relative", "esm_wt_logprob"]].describe().to_string())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
