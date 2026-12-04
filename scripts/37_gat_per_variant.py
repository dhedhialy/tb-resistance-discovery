"""
Per-variant distance-gated GAT (the architecture specified in the plan).

Each variant is a separate graph instance: the variant's ESM prior and
substitution deltas are written into its own node, the rpoB S450 node carries a
lesion flag, and distance-gated attention propagates the variant's effect
through the 8 A contact map and the lesion edges.

This is the expensive version (one graph pass per variant).  It is run once,
without a permutation null, and reported with a bootstrap CI.  The shared
encoder benchmark (script 35) supplies the permutation null.

Output: analysis/results/rigorous/gat_per_variant.json
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results", "rigorous")
STRUCT = os.path.join(BASE, "data", "structures")
OUT = os.path.join(RES, "gat_per_variant.json")

STATIC = ["esm_wt_logprob", "sasa_relative", "hydrophobicity", "volume", "charge",
          "helix_propensity", "strand_propensity", "hbond", "rel_position",
          "interface", "degree_log"]
VAR = ["esm_prior", "d_hydrophobicity", "d_volume", "d_charge", "d_helix", "d_strand", "d_hbond"]
PROPS = ["hydrophobicity", "volume", "charge", "helix_propensity", "strand_propensity", "hbond"]

SEED = 42
EPOCHS = int(os.environ.get("EPOCHS", 100))
HIDDEN = 32
LAYERS = 3
DROPOUT = 0.3
BATCH = 32
LR = 1e-3


def load():
    nodes = pd.read_csv(os.path.join(STRUCT, "rpoabc_node_features.csv"))
    nodes["degree_log"] = np.log1p(nodes.degree)
    g = np.load(os.path.join(STRUCT, "rpoabc_graph.npz"))
    ei = torch.tensor(g["edge_index"], dtype=torch.long)
    ed = torch.tensor(np.nan_to_num(g["edge_dist"], nan=8.0), dtype=torch.float32)

    v = pd.read_csv(os.path.join(RES, "rpoabc_variants.csv"))
    for p in PROPS:
        table = nodes.drop_duplicates("wt_aa").set_index("wt_aa")[p].to_dict()
        v[f"d_{p.replace('_propensity','')}"] = v.mut_aa.map(table) - v.wt_aa.map(table)
    node_of = {(r.gene, r.residue_pos): int(r.node) for r in nodes.itertuples()}
    v["node"] = [node_of[(r.gene, r.residue_pos)] for r in v.itertuples()]
    lesion = node_of[("rpoB", 450)]

    Xs = nodes[STATIC].fillna(0.0).values.astype(np.float32)
    mu, sd = Xs.mean(0), Xs.std(0); sd[sd == 0] = 1
    Xs = (Xs - mu) / sd
    Xv = v[VAR].values.astype(np.float32)
    vmu, vsd = Xv.mean(0), Xv.std(0); vsd[vsd == 0] = 1
    Xv = (Xv - vmu) / vsd

    N = len(nodes)
    X = np.zeros((len(v), N, Xs.shape[1] + 2 + Xv.shape[1]), dtype=np.float32)
    X[:, :, :Xs.shape[1]] = Xs[None]
    X[:, lesion, Xs.shape[1]] = 1.0
    for i, nd in enumerate(v.node):
        X[i, nd, Xs.shape[1] + 1] = 1.0
        X[i, nd, Xs.shape[1] + 2:] = Xv[i]

    xyz = nodes[["x", "y", "z"]].values.astype(np.float32)
    d = np.nan_to_num(np.linalg.norm(xyz - xyz[lesion], axis=1), nan=99.0)
    src = np.concatenate([ei[0].numpy(), np.arange(N), np.full(N, lesion)])
    dst = np.concatenate([ei[1].numpy(), np.full(N, lesion), np.arange(N)])
    dd = np.concatenate([ed.numpy(), d, d])
    keep = src != dst
    return dict(v=v, X=torch.tensor(X), lesion=lesion,
                ei=torch.tensor(np.stack([src[keep], dst[keep]]), dtype=torch.long),
                ed=torch.tensor(dd[keep], dtype=torch.float32))


def scatter_softmax(logits, index, n):
    m = torch.full((logits.shape[0], n), -1e9)
    m.scatter_reduce_(1, index.unsqueeze(0).expand(logits.shape[0], -1), logits,
                      reduce="amax", include_self=True)
    e = torch.exp(logits - m[:, index])
    s = torch.zeros((logits.shape[0], n)).index_add_(1, index, e)
    return e / (s[:, index] + 1e-12)


class Layer(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.W = nn.Linear(din, dout, bias=False)
        self.a_src = nn.Parameter(torch.randn(dout) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(dout) * 0.1)
        self.bias = nn.Parameter(torch.zeros(dout))
        self.drop = nn.Dropout(DROPOUT)
        self.norm = nn.LayerNorm(dout)

    def forward(self, x, ei, ed):
        Wh = self.W(x); src, dst = ei
        logit = (Wh[:, src] * self.a_src + Wh[:, dst] * self.a_dst).sum(-1)
        logit = F.leaky_relu(logit, 0.2) - ed.unsqueeze(0)
        alpha = scatter_softmax(logit, dst, x.shape[1])
        out = torch.zeros_like(Wh)
        out.index_add_(1, dst, alpha.unsqueeze(-1) * Wh[:, src])
        out = self.drop(F.elu(out + self.bias))
        return self.norm(out + x) if x.shape[-1] == out.shape[-1] else self.norm(out)


class GAT(nn.Module):
    def __init__(self, din):
        super().__init__()
        dims = [din] + [HIDDEN] * LAYERS
        self.layers = nn.ModuleList([Layer(dims[i], dims[i + 1]) for i in range(LAYERS)])
        self.head = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ELU(),
                                  nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))

    def forward(self, x, ei, ed, vnode):
        for l in self.layers:
            x = l(x, ei, ed)
        return self.head(x[torch.arange(x.shape[0]), vnode]).squeeze(-1)


def main():
    t0 = time.time()
    data = load()
    v = data["v"]; y = v.label.values
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
        v, y, groups=v.residue_pos.values))
    oof = np.full(len(v), np.nan)
    yt = torch.tensor(y.astype(np.float32))
    vnode = torch.tensor(v.node.values)

    for k, (tr, te) in enumerate(folds):
        torch.manual_seed(SEED + k)
        m = GAT(data["X"].shape[2])
        opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=1e-4)
        pw = torch.tensor((len(tr) - yt[tr].sum()) / max(yt[tr].sum(), 1))
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        for ep in range(EPOCHS):
            m.train()
            perm = torch.randperm(len(tr))
            for i in range(0, len(tr), BATCH):
                # numpy indexing with a 1-element torch tensor returns a 0-d
                # array, which would collapse the graph batch; use numpy.
                idx = perm[i:i + BATCH].numpy()
                opt.zero_grad()
                out = m(data["X"][tr[idx]], data["ei"], data["ed"], vnode[tr[idx]])
                loss = lossf(out, yt[tr[idx]])
                loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            oof[te] = m(data["X"][te], data["ei"], data["ed"], vnode[te]).numpy()
        print(f"fold {k+1}/5 done  {time.time()-t0:.0f}s", flush=True)

    auc = float(roc_auc_score(y, oof)); ap = float(average_precision_score(y, oof))
    rng = np.random.default_rng(SEED); bs = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        bs.append(roc_auc_score(y[idx], oof[idx]))
    out = dict(model="per_variant_distance_gated_gat", epochs=EPOCHS, layers=LAYERS,
               hidden=HIDDEN, auroc=auc, auprc=ap,
               auroc_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
               n_variants=int(len(v)), n_positive=int(y.sum()),
               runtime_seconds=round(time.time() - t0, 1))
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
