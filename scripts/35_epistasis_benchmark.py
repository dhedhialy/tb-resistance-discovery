"""
Three-way benchmark for the RNAP epistasis project.

Model 1  prior alone            ESM-2 masked-marginal score
Model 2  additive MLP           per-variant sequence features, no graph
Model 3  distance-gated GAT     8 A residue graph, lesion edges to rpoB S450

The graph encoder is shared across variants (one pass per batch); the variant's
prior and substitution deltas are injected at the readout.  The additive model
receives exactly the same features and differs only in the absence of the graph,
so the comparison isolates the value of structural context.

Evaluation: 5-fold StratifiedGroupKFold grouped by residue position, pooled
out-of-fold AUROC/AUPRC, bootstrap CIs, permutation null, paired bootstrap,
distance-logistic control, lesion-edge ablation, and two sensitivity analyses.

Frozen plan: analysis/results/rigorous/EPISTASIS_PLAN.md
Output:      analysis/results/rigorous/epistasis_benchmark.json
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results", "rigorous")
STRUCT = os.path.join(BASE, "data", "structures")
OUT = os.path.join(RES, "epistasis_benchmark.json")

STATIC = ["esm_wt_logprob", "sasa_relative", "hydrophobicity", "volume", "charge",
          "helix_propensity", "strand_propensity", "hbond", "rel_position",
          "interface", "degree_log"]
VAR = ["esm_prior", "d_hydrophobicity", "d_volume", "d_charge", "d_helix", "d_strand", "d_hbond"]
PROPS = ["hydrophobicity", "volume", "charge", "helix_propensity", "strand_propensity", "hbond"]

SEED = 42
EPOCHS = int(os.environ.get("EPOCHS", 200))
HIDDEN = 32
LAYERS = int(os.environ.get("LAYERS", 3))
DROPOUT = 0.3
BATCH = 32
LR = 1e-3
N_BOOT = 2000
N_PERM = int(os.environ.get("N_PERM", 200))
N_PERM_GAT = int(os.environ.get("N_PERM_GAT", 50))
PERM_EPOCHS = int(os.environ.get("PERM_EPOCHS", 100))
DEVICE = os.environ.get("DEVICE", "cpu")


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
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

    # static node features, standardised across all nodes
    Xs = nodes[STATIC].fillna(0.0).values.astype(np.float32)
    mu, sd = Xs.mean(0), Xs.std(0)
    sd[sd == 0] = 1
    Xs = (Xs - mu) / sd

    # variant features, standardised across variants
    Xv = v[VAR].values.astype(np.float32)
    vmu, vsd = Xv.mean(0), Xv.std(0)
    vsd[vsd == 0] = 1
    Xv = (Xv - vmu) / vsd

    # static graph tensor: node features + lesion flag
    Xstatic = np.zeros((len(nodes), Xs.shape[1] + 1), dtype=np.float32)
    Xstatic[:, :-1] = Xs
    Xstatic[lesion, -1] = 1.0

    # lesion edges: every node <-> S450 with true distance
    xyz = nodes[["x", "y", "z"]].values.astype(np.float32)
    d = np.linalg.norm(xyz - xyz[lesion], axis=1)
    d = np.nan_to_num(d, nan=99.0)
    src = np.concatenate([ei[0].numpy(), np.arange(len(nodes)), np.full(len(nodes), lesion)])
    dst = np.concatenate([ei[1].numpy(), np.full(len(nodes), lesion), np.arange(len(nodes))])
    dd = np.concatenate([ed.numpy(), d, d])
    keep = src != dst
    ei_les = torch.tensor(np.stack([src[keep], dst[keep]]), dtype=torch.long)
    ed_les = torch.tensor(dd[keep], dtype=torch.float32)

    vnode = torch.tensor(v.node.values)
    Xadd = torch.tensor(np.concatenate([Xs[v.node.values], Xv], axis=1))
    Xstatic = torch.tensor(Xstatic)

    # no-lesion ablation: 8 A graph only, lesion flag zeroed
    Xstatic_nl = Xstatic.clone()
    Xstatic_nl[:, -1] = 0.0

    return dict(v=v, Xstatic=Xstatic, Xstatic_nl=Xstatic_nl, Xvar=torch.tensor(Xv),
                vnode=vnode, ei=ei, ed=ed, ei_les=ei_les, ed_les=ed_les,
                lesion=lesion, dist_to_lesion=d, Xadd=Xadd,
                prior=torch.tensor(v.esm_prior.values.astype(np.float32)))


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def scatter_softmax(logits, index, n):
    m = torch.full((logits.shape[0], n), -1e9, device=logits.device)
    m.scatter_reduce_(1, index.unsqueeze(0).expand(logits.shape[0], -1), logits,
                      reduce="amax", include_self=True)
    e = torch.exp(logits - m[:, index])
    s = torch.zeros((logits.shape[0], n), device=logits.device).index_add_(1, index, e)
    return e / (s[:, index] + 1e-12)


class DGATLayer(nn.Module):
    def __init__(self, din, dout, dropout):
        super().__init__()
        self.W = nn.Linear(din, dout, bias=False)
        self.a_src = nn.Parameter(torch.randn(dout) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(dout) * 0.1)
        self.bias = nn.Parameter(torch.zeros(dout))
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dout)

    def forward(self, x, ei, ed):
        Wh = self.W(x)                                    # [B,N,H]
        src, dst = ei
        logit = (Wh[:, src] * self.a_src + Wh[:, dst] * self.a_dst).sum(-1)
        logit = F.leaky_relu(logit, 0.2) - ed.unsqueeze(0)  # exp(-d) gate in log space
        alpha = scatter_softmax(logit, dst, x.shape[1])
        out = torch.zeros_like(Wh)
        out.index_add_(1, dst, alpha.unsqueeze(-1) * Wh[:, src])
        out = self.drop(F.elu(out + self.bias))
        return self.norm(out + x) if x.shape[-1] == out.shape[-1] else self.norm(out)


class GraphModel(nn.Module):
    def __init__(self, n_static, n_var, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        dims = [n_static] + [hidden] * layers
        self.layers = nn.ModuleList([DGATLayer(dims[i], dims[i + 1], dropout)
                                     for i in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden + n_var, hidden), nn.ELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, ei, ed, vnode, vfeat):
        h = x.unsqueeze(0)                                # [1,N,F]
        for l in self.layers:
            h = l(h, ei, ed)
        z = torch.cat([h[0, vnode], vfeat], -1)
        return self.head(z).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, din, hidden=64, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, hidden), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden // 2), nn.ELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_torch(model, data, tr, te, kind, seed=SEED, epochs=EPOCHS):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    y = torch.tensor(data["v"].label.values.astype(np.float32))
    pw = torch.tensor((len(tr) - y[tr].sum()) / max(y[tr].sum(), 1), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    vnode = data["vnode"]

    if kind == "additive":
        X = data["Xadd"]
    elif kind in ("gat", "gat_nolesion"):
        X = data["Xstatic"] if kind == "gat" else data["Xstatic_nl"]
        ei, ed = (data["ei_les"], data["ed_les"]) if kind == "gat" else (data["ei"], data["ed"])
        Xv = data["Xvar"]

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            if kind == "additive":
                out = model(X[tr[idx]])
            else:
                out = model(X, ei, ed, vnode[tr[idx]], Xv[tr[idx]])
            loss = lossf(out, y[tr[idx]])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        if kind == "additive":
            return model(X[te]).numpy()
        return model(X, ei, ed, vnode[te], Xv[te]).numpy()


def run_cv(data, kind, folds, seed=SEED, epochs=EPOCHS):
    v = data["v"]
    oof = np.full(len(v), np.nan)
    for tr, te in folds:
        if kind == "prior":
            oof[te] = data["prior"][torch.tensor(te)].numpy()
        elif kind == "distlogit":
            Xf = np.stack([v.esm_prior.values, data["dist_to_lesion"][v.node.values]], 1)
            lr = LogisticRegression(max_iter=2000).fit(Xf[tr], v.label.values[tr])
            oof[te] = lr.predict_proba(Xf[te])[:, 1]
        elif kind == "additive":
            oof[te] = train_torch(MLP(data["Xadd"].shape[1]), data, tr, te, kind,
                                  seed=seed, epochs=epochs)
        else:
            oof[te] = train_torch(GraphModel(data["Xstatic"].shape[1], data["Xvar"].shape[1]),
                                  data, tr, te, kind, seed=seed, epochs=epochs)
    return oof


def metrics(y, s):
    return dict(auroc=float(roc_auc_score(y, s)),
                auprc=float(average_precision_score(y, s)))


def boot(y, s, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    a, p = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        a.append(roc_auc_score(y[idx], s[idx]))
        p.append(average_precision_score(y[idx], s[idx]))
    return dict(auroc_ci=[float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
                auprc_ci=[float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5))])


def main():
    t0 = time.time()
    data = load()
    v = data["v"]
    y = v.label.values
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
        v, y, groups=v.residue_pos.values))

    res = {"plan": "EPISTASIS_PLAN.md", "n_variants": len(v),
           "n_positive": int(y.sum()), "n_negative": int((1 - y).sum()),
           "n_positions": int(v.residue_pos.nunique()),
           "folds": [{"n_train": len(a), "n_test": len(b)} for a, b in folds],
           "models": {}}

    oofs = {}
    for kind in ["prior", "additive", "distlogit", "gat", "gat_nolesion"]:
        t = time.time()
        oofs[kind] = run_cv(data, kind, folds)
        m = metrics(y, oofs[kind])
        m.update(boot(y, oofs[kind]))
        m["seconds"] = round(time.time() - t, 1)
        res["models"][kind] = m
        print(kind, {k: round(x, 4) if isinstance(x, float) else x for k, x in m.items()}, flush=True)

    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        d.append(roc_auc_score(y[idx], oofs["gat"][idx]) -
                 roc_auc_score(y[idx], oofs["additive"][idx]))
    res["gat_minus_additive"] = {"mean": float(np.mean(d)),
                                 "ci": [float(np.percentile(d, 2.5)),
                                        float(np.percentile(d, 97.5))]}

    # permutation null
    null = {}
    for kind in ["prior", "additive", "gat"]:
        vals = []
        n_perm = N_PERM_GAT if kind == "gat" else N_PERM
        epochs = PERM_EPOCHS if kind in ("gat",) else EPOCHS
        for k in range(n_perm):
            yp = np.random.default_rng(1000 + k).permutation(y)
            if len(np.unique(yp)) < 2:
                continue
            vv = v.copy()
            vv["label"] = yp
            data_p = dict(data)
            data_p["v"] = vv
            oof = run_cv(data_p, kind, folds, seed=SEED + k, epochs=epochs)
            vals.append(roc_auc_score(yp, oof))
        obs = res["models"][kind]["auroc"]
        null[kind] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals)),
                      "max": float(np.max(vals)),
                      "p": float((1 + np.sum(np.array(vals) >= obs)) / (len(vals) + 1)),
                      "n": len(vals)}
        print("null", kind, null[kind], flush=True)
    res["permutation_null"] = null

    # sensitivity: positives vs the cleanly depleted variants only
    m = [i for i, r in v.iterrows()
         if r.label == 1 or ((r.odds_ratio <= 1) and (r.fisher_p >= 0.05))]
    yc = v.label.values[m]
    res["sensitivity_clean_negatives"] = {
        k: {"auroc": float(roc_auc_score(yc, oofs[k][m])), "n": len(m)}
        for k in oofs}

    res["spearman_vs_logOR"] = {
        k: float(spearmanr(oofs[k], np.log(v.odds_ratio)).statistic) for k in oofs}

    res["runtime_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
