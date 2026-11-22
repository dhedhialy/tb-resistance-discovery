"""
Feasibility probe: is there a cell-state signal for Alzheimer pathology in
SEA-AD microglia beyond a donor-level pseudobulk baseline?

Target: Braak stage binarised at >= IV (high AD burden) vs < IV, per donor.
Unit of evaluation: DONOR (donor-held-out), never cell.

Baselines:
  B1 pseudobulk mean expression (all cells) + logistic regression
  B2 cell-level logistic regression, donor-held-out, predictions averaged per donor
  B3 cell-level MLP (torch), donor-held-out, predictions averaged per donor

Cell-level models use a capped subsample per donor so the probe finishes in
minutes; pseudobulk uses every cell. If B2/B3 do not beat B1 at the donor level,
the extra cell resolution adds no signal beyond donor-level expression.

Writes davidson/singlecell/feasibility_probe.json
"""
import json
import os
import time

import anndata as ad
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H5AD = os.path.join(os.path.expanduser("~"), "data", "seaad",
                    "SEA-AD_Microglia-and-Immune_multiregional.h5ad")
OUT = os.path.join(BASE, "davidson", "singlecell", "feasibility_probe.json")
SEED = 42
CAP_PER_DONOR = 400
N_FOLDS = 5


def normalise(X):
    import scipy.sparse as sp
    X = sp.csr_matrix(X)
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1.0
    X = X.multiply((1e4 / lib)[:, None])
    X.data = np.log1p(X.data)
    return X.tocsr()


def main():
    t0 = time.time()
    a = ad.read_h5ad(H5AD)
    obs = a.obs
    y_don = obs.groupby("Donor ID", observed=True)["Braak"].first().astype(str)
    roman = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
    braak_num = y_don.str.extract(r"Braak\s*([IVX0]+)")[0].map(roman).astype(float)
    ok = braak_num.notna()
    donor_y = (braak_num >= 4).astype(int)[ok]
    donors = obs["Donor ID"].astype(str).values
    donor_mask = np.isin(donors, donor_y.index.values.astype(str))
    a = a[donor_mask].copy()
    obs = a.obs
    donors = obs["Donor ID"].astype(str).values
    y_cell = obs["Donor ID"].map(donor_y).astype(int).values
    uniq = np.unique(donors)
    print(f"cells {a.n_obs}, donors {len(uniq)}, "
          f"positive donors {int(donor_y.sum())}/{len(donor_y)}  [{time.time()-t0:.1f}s]")

    X = normalise(a.X)
    pb = np.vstack([np.asarray(X[donors == d].mean(0)).ravel() for d in uniq])
    hvg = np.argsort(pb.var(0))[-2000:]
    print(f"HVGs kept: {len(hvg)}  [{time.time()-t0:.1f}s]")

    # capped per-donor subsample for cell-level models
    rng = np.random.default_rng(SEED)
    idx = []
    for d in uniq:
        di = np.where(donors == d)[0]
        if len(di) > CAP_PER_DONOR:
            di = rng.choice(di, CAP_PER_DONOR, replace=False)
        idx.append(di)
    idx = np.concatenate(idx)
    Xs = np.asarray(X[idx][:, hvg].todense(), dtype=np.float32)
    ds = donors[idx]
    ys = y_cell[idx]
    print(f"cell subsample {Xs.shape}  [{time.time()-t0:.1f}s]")

    yp = np.array([donor_y[d] for d in uniq])
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    def donor_metrics(pred_cell, ds_):
        dp = np.array([pred_cell[ds_ == d].mean() for d in uniq])
        return {"auroc": float(roc_auc_score(yp, dp)),
                "auprc": float(average_precision_score(yp, dp)),
                "n_donors": int(len(yp)), "n_pos": int(yp.sum())}

    res = {}
    # B1 pseudobulk
    preds = np.zeros(len(uniq))
    for tr, te in kf.split(uniq):
        sc = StandardScaler().fit(pb[tr][:, hvg])
        clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(pb[tr][:, hvg]), yp[tr])
        preds[te] = clf.predict_proba(sc.transform(pb[te][:, hvg]))[:, 1]
    res["B1_pseudobulk_logistic"] = {"auroc": float(roc_auc_score(yp, preds)),
                                    "auprc": float(average_precision_score(yp, preds)),
                                    "n_donors": int(len(yp)), "n_pos": int(yp.sum())}
    print(f"B1 done  [{time.time()-t0:.1f}s]")

    # B2 cell logistic
    pc = np.zeros(len(Xs))
    for tr, te in kf.split(uniq):
        trm = np.isin(ds, uniq[tr]); tem = np.isin(ds, uniq[te])
        sc = StandardScaler().fit(Xs[trm])
        clf = LogisticRegression(max_iter=1000, C=0.01).fit(sc.transform(Xs[trm]), ys[trm])
        pc[tem] = clf.predict_proba(sc.transform(Xs[tem]))[:, 1]
    res["B2_cell_logistic"] = donor_metrics(pc, ds)
    print(f"B2 done  [{time.time()-t0:.1f}s]")

    # B3 cell MLP
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    pm = np.zeros(len(Xs))
    for tr, te in kf.split(uniq):
        trm = np.isin(ds, uniq[tr]); tem = np.isin(ds, uniq[te])
        sc = StandardScaler().fit(Xs[trm])
        Xt = torch.tensor(sc.transform(Xs[trm]), dtype=torch.float32)
        yt = torch.tensor(ys[trm], dtype=torch.float32).unsqueeze(1)
        Xe = torch.tensor(sc.transform(Xs[tem]), dtype=torch.float32)
        net = nn.Sequential(nn.Linear(Xt.shape[1], 64), nn.ReLU(), nn.Dropout(0.3),
                            nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
        opt = torch.optim.Adam(net.parameters(), lr=0.003, weight_decay=1e-3)
        lossf = nn.BCELoss()
        dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, yt),
                                         batch_size=4096, shuffle=True)
        for _ in range(8):
            for xb, yb in dl:
                opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step()
        with torch.no_grad():
            pm[tem] = net(Xe).numpy().ravel()
    res["B3_cell_mlp"] = donor_metrics(pm, ds)
    print(f"B3 done  [{time.time()-t0:.1f}s]")

    res["_meta"] = {"target": "Braak >= IV (donor-level)",
                    "unit": "donor (5-fold, donor-held-out)",
                    "cells_full": int(a.n_obs), "cells_subsample": int(len(Xs)),
                    "cap_per_donor": CAP_PER_DONOR, "donors": int(len(uniq)),
                    "note": "Cell-level models must beat B1 at donor level to add signal."}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
