#!/usr/bin/env python3
"""Stage 0.5: zero-shot structural vs ESM-2 mutation-effect benchmark.

Scores every eligible single mutant in the six pre-registered ProteinGym assays
with:
  - ESM-2 650M masked-marginal log-likelihood ratio
  - ProteinMPNN v_48_020 structure-conditioned log-likelihood ratio, averaged
    over K=16 pre-specified autoregressive decoding orders

Then applies the frozen gate in STAGE0_5_PROTOCOL.md. No model is trained or
fine-tuned on ProteinGym.

Usage:
  python3 scripts/61_stage0_5_score.py --quick
  python3 scripts/61_stage0_5_score.py
"""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "results", "stage0_5")
SCORE_DIR = os.path.join(OUT, "scores")
FIG_DIR = os.path.join(OUT, "figures")
os.makedirs(SCORE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

ASSAYS = [
    "ESTA_BACSU_Nutschel_2020",
    "NUSG_MYCTU_Tsuboyama_2023_2MI6",
    "BLAT_ECOLX_Stiffler_2015",
    "AMIE_PSEAE_Wrenbeck_2017",
    "PTEN_HUMAN_Matreyek_2021",
    "CCR5_HUMAN_Gill_2023",
]
AA20 = "ACDEFGHIKLMNPQRSTVWY"
MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
ORDER_SEED = 20261127
K_ORDERS = 16


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def abspath(rec):
    return os.path.normpath(os.path.join(ROOT, rec["path"]))


def load_and_verify_manifest():
    path = os.path.join(OUT, "run_manifest.json")
    with open(path) as f:
        m = json.load(f)
    records = [m["protocol"], m["inputs"]["proteingym_metadata"],
               m["inputs"]["dms_zip"], m["inputs"]["structures_zip"],
               m["inputs"]["proteinmpnn"]["weight"]]
    for assay in m["assay_list"]:
        records += [m["assays"][assay]["dms_csv"], m["assays"][assay]["pdb"]]
    for rec in records:
        p = abspath(rec)
        if not os.path.exists(p):
            raise SystemExit(f"missing Stage 0.5 input: {p}")
        if sha256(p) != rec["sha256"]:
            raise SystemExit(f"hash drift in Stage 0.5 input: {p}")
    for rel, rec in m["inputs"]["esm2"]["files"].items():
        p = abspath(rec)
        if not os.path.exists(p) or sha256(p) != rec["sha256"]:
            raise SystemExit(f"hash drift in ESM-2 snapshot file: {p}")
    return m


def load_assay(assay, meta):
    row = meta.loc[assay]
    seq = row.target_seq
    dms_path = os.path.join(ROOT, "data", "proteingym", "DMS_ProteinGym_substitutions", f"{assay}.csv")
    d = pd.read_csv(dms_path)
    d = d[d.mutant.str.fullmatch(r"[A-Z]\d+[A-Z]", na=False)].copy()
    d["pos"] = d.mutant.str.extract(r"^[A-Z](\d+)[A-Z]$")[0].astype(int)
    d["wt"] = d.mutant.str[0]
    d["mut"] = d.mutant.str[-1]
    d = d[d.wt.isin(list(AA20)) & d.mut.isin(list(AA20))]
    d = d[d.pos.between(1, len(seq))]
    d = d[np.isfinite(d.DMS_score)]
    # Exact sequence check: the distributed mutant sequence must agree with the
    # target sequence at every position.
    assert (d.wt.values == np.array([seq[p - 1] for p in d.pos])).all(), assay
    d = d.reset_index(drop=True)
    return d, seq


def esm_scores(seq, positions, tok, model, device, batch_size):
    """Return {1-based position: log-prob vector over the ESM vocabulary}."""
    enc = tok(seq, return_tensors="pt")
    ids0 = enc["input_ids"]
    assert ids0.shape[1] == len(seq) + 2, (ids0.shape, len(seq))
    out = {}
    positions = sorted(positions)
    for start in range(0, len(positions), batch_size):
        chunk = positions[start:start + batch_size]
        B = len(chunk)
        batch = ids0.repeat(B, 1)
        for j, p in enumerate(chunk):
            batch[j, p] = tok.mask_token_id
        batch = batch.to(device)
        with torch.inference_mode():
            logits = model(
                input_ids=batch, attention_mask=torch.ones_like(batch)
            ).logits
        idx = torch.arange(B, device=device)
        pos_t = torch.tensor(chunk, device=device)
        lp = torch.log_softmax(logits[idx, pos_t].float(), dim=-1).cpu().numpy()
        for j, p in enumerate(chunk):
            out[p] = lp[j]
    return out


def struct_logps(pdb_path, seq, model, device, assay_index):
    """Return (K, L, 21) per-order log-probabilities and the orders."""
    sys.path.insert(0, os.path.join(ROOT, "external", "ProteinMPNN"))
    from protein_mpnn_utils import parse_PDB

    pdb = parse_PDB(pdb_path)[0]
    if pdb["seq_chain_A"] != seq:
        raise SystemExit(f"structure/sequence mismatch: {pdb_path}")
    L = len(seq)
    coords = pdb["coords_chain_A"]
    X = torch.tensor(
        np.stack([coords[f"{a}_chain_A"] for a in ["N", "CA", "C", "O"]], axis=1),
        dtype=torch.float32,
    ).unsqueeze(0).to(device)
    mask = torch.ones(1, L, device=device)
    residue_idx = torch.arange(L, device=device).unsqueeze(0)
    chain_encoding = torch.ones(1, L, dtype=torch.long, device=device)
    chain_M = torch.ones(1, L, device=device)
    S = torch.tensor([[MPNN_ALPHABET.index(a) for a in seq]], dtype=torch.long, device=device)

    rng = np.random.default_rng(ORDER_SEED + assay_index)
    orders = [rng.permutation(L) for _ in range(K_ORDERS)]
    logps = []
    for order in orders:
        with torch.no_grad():
            lp = model(
                X, S, mask, chain_M, residue_idx, chain_encoding, None,
                use_input_decoding_order=True,
                decoding_order=torch.tensor(order, device=device).unsqueeze(0),
            )
        logps.append(lp[0].cpu().numpy())
    return np.stack(logps), np.stack(orders)


def dlogp(logp, positions, wt, mut):
    """log P(mut) - log P(wt) at each position from a (L, 21) log-prob table."""
    wi = np.array([MPNN_ALPHABET.index(a) for a in wt])
    mi = np.array([MPNN_ALPHABET.index(a) for a in mut])
    return logp[positions - 1, mi] - logp[positions - 1, wi]


def esm_dlogp(logp_by_pos, positions, wt, mut, tok):
    wi = np.array([tok.convert_tokens_to_ids(a) for a in wt])
    mi = np.array([tok.convert_tokens_to_ids(a) for a in mut])
    return np.array([
        logp_by_pos[p][m] - logp_by_pos[p][w]
        for p, w, m in zip(positions, wi, mi)
    ])


def paired_bootstrap(y, s_esm, s_struct, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if np.all(yy == yy[0]):
            continue
        r1 = float(spearmanr(s_esm[idx], yy).statistic)
        r2 = float(spearmanr(s_struct[idx], yy).statistic)
        if np.isfinite(r1) and np.isfinite(r2):
            deltas.append(r2 - r1)
    return np.array(deltas)


def top10_recall(y, score):
    k = max(1, int(round(0.1 * len(y))))
    true_del = set(np.argsort(y)[:k])
    pred_del = set(np.argsort(score)[:k])
    return len(true_del & pred_del) / k


def score_assay(assay, meta, tok, esm, mpnn, device, esm_batch, force):
    idx = ASSAYS.index(assay)
    row = meta.loc[assay]
    d, seq = load_assay(assay, meta)
    cache_key = hashlib.sha256(json.dumps({
        "protocol": sha256(os.path.join(ROOT, "STAGE0_5_PROTOCOL.md")),
        "dms": sha256(os.path.join(ROOT, "data", "proteingym", "DMS_ProteinGym_substitutions", f"{assay}.csv")),
        "pdb": sha256(os.path.join(ROOT, "data", "proteingym", "ProteinGym_AF2_structures", row.pdb_file)),
        "esm": "facebook/esm2_t33_650M_UR50D",
        "mpnn": "v_48_020",
        "K": K_ORDERS, "seed": ORDER_SEED,
    }, sort_keys=True).encode()).hexdigest()

    cache = os.path.join(SCORE_DIR, f"{assay}.csv")
    cache_meta = os.path.join(SCORE_DIR, f"{assay}.json")
    if not force and os.path.exists(cache) and os.path.exists(cache_meta):
        with open(cache_meta) as f:
            cm = json.load(f)
        if cm.get("cache_key") == cache_key:
            print(f"  cache hit: {assay}")
            return pd.read_csv(cache), cm

    t0 = time.time()
    positions = sorted(d.pos.unique())
    lp_esm = esm_scores(seq, positions, tok, esm, device, esm_batch)
    d["dlogP_esm2"] = esm_dlogp(lp_esm, d.pos.values, d.wt.values, d.mut.values, tok)

    t1 = time.time()
    lp_struct, orders = struct_logps(
        os.path.join(ROOT, "data", "proteingym", "ProteinGym_AF2_structures", row.pdb_file),
        seq, mpnn, "cpu", idx,
    )
    avg_lp = lp_struct.mean(axis=0)
    d["dlogP_struct"] = dlogp(avg_lp, d.pos.values, d.wt.values, d.mut.values)
    per_order = []
    for k in range(K_ORDERS):
        s = dlogp(lp_struct[k], d.pos.values, d.wt.values, d.mut.values)
        per_order.append(float(spearmanr(s, d.DMS_score).statistic))
    per_order = np.array(per_order)

    d.to_csv(cache, index=False)
    cm = {
        "assay": assay,
        "cache_key": cache_key,
        "n": int(len(d)),
        "n_positions": int(len(positions)),
        "seq_len": int(len(seq)),
        "esm_seconds": round(t1 - t0, 2),
        "struct_seconds": round(time.time() - t1, 2),
        "struct_rho_per_order_mean": float(per_order.mean()),
        "struct_rho_per_order_sd": float(per_order.std(ddof=1)),
        "struct_rho_per_order_min": float(per_order.min()),
        "struct_rho_per_order_max": float(per_order.max()),
        "orders_sha256": hashlib.sha256(orders.tobytes()).hexdigest(),
    }
    with open(cache_meta, "w") as f:
        json.dump(cm, f, indent=2)
    print(f"  {assay}: n={len(d)} positions={len(positions)} "
          f"esm={cm['esm_seconds']}s struct={cm['struct_seconds']}s "
          f"per-order rho={cm['struct_rho_per_order_mean']:.3f}±{cm['struct_rho_per_order_sd']:.3f}")
    return d, cm


def make_plot(assay, d, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"  skip plot {assay}: {e}")
        return False
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, col, title in zip(
        axes, ["dlogP_esm2", "dlogP_struct"], ["ESM-2 masked marginal", "ProteinMPNN"]
    ):
        ax.hexbin(d[col], d.DMS_score, gridsize=45, cmap="viridis", mincnt=1)
        ax.set_xlabel("Δ log P (mutant − wild type)")
        ax.set_title(f"{assay}\n{title}")
        ax.axhline(0, color="grey", lw=0.5)
    axes[0].set_ylabel("ProteinGym DMS score (higher = more functional)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="NUSG only, 50 bootstraps")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--esm-batch", type=int, default=16)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    manifest = load_and_verify_manifest()
    meta = pd.read_csv(os.path.join(ROOT, "data", "proteingym", "DMS_substitutions.csv")).set_index("DMS_id")
    assays = ["NUSG_MYCTU_Tsuboyama_2023_2MI6"] if args.quick else ASSAYS
    n_boot = 50 if args.quick else args.n_boot

    print(f"Loading ESM-2 650M on {args.device} ...")
    from transformers import EsmForMaskedLM, EsmTokenizer
    tok = EsmTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    esm = EsmForMaskedLM.from_pretrained("facebook/esm2_t33_650M_UR50D").to(args.device).eval()

    print("Loading ProteinMPNN v_48_020 on cpu ...")
    sys.path.insert(0, os.path.join(ROOT, "external", "ProteinMPNN"))
    from protein_mpnn_utils import ProteinMPNN
    ckpt = torch.load(
        os.path.join(ROOT, "external", "ProteinMPNN", "vanilla_model_weights", "v_48_020.pt"),
        map_location="cpu", weights_only=False,
    )
    mpnn = ProteinMPNN(
        num_letters=21, node_features=128, edge_features=128, hidden_dim=128,
        num_encoder_layers=3, num_decoder_layers=3, augment_eps=0.0,
        k_neighbors=ckpt["num_edges"], dropout=0.1,
    )
    mpnn.load_state_dict(ckpt["model_state_dict"])
    mpnn.eval()

    per_assay = {}
    for assay in assays:
        print(f"\n[{assay}]")
        d, cm = score_assay(assay, meta, tok, esm, mpnn, args.device, args.esm_batch, args.force)
        rho_esm = float(spearmanr(d.dlogP_esm2, d.DMS_score).statistic)
        rho_struct = float(spearmanr(d.dlogP_struct, d.DMS_score).statistic)
        tau_esm = float(kendalltau(d.dlogP_esm2, d.DMS_score).statistic)
        tau_struct = float(kendalltau(d.dlogP_struct, d.DMS_score).statistic)
        boot = paired_bootstrap(
            d.DMS_score.values, d.dlogP_esm2.values, d.dlogP_struct.values,
            n_boot, ORDER_SEED + 1000 + ASSAYS.index(assay),
        )
        lo, hi = (np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan))
        per_assay[assay] = {
            "n": int(len(d)),
            "n_positions": int(cm["n_positions"]),
            "seq_len": int(cm["seq_len"]),
            "rho_esm2": rho_esm,
            "rho_struct": rho_struct,
            "delta_rho": rho_struct - rho_esm,
            "delta_ci_low": float(lo),
            "delta_ci_high": float(hi),
            "kendall_esm2": tau_esm,
            "kendall_struct": tau_struct,
            "top10_recall_esm2": top10_recall(d.DMS_score.values, d.dlogP_esm2.values),
            "top10_recall_struct": top10_recall(d.DMS_score.values, d.dlogP_struct.values),
            "struct_rho_per_order_mean": cm["struct_rho_per_order_mean"],
            "struct_rho_per_order_sd": cm["struct_rho_per_order_sd"],
            "struct_rho_per_order_min": cm["struct_rho_per_order_min"],
            "struct_rho_per_order_max": cm["struct_rho_per_order_max"],
            "esm_seconds": cm["esm_seconds"],
            "struct_seconds": cm["struct_seconds"],
        }
        make_plot(assay, d, os.path.join(FIG_DIR, f"{assay}_scatter.png"))
        print(f"  rho ESM-2={rho_esm:.4f} struct={rho_struct:.4f} "
              f"delta={rho_struct-rho_esm:+.4f} CI [{lo:+.4f}, {hi:+.4f}]")

    deltas = np.array([per_assay[a]["delta_rho"] for a in assays])
    mean_delta = float(deltas.mean())
    rng = np.random.default_rng(ORDER_SEED + 2000)
    boot_means = np.array([
        float(np.mean(rng.choice(deltas, size=len(deltas), replace=True)))
        for _ in range(n_boot)
    ])
    mean_lo, mean_hi = np.percentile(boot_means, [2.5, 97.5])
    n_pos = int((deltas > 0).sum())
    harm = [a for a in assays if per_assay[a]["delta_rho"] < 0 and per_assay[a]["delta_ci_high"] < 0]
    criteria = {
        "mean_delta_rho_positive_and_ci_excludes_zero": bool(mean_delta > 0 and mean_lo > 0),
        "delta_rho_positive_in_at_least_4_of_6": bool(n_pos >= 4),
        "no_assay_significantly_harmed": bool(len(harm) == 0),
    }
    passed = bool(all(criteria.values()))
    across = {
        "assays": assays,
        "n_assays": len(assays),
        "mean_delta_rho": mean_delta,
        "mean_delta_rho_ci_low": float(mean_lo),
        "mean_delta_rho_ci_high": float(mean_hi),
        "n_assays_delta_positive": n_pos,
        "assays_significantly_harmed": harm,
        "criteria": criteria,
        "pass": passed,
    }

    result = {
        "stage": "0.5",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": manifest["protocol"]["sha256"],
        "n_bootstrap": n_boot,
        "per_assay": per_assay,
        "across_assays": across,
    }
    suffix = "_quick" if args.quick else ""
    with open(os.path.join(OUT, f"stage0_5_results{suffix}.json"), "w") as f:
        json.dump(result, f, indent=2)
    pd.DataFrame(per_assay).T.to_csv(os.path.join(OUT, f"stage0_5_per_assay{suffix}.csv"))
    print("\n=== ACROSS ASSAYS ===")
    print(json.dumps(across, indent=2))
    print(f"\nWrote {OUT}/stage0_5_results{suffix}.json")


if __name__ == "__main__":
    main()
