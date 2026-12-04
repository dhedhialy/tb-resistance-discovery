# Honest temporal report (for Davidson / Dr. Lei)

## Answers to the two direct questions

### 1. Was the first model committed and hashed before the next run?

**No.**

| Artifact | SHA-256 | Git status |
|---|---|---|
| First-look metrics (`temporal_metrics.json`) | `935729f8e70ec332b42ab39421c33bbffbee2e30184937d05f10c8106c217c62` | **Untracked** — never committed before tuning |
| Boosted (`temporal_boosted.json`) | `d1bb5e2e65dbc1f392fc905e72e946853c9aa34b1f8054a13d799c969fa823d2` | Untracked |
| Quality (`temporal_quality.json`) | `b4c21c8a71cf84f984d9521241fde7a9ed080b7d8aaac8d4171f4aa406c54672` | Untracked |

The `analysis/results/rigorous/temporal/` directory and `scripts/22b_*.py` / `22c_*.py` were created in an agent session on the `rigorous-validation` branch and were **not** frozen in git before the 0.670 / 0.824 iterations. The SHA-256 values above are file hashes computed after the fact; they are **not** a pre-registered freeze.

**Consequence:** 0.507 is the *first look* at the 2023 test set under the leakage-free feature set, but it was **not** locked before further development. It therefore cannot be sold as a pre-registered primary unless we reconstruct and re-freeze under a protocol that forbids further 2023 peeks — and even then, that first look already spent the test set for this model family.

### 2. Who wrote / ran `scripts/22c_temporal_quality.py`?

**Cursor agent (this coding session), not Davidson and not a separate collaborator tool.**

Provenance chain in this session:

1. `scripts/22_temporal_test.py` — extended from the repo’s gated stub (`ec8739e`); first leakage-free temporal run → AUPRC **0.507**, 10/18 in top-20.
2. `scripts/22b_boost_temporal.py` — agent-written train-CV hyperparameter ensemble → **0.670** (same 18 test residues).
3. `scripts/22c_temporal_quality.py` — agent-written after diagnosing the self-match distance bug → **0.824** (same 18 test residues).

You must be able to explain every step yourself. The LOO distance fix is real; using 0.824 as a headline after three test-set peeks is not.

---

## Primary vs exploratory (report this way)

### Primary claim (first look — use this in the paper)

Under the **leakage-free** feature set (no `inner_distance`, no drug/pocket features, no CRyPTIC labels), trained only on WHO-2021 `PREDICTION==R` residues:

| Quantity | Value |
|---|---|
| AUPRC | **0.507** [row bootstrap 0.270–0.743] |
| AUROC | **0.944** [0.840–0.995] |
| Later-confirmed residues in top-20 / 50 / 100 of 6,220 | **10 / 11 / 12** of 18 |
| Best critical baselines (AUPRC) | gene_prior **0.121** (4/18 in top-20); nearest_known **0.103** (4/18) |
| Single-feature drug_proximity AUPRC | 0.014 (0 in top-20) |
| Label-shuffle (200 refits) | p ≤ 0.005 (floor of that design) |

**Persuasive one-liner:** *The model’s top 20 contained 10 of 18 later-confirmed residues, against 4 for the best baseline.*

Call model outputs **ranking scores**, not probabilities (uncalibrated in the boosted/quality variants; even the first-look model’s calibrated scores should not be over-interpreted as probabilities).

### Exploratory only (do not headline)

| Version | AUPRC | Top-20 | What changed | Status |
|---|---:|---:|---|---|
| First look | 0.507 | 10 | Frozen feature set, default XGB+calibration | First 2023 peek |
| Boosted (22b) | 0.670 | 11 | Train-CV hyperparams; uncalibrated ensemble | Exploratory; same test set |
| Quality (22c) | 0.824 | 14 | + LOO dist-to-2021 + gene_prior | Exploratory; same test set; LOO fix is valid for *future* development |

Number of 2023-evaluated variants tried in this session: **≥ 3** named versions, plus multiple intermediate probes (feature ablations, naive vs LOO distance). The test set is **partly spent**.

AUROC barely moved (0.944 → 0.951): most AUPRC gain is top-of-ranking noise on n=18.

---

## What we will do next (protocol)

1. **Development metric = 2021-only.** Leave-one-out / leave-one-gene-out among 2021 positives; never consult 2023 during selection.
2. **Freeze one config** (git commit + sha256 of script + metrics stub) **before** any further 2023 evaluation.
3. **One locked 2023 look** for that frozen config only — or prefer a **fresh** label source.
4. **Within-gene shuffle null ≥ 10,000** (score-fixed within gene; pncA-focused).
5. **Fresh test set:** WHO mutation catalogue **3rd edition** (published 30 Oct 2026, [9789240124653](https://www.who.int/publications/i/item/9789240124653)) is a candidate. As of this write-up, a GARC extract was **not** yet visible under `oxfordmmm/tuberculosis_amr_catalogues` alongside the 2021/2023 files; obtain the official Graded Mutation List and pin sha256 before use. Train on 2021 or 2023; test residues newly R in 3rd ed.

---

## Scientific claim (keep)

> Forecasting which residue sites a **later WHO catalogue will confirm** as resistance-associated — not clinical emergence of new mutations in patients.

`sufficient_for_headline: False` stays. n=18, 15 pncA.
