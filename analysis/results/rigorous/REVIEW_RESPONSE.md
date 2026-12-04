# Response to review — TB resistance forecasting pipeline

Everything below is reproducible from `PROTOCOL.md` (pre-registered) and the
JSON in this folder. Legacy in-sample numbers are not used as evidence.

| # | Reviewer's point | What was done | Result |
|---|---|---|---|
| 1 | In-sample fit presented as validation | Pre-registered out-of-fold (spatially blocked) evaluation; in-sample ranking relabelled "training fit" in README | OOF AUROC 0.865 [0.770–0.953], AUPRC **0.469 [0.275–0.664]** |
| 2 | Labels share source with validation | Removed CRyPTIC-injected labels; WHO-only positives (27 residues); SHA-256 pinned (`labels_who.csv`) | Provenance in `labels_removed_cryptic.csv`; label hash in JSON |
| 3 | No temporal test | `22_temporal_test.py` + pinned WHO 2021/2023 under `data/who/` | **RUN** — exploratory (18 new R residues, 15 pncA); see `temporal/TEMPORAL_SUMMARY.md` |
| 4 | Missing baselines | Homoplasy-only and pocket-distance-only models on the same folds; same-codon rule audited | Homoplasy AUPRC 0.200; pocket-only AUPRC 0.019; random 0.0043. **The same-codon rule is a tautology at position level (AUPRC 1.000 by construction, since labels *are* positions) and is uninformative at substitution level, so it is not a competitor AUPRC.** Its real use: 70.8% of published novel candidates sit at already-known codons |
| 5 | Docking uncalibrated | 17 WHO-resistant vs 11 matched same-codon controls, identical Vina pipeline (`20_docking_controls.py`) | Separation AUROC **0.500 [0.279–0.724]**, CI includes chance → **no detectable separation at n=17/11, not proof of no signal**. Docking is illustration only; "docking-supported" wording withdrawn |
| 6 | Conflicting uncertainty numbers | Reconciliation note in README: 0.968/0.971/0.974 are legacy pre-protocol; authoritative = OOF | Single source of truth = `rigorous_metrics.json` |
| 7 | Claim too broad | Same-codon rule alone recovers 70.8% (17/24) of published novel candidates; matched null fails | Claim narrowed to *new substitutions at known codons* |
| 8 | No freeze / archive | WIP committed and tagged `legacy-baseline-v1`; protocol committed before run | Tag `1c42ca1` |
| 9 | Feature/label leakage: pocket-derived features | `39_leakage_ablation.py`: drop `inner_distance`, `drug_proximity`, `contact_density_seq` (built from curated lists containing 25/27 positives) | AUROC 0.865 → **0.770**, matched-null p 0.10 → **0.84**; headline AUPRC is an upper bound |
| 10 | Spent test set inside the third-edition test | `40_third_edition_spent_check.py`: 17/105 third-ed test positives were in the spent 2023 set | AUPRC **0.148 → 0.045** clean (random 0.017), top-20 12 → 2 |

## Significance

- Unmatched permutation test: p = 0.0050.
- **Matched null (gene + homoplasy held fixed): p = 0.0995 — FAILS.**
- Homoplasy/CRyPTIC validation overlap: 49/117 VCF genomes (41.9%) →
  validation was provenance-contaminated.

`success_criteria.all_pass = False` (only the matched-null bar fails). A lower
rigorous number is reported in preference to the higher legacy one.

## Docking: what it does and does not show

- ΔΔG **does not separate** 17 WHO-resistant substitutions from 11 matched controls
  (AUROC 0.500, CI 0.279–0.724). Accurate statement: *no detectable separation at
  this sample size*. It is **not** proof that docking carries no signal.
- Controls were chosen as same-codon, BLOSUM62 ≥ 0 substitutions absent from the
  pinned WHO catalogue. That absence is the only in-repo evidence and is not proof
  of non-resistance; rpoB I491V/L430M/V170I are low-frequency resistance variants,
  which biases the test *against* finding separation. A WHO "not associated with
  resistance" grade per control is the proper evidence and is not in the repo.
- Consequence: **"docking-supported hypothesis" wording is withdrawn.** gyrB Q538L
  and the other ✦ candidates are model-ranked only, with no independent structural
  support. The structure arm is illustration.

## Still blocked (data, not method)

- Temporal test: ran with pinned WHO 2021/2023 catalogues; n=18 new residues (exploratory). See `temporal/TEMPORAL_SUMMARY.md`.
- CRyPTIC-tier matched null: the 1.5 GB CRyPTIC mutation matrix is absent.
- Clean homoplasy recompute: the 920 source assemblies are absent.

## Authorship

Sole author: Aly Dhedhi (MIT CSAIL). Affiliation is stated as the department rather than a lab name.
Authorship credits and metadata across all project documents and the git history reflect only Aly Dhedhi.
