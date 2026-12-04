# tbrank - ranked resistance-mutation evidence

- Generated: 2026-10-19T22:30:10.961118+00:00 (tbrank v0.1.0)
- Input: vcf(s): examples/sample.vcf
- Results: 3 mutations

## Evidence categories

| category | n | meaning |
|---|---|---|
| known | 2 | WHO 2023 mutation catalogue (Resistance or Susceptibility classification) |
| externally_supported | 0 | FDR-significant association in 12,287 CRyPTIC isolates, direction consistent |
| model_prioritized | 1 | on the EFM 305-mutation watchlist; not externally confirmed |
| unresolved | 0 | insufficient or inconsistent evidence |

## Model card (audited numbers)

Source: `analysis/results/rigorous/rigorous_metrics.json` (pre-registered protocol `PROTOCOL.md`; regenerate with `scripts/19_rigorous_eval.py`).

- Labels: 27 WHO-only positives / 6350 residues (label SHA-256 `73538376417b3eb6...`)
- Homoplasy genomes: 1037 (117 VCF + 920 assemblies); CRyPTIC validation isolates: 12,287
- Out-of-fold performance: AUROC 0.865 [0.770-0.953], AUPRC 0.469 [0.275-0.664] (random AUPRC 0.0043)
- Permutation p=0.0050; matched-null p=0.0995 (**fails** the pre-registered 0.05 threshold)
- Scope: the model forecasts new substitutions at already-known resistance codons; it does not establish new resistance positions or mechanisms

## Caveats (apply to every result)

1. Pre-registered matched-null test fails (p=0.0995 > 0.05; gene x homoplasy-decile matched, 200 permutations). Model-prioritized scores are hypothesis-generating, not independently significant.
2. Validation contamination: 49/117 homoplasy VCF genomes (41.9%) overlap the CRyPTIC validation isolates, so 'externally supported' evidence is not fully independent of the homoplasy features.
3. Docking is not calibrated as structural support: separation AUROC 0.50 [0.28-0.72] on 17 known-resistant vs 11 matched controls. Docking scores are therefore excluded from tbrank evidence.
4. Same-codon rule recovers 70.8% of the published novel top-24 candidates; most 'novel' substitutions are new variants at known codons.
5. Out-of-fold performance is the audited headline: AUROC 0.865 [0.770-0.953], AUPRC 0.469 [0.275-0.664] vs random 0.0043. In-sample 'all 32 in top-32' rankings were training fit and are withdrawn.
6. Scope: single-nucleotide substitutions in the 12-gene panel, scored against the H37Rv reference; indels, promoter variants and within-codon compound SNVs are out of scope for model scores.

## Results

| rank | mutation | category | emergence | detail |
|---|---|---|---|---|
| 1 | rpoB S450L | known | 0.472 | WHO 2023 catalogue: resistance-associated (RIF) |
| 2 | katG S315T | known | 0.233 | WHO 2023 catalogue: resistance-associated (INH) |
| 3 | gyrB Q538L | model_prioritized | 0.234 | EFM watchlist rank 131, emergence 0.234, hotspot 0.767; 0 carriers in the 12,287-isolate CRyPTIC panel (untestable today) |

---
Full per-mutation evidence (carrier counts, q-values, homoplasy, provenance) is in the sibling `.csv` and `.json` outputs. Data provenance: `tbrank provenance`.
