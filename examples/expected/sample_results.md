# tbrank - ranked resistance-mutation evidence

- Generated: 2026-10-19T22:30:08.646820+00:00 (tbrank v0.1.0)
- Input: file(s): examples/sample_mutations.txt
- Results: 12 mutations

## Evidence categories

| category | n | meaning |
|---|---|---|
| known | 7 | WHO 2023 mutation catalogue (Resistance or Susceptibility classification) |
| externally_supported | 1 | FDR-significant association in 12,287 CRyPTIC isolates, direction consistent |
| model_prioritized | 2 | on the EFM 305-mutation watchlist; not externally confirmed |
| unresolved | 2 | insufficient or inconsistent evidence |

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
| 1 | pncA Q10R | known | 0.490 | WHO 2023 catalogue: resistance-associated (PZA) |
| 2 | rpoB S450L | known | 0.472 | WHO 2023 catalogue: resistance-associated (RIF) |
| 3 | katG S315T | known | 0.233 | WHO 2023 catalogue: resistance-associated (INH) |
| 4 | gyrA D94A | known | 0.153 | WHO 2023 catalogue: resistance-associated (LEV;MXF) |
| 5 | rpoB Q432L | known | 0.053 | WHO 2023 catalogue: resistance-associated (RIF) |
| 6 | inhA V78A | known | 0.026 | WHO 2023 catalogue: associated with susceptibility (INH) - not a resistance mutation |
| 7 | rrs A1401G | known | - | WHO 2023 catalogue: resistance-associated (AMI;CAP;KAN;STM) |
| 8 | inhA I194T | externally_supported | 0.416 | CRyPTIC (64 carriers, 64 phenotyped): 97% resistant, q=2.15e-16 (None) |
| 9 | gyrB Q538L | model_prioritized | 0.234 | EFM watchlist rank 131, emergence 0.234, hotspot 0.767; 0 carriers in the 12,287-isolate CRyPTIC panel (untestable today) |
| 10 | rpoB L430M | model_prioritized | 0.225 | EFM watchlist rank 141, emergence 0.225, hotspot 0.998; 0 carriers in the 12,287-isolate CRyPTIC panel (untestable today) |
| 11 | dnaA G100W | unresolved | - | outside model scope: 'dnaA' is not in the 12-gene panel or G100W is not SNV-accessible from the H37Rv codon |
| 12 | pncA G10* | unresolved | - | nonsense mutation: stop codons were excluded from the EFM substitution enumeration, so no model score exists; nonsense variants (e.g. in pncA) are established resistance mechanisms - check the WHO catalogue directly |

---
Full per-mutation evidence (carrier counts, q-values, homoplasy, provenance) is in the sibling `.csv` and `.json` outputs. Data provenance: `tbrank provenance`.
