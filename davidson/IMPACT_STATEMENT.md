# Impact Statement

*For the Davidson Fellows application - EFM, tuberculosis drug resistance.*

## One-sentence impact

I stress-tested a tuberculosis resistance-forecasting model hard enough to show that most of its apparent skill is just gene identity and site recurrence - and found the one setting where genuine forecasting survives - so that any future tool in this space knows exactly what it has to beat.

## Why a stranger should care

Tuberculosis kills more people each year than any other single infectious agent, and drug-resistant TB is the part treatment programmes cannot afford to get wrong. Today's genomic tools are retrospective: they recognise a resistance mutation after a patient already carries it. A forecasting tool would change that posture - but a forecasting tool that only looks good because some genes simply have more hotspots is worse than useless, because it would direct scarce lab and surveillance effort to the wrong places. The most valuable thing an early-career researcher can contribute here is not another optimistic number; it is a rigorous way to tell real forecasting from an artifact of evaluation.

## The three things a Davidson reviewer weighs

### 1. Impact
- **Direct:** the decomposition tells the field *which* signal is real. Anyone building the next model now knows the bar: beat gene+homoplasy under a matched null.
- **Constructive, not merely negative:** I also ran the same hard null on a genuine temporal holdout, and there the model did beat it (AUPRC 0.507 vs null 0.128, p<=0.005). So the result is "here is where it works and where it does not," not "it does not work."
- **Transferable:** the stress-testing discipline needs only labels, a grouping variable, and a simple baseline; it applies to any biological forecasting claim.

### 2. Rigor
- **Pre-registered protocol** committed before the final numbers, including the success criteria.
- **Two nulls:** a label shuffle *and* a matched null that holds gene and recurrence fixed.
- **Signal decomposition** with a paired, residue-stratified bootstrap (2,000 resamples), reported conservatively (the model is scored in-sample, which flatters it).
- **Matched null applied to the temporal result too**, not only the headline.
- **Contamination, docking, and power all reported**: 41.9% homoplasy/validation overlap; docking AUROC 0.500; the matched-null p is called inconclusive rather than spun as proof of chance.
- **Reproducible:** every number is in a JSON beside the script that made it, and `tbrank` prints the audited numbers with checksums.

### 3. Completeness
- End-to-end pipeline plus new analyses (`scripts/23_signal_decomposition.py`, `scripts/24_temporal_matched_null.py`).
- A concrete next-step plan: resolve contamination and gyrase numbering, design to beat gene+homoplasy, freeze and run the WHO third-edition temporal test once.
- Honest limitations and a clear statement of what is future work (single-cell context, other pathogens) rather than a result.

## What is mine vs. incremental

The convergent-evolution idea and the tools (AlphaFold, ESM-2, XGBoost, CRyPTIC, WHO catalogues) are others' work. Mine is the framing of resistance discovery as ranking, the pre-registered stress test, the decomposition that isolates gene/recurrence from learned biology, and the application of the matched null to the temporal holdout.

## The experiment that would settle it (future)

A MIC assay for a top forecast-only candidate in a susceptible background - done in a BSL-3 facility with a qualified collaborator - would turn a ranking prior into evidence. I am not claiming that is within reach alone; I am claiming it is the right next experiment and I have said so.
