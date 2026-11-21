# Brief for Dr. Lei Wei (nominator)

*One page. No technical expertise assumed.*

## What the project is

I study tuberculosis (TB) drug resistance with a computer model instead of a wet lab. The model reads the genetic code and 3D structure of TB drug-target proteins and ranks which positions are most likely to become resistance hotspots. I then asked a harder question: is that ranking actually doing anything, or is it just recognising that some genes have more hotspots and some sites mutate more often?

## Why it might matter

Today's tools tell us a patient is resistant after we see the mutation. A trustworthy forecasting tool would let surveillance and drug development look forward. TB is a leading cause of death from a single infectious agent, so even a modest improvement in prioritisation has a large population behind it - but only if the tool is honest.

## What I found (and why I am not hiding it)

- The model scores well above random on a standard test (AUPRC 0.469 vs 0.0043 random), and it beats a simple shuffle test.
- But against a stricter test that holds constant which gene a position is in and how often it recurs, it does **not** win (p = 0.0995).
- When I built that stricter test as an explicit baseline, a trivial "gene + recurrence" ranking actually scored **higher** (AUROC 0.933) than the full model (0.854).
- The one place real forecasting survived: predicting which positions a later WHO catalogue would newly call resistant. There the model beat the strict null clearly (0.507 vs 0.128).

The plain-language version: most of what looked like forecasting was bookkeeping about genes and mutability. A small temporal test shows the forecasting idea is not dead, but it is not yet demonstrated at scale.

## Why I am asking for your nomination

You asked me to focus on impact, rigor, and completeness. My strongest case is **rigor** - I pre-registered the test, ran the hard nulls, decomposed the signal, and reported the failures - plus a **bounded but real impact** story: I found where forecasting works and where it does not. I would value your judgement on whether an honest bounded result reads as stronger or weaker to a generalist reviewer.

## Where your domain fits

Your work on single-cell bioinformatics is why I care about the extension: conditioning the forecast on *which cell state* a gene acts in, for example using host single-cell data from TB granulomas. I mention it as future work, not as a result - the core of this project is not in your area, and I do not want to overstate the connection.
