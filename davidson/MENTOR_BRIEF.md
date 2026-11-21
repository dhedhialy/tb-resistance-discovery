# Brief for Prof. Lei Wei (nominator)

*One page. No technical expertise assumed.*

## What the project is

I study tuberculosis (TB) drug resistance with a computer model instead of a wet lab. The model reads the genetic code and 3D structure of TB drug-target proteins and ranks which positions are most likely to become resistance hotspots. It then lists every specific mutation reachable at those positions and scores them.

## Why it might matter

Today's tools tell us a patient is resistant *after* we see the mutation. A ranked list of what is likely to come next lets surveillance and drug development look forward. TB is a leading cause of death from a single infectious agent, so even a modest improvement in prioritisation has a large population behind it.

## What is solid

- The ranking model beats simple single-signal baselines on a metric suited to rare events (AUPRC), under a protocol I committed to **before** seeing the final numbers.
- It recovers 11 of 27 known hotspots in the top 20 of 6,350 candidates.
- 24 of 305 candidate mutations are independently corroborated as resistance-enriched in 12,287 real clinical isolates.
- Everything is reproducible: the code, the data checksums, and a command-line tool that prints its own honest scorecard are public.

## What is not solid (and why I say so)

- Against a stricter statistical null, the model is not yet distinguishable from chance (p=0.0995). This means its core skill is forecasting *new mutations at known positions*, not discovering *brand-new* resistance mechanisms.
- The docking-based structural claims do not separate true from control mutations, so I treat them as illustration, not proof.
- No wet-lab validation exists.

I chose to lead with these limits rather than around them, because a forecasting tool for public health is only trustworthy if its failure modes are public.

## Why I am asking for your nomination

You asked me to focus on impact, rigor, and completeness. My strongest case is **rigor and completeness** (pre-registration, matched nulls, contamination checks, open tooling) plus a **real but bounded impact story**. I would value your judgement on whether the honest framing reads as stronger or weaker to a generalist reviewer than a polished overclaim would.

## Where your domain fits

I am not claiming a Tsinghua collaboration in the work itself. I mention it because the extension I care about most — conditioning the forecast on *cellular context* using single-cell data (e.g. host cells in TB granulomas) — is squarely in your area, and I would rather discuss it with you than guess at its feasibility.
