# P10-T15 — Director decision (2026-12-16)

Technical status: PASS G1–G5; 350 protected files unchanged; registry, details and T15_models.csv SHA-256 verified on PC by the Director (1e03e1df…, e9ac9c93…, 223de8d3…).

## Accepted
- H2 linear mixed model (60 scorer–recording cells; recording fixed, scorer random intercept; REML; delta-method Wald CI): Δf in S7 0.222 [0.128, 0.315]. Converged. This is the model-based estimate reported with an interval.
- H3 LMM, placebo M3 label (P7): −0.074 [−0.111, −0.037].
- H4 LMM without the unedited SN1 scoring of scorer 4: 0.207 [0.113, 0.301].
- H1 logistic GLMM (variational Bayes; scorer intercept + scorer × session slope + epoch intercept; recording fixed): average marginal effect 0.213 (H3 −0.071; H4 0.200). Reported as a point estimate only.

## Not accepted / not reported
- GLMM variational intervals (H1 log-odds 1.03–1.14): mean-field VB understates posterior variance; the interval is implausibly narrow given a scorer slope SD of 0.79 across 12 scorers. Not reported.
- MAP fits: NOT_RUN or NONCONVERGED; not used.

## Interpretation
Both model families agree in sign and size with the frozen descriptive estimates (Δf 0.209; placebo −0.074), and the effect stays positive without the unedited pair. Recording is a fixed effect, so all inference is conditional on the five recordings; this is stated in the Limitations.

## Manuscript v1.7
Applied with `paper\review_pack\edits_v17b.py`: Methods (one sentence on the two models), Results (HA3 paragraph, placebo paragraph, exclusion sensitivity), Limitations (fixed recording effects; inference conditional on five recordings), Table 1 (two rows: HA3 mixed model; placebo mixed model), Supplementary Table S6 note. Compensating cuts kept the word count at 4,908 (abstract 232 + keywords 13 + text 4,663). Compiled 0 errors; 46 references.

## Next
T15R (release v1.2.0) may run now. After the push, the Data availability sentence drops the "except the code for…" clause and RELEASE_VERSION.md receives the v1.2.0 version DOI; then the R8 review pack is built.
