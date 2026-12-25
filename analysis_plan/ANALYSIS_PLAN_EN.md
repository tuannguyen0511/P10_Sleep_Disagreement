# Analysis plan: English summary

Prepared on 24 December 2026 from `00_KE_HOACH_P10_v2.md` (Vietnamese). It is a retrospective summary and not a registration.

**Timing.** The plan is dated 15 November 2026. The instructions for the first analysis of the semi-automatic and automatic annotations (`P10-T07_DIRECTIVE.md`) have a file time of 06:58 UTC that day, and the output (`results/t07_partA.json`) 07:19 UTC. The archived plan file was last edited at 09:43 UTC and contains summaries of results. These are the authors' own file times; no third party can confirm them. The manual annotations had been used earlier to evaluate models.

**Hypotheses**
- HA1 (check): mean annotator entropy is lower in the semi-automatic session.
- HA2 (primary): the rise in votes for the automatic label is larger in the highest than in the lowest tertile of manual entropy.
- HA3 (primary): where the automatic label differs from a manual majority of at least 7 of 12 votes, the share of votes for the automatic label rises. A stratum with at least 10 votes is also reported.
- HA4 (primary, 12 scorers): the gain in kappa with the automatic labels exceeds the gain in kappa with the manual majority of the other 11 scorers.
- HB1 (secondary): model entropy adds to the majority stage and a transition flag in detecting epochs with a largest stage share below 0.75.
- HB2 (secondary): calibration against the manual vote distribution.
- HB3 (primary): the reduction in annotator entropy correlates positively with model entropy within recordings.

**Inference.** Two-stage bootstrap (recordings, then blocks of 10 epochs; 10,000 replicates; blocks of 20 and 40 as sensitivity), exact Wilcoxon test with Hodges-Lehmann estimate for HA4, Holm adjustment over HA2, HA3, HA4 and HB3.

**Amendments**
- A1, before any statistic from the semi-automatic or automatic annotations: at least 10 valid votes per epoch in both sessions, tie handling, fixed manual reference in HA4, controls S1 to S3.
- A2, before any Part B result: M0 is descriptive only; claims rest on M2 with M1 in the same direction.
- A3, before any output of M1 or M2: competence threshold kappa >= 0.65, separate from the human range; exploratory HB4.
- A4, before any Part B statistic: control S4.
- A single seed (42) replaced a planned ensemble before training.

**Post hoc.** T11 to T19 were specified after these results were known.
