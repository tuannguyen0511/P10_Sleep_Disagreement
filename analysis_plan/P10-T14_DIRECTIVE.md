# P10-T14 DIRECTIVE — Post hoc analyses requested by the independent review (round 6, 2026-12-13)

Director: Claude. Coder: GPT. Runner: Tuan on PC-A (Git Bash, env `pn`).
Root: `<workspace>`. Raw PSG-IPA: `<PSG-IPA-Sleep_stages>`.
Seed 42 everywhere. No neural network training, no fine-tuning, no new inference with M0/M1/M2/M3 (use cached probabilities only).
All analyses in this directive are POST HOC and must be labelled so in every output.

Reply format required from the coder: (1) one cell that creates/opens each file, (2) the full content of each file in one cell, (3) one cell that runs compile + SHA-256 + run-check together.

## 0. Why

The round-6 review (Major Revision) asks for analyses that test whether the vote shift is specific to the displayed label (F01), give recording- and scorer-level inference for the five-cluster design (F02), report the full vote flow in S7 (F09), correct sleep latency and efficiency now that lights-off/on markers were found in the annotation files (F06), count clinical classification flips per scorer (F08), and check HB4 with the alternative M3 derivation (F07). Everything can be computed from cached arrays plus the annotation text files.

Director preview (not a gate, for orientation only): in epochs where the M3 label differs from both the automatic label and a manual majority of at least 7 votes (593 epochs), the share of votes for the M3 label changed by about −0.074, negative in all five recordings.

## 1. Inputs (read-only, verify SHA-256 and record it)

- `cache/t07_votes.npz` (V_man, V_semi: 5111×12, −1 invalid; a; psg_id; epoch_idx). Stage codes 0..4 = W, N1, N2, N3, REM (same order as `audit_t06.STAGES`; assert it).
- `cache/t07_partA.json`, `cache/t09_partB.json`, `cache/t12/t12_X2.json`, `cache/t11/t11_phaseB1.json` (E6 clinical, for replay).
- `cache/t11/t11_yasa_m3_dual.npz` (probs_main = M3 central EEG; probs_F4 = M3 with F4-M1; 5111 rows, aligned to t07 — assert psg_id and epoch_idx equality).
- `cache/t08_pred_psgipa.npz` (M1_probs, M2_probs; 5126 rows — align to the 5111 analytic epochs by (psg_id, epoch_idx), assert one-to-one).
- Annotation text files `Sleep_stages/Annotations/{manual,semiauto,auto}/*_SleepStages_*.txt` (only for X4, X5).
- Reuse existing functions where possible: `src/partA_t07.py` (bootstrap), `src/analysis_t11.py` (ci_within_psg, sample_indices), `src/analysis_t12.py` (scorer_resample_null), `src/analysis_t11_b1.py` (sleep_metrics, e6_clinical). Do not modify these files; import them.

Definitions used below: n_e = number of valid votes; f_sess(ℓ)_e = share of valid votes equal to label ℓ in that session; m_e = manual majority (argmax of manual counts, as in T07); M_e = size of manual majority; S7 = {a_e ≠ m_e and M_e ≥ 7} (n = 494).

## 2. Analyses

### X1 — Placebo test with labels that were not displayed (F01, decisive)

For each model k ∈ {M3_main, M3_F4, M2, M1}, ℓ_e = argmax of model probabilities.
- P7_k = {ℓ_e ∉ {a_e, m_e} and M_e ≥ 7} (primary placebo set; same clear-majority rule as S7).
- P_k = {ℓ_e ∉ {a_e, m_e}} (any majority).
- Q7_k = {a_e = m_e, ℓ_e ≠ m_e, M_e ≥ 7} (the reviewer's "tập tương tự" where the displayed label agrees with the majority).
- Also, without any model: L7 = S7 epochs, ℓ = most-voted manual label other than a_e and m_e (ties → lowest code; drop epochs with no third label) — a label-agnostic placebo.

For each set report: n epochs; mean f_man(ℓ); mean Δshare(ℓ) = f_semi(ℓ) − f_man(ℓ); in the same epochs also Δshare(a_e) and Δshare(m_e); per-recording means and same-sign count; 95% two-stage bootstrap CI (B = 10,000, circular blocks of 10, seed 42; repeat with blocks 20 and 40 for X1 primary only).
Scorer-resampling null for the primary placebo (M3_main, P7): same procedure as `analysis_t12.scorer_resample_null` (R = 2,000), with the placebo set selected on pseudo-session 1 votes and Δshare(ℓ) measured in pseudo-session 2. Report null mean, q2.5, q97.5 and the observed value's position. Rationale: regression to the mean predicts a positive Δ for a minority label; this gives the expected value.

Decision rule (fixed before running; Director applies it, coder only reports): keep the claim that votes moved toward the displayed label if Δshare for the M3_main placebo is ≤ 0.03 and its upper CI is below the lower CI of Δf in S7 (0.181). Narrow the claim to "convergence on algorithm-like scoring" if the placebo Δshare is ≥ 0.10. Values in between are reported descriptively.

### X2 — Inference that respects five recordings and twelve scorers (F02)

For Δf in S7, Δg in S7, HA1 and HA2:
(a) Recording level: the five per-recording estimates; mean; 95% t-interval (df = 4); exact sign test (two-sided and one-sided p).
(b) Scorer level (Δf and Δg in S7 only): for each scorer, Δf_s = mean over S7 epochs (where that scorer's votes are valid in both sessions) of 1[semi = a_e] − 1[manual = a_e]; 12 values, median, Hodges–Lehmann with exact CI, exact Wilcoxon signed-rank and sign test.
(c) Cell-level mixed model: y_sr = Δf for scorer s in recording r (60 cells), weights = number of valid S7 epochs in the cell; linear mixed model with crossed random intercepts for scorer and recording (`statsmodels` MixedLM, one dummy group + `vc_formula` for scorer and recording, REML). Report intercept, Wald 95% CI, variance components, convergence flag.
(d) Epoch-level sensitivity: logistic mixed model on long data restricted to S7 ∪ (a random sample of 2,000 non-S7 epochs with M_e ≥ 7, seed 42; report n): outcome 1[vote = a_e]; fixed effects session, S7, session×S7; random intercepts scorer, recording, epoch. Use `statsmodels` BinomialBayesMixedGLM `fit_vb`. Report the session×S7 coefficient with posterior SD and 95% interval and the session effect within S7 on the probability scale (average marginal effect). If it fails or takes more than 30 min, record NOT_RUN with the reason; do not tune endlessly.
If `statsmodels` is missing in `pn`, install it (`pip install statsmodels`) and log versions before and after, as in T11 B2.

### X3 — Vote flow in S7 and baseline-adjusted M3 split (F09, claim C12)

(a) Over all scorer–epoch pairs in S7 with valid votes in both sessions: 3×3 transition counts and row proportions, manual category → semi category, categories {a_e, m_e, other}. Pooled and per recording. Gate: the marginals must reproduce Δf (0.209008), Δg (−0.193151) and the destination change (other: about −0.016) to 1e−9 when weighted as in T07 (per-epoch shares averaged over epochs) — report both the pair-weighted and epoch-weighted versions and state which reproduces the manuscript.
(b) Split S7 by the M3_main label: M3 = m_e, M3 = a_e, other. For each group: n epochs, mean f_man(a_e), Δf, acceptance rate (pairs with manual ≠ a_e that became a_e), departure rate (pairs with manual = a_e that left a_e), and normalised gain Δf / (1 − f_man(a_e)). Same for the M3_F4 label. Bootstrap CIs as in X1.

### X4 — Hypnogram parameters with lights-off/on (F06)

Parse `Lights off` and `Lights on` onsets (seconds) from every Sleep_stages annotation .txt; assert they are identical across the 25 files of a recording (12 manual, 12 semi-automatic, 1 automatic); report the five pairs. Expected: SN1 83.21/26980.5, SN2 90.81/21850.3, SN3 78.32/49144.2, SN4 66.58/28899.5, SN5 79.25/26671.9.
Time in bed (TIB) = lights on − lights off. Epochs count as in bed when their midpoint lies in [lights off, lights on]. Recompute with `sleep_metrics` logic, restricted to in-bed epochs: TST, SE = 100·TST/TIB, sleep latency from lights off to the first non-W epoch, WASO, REM latency (from sleep onset, unchanged definition), stage minutes and % TST.
Gate first: replay the current T11 E6 values (annotated-duration definitions) exactly (tolerance 1e−9). Then output the new Table 2 and Table S2 in the same layout, plus a difference table (new − old) for every cell and the "closer to auto" counts. Invalid/unscored epochs inside TIB: count as wake for SE and report how many.

### X5 — Clinical classification flips per scorer (F08)

Per scorer × recording (60 pairs), using X4 (TIB) definitions: (a) sleep-onset REM, REM latency < 15 min; (b) SE < 85%. For each criterion: manual class, semi class, auto class; number of pairs that changed class; of those, number that moved to the automatic class. Pooled and per recording. Also list the 12 manual and semi REM latencies for SN1 (this is where the review saw a possible single-scorer flip).

### X6 — HB4 with the alternative M3 derivation (F07)

Repeat HB4 (in S7: P(top = m_e) − P(top = a_e), with the existing bootstrap) for M3_F4 and report next to the existing M3_main and M2 values (replay those two exactly first).

### X7 — Agreement statistics to four decimals (F12)

Print from `t07_partA.json`: mean pairwise Cohen κ and Fleiss κ, manual and semi-automatic, to four decimals (expected 0.7650 / 0.7647 and 0.8152 / 0.8150). No computation beyond reading.

## 3. Outputs

- Code: `src/analysis_t14.py`, `directives/run_t14.py`, `directives/test_t14_synthetic.py`.
- `cache/t14/t14_registry.json` (all headline numbers, gates, input/program SHA-256, versions), `cache/t14/t14_details.json` (per recording / per scorer / per cell).
- `paper/tables/t14/`: `T14_X1_placebo.csv`, `T14_X2_inference.csv`, `T14_X3_transitions.csv`, `T14_X3_m3split.csv`, `T14_X4_Table2_TIB.csv`, `T14_X4_TableS2_TIB.csv`, `T14_X4_diff.csv`, `T14_X5_flips.csv`, `T14_X6_hb4.csv`.
- `T14_README.txt` in `directives/`.

## 4. Gates

- G1 Replay: n(S7) = 494; Δf = 0.2090080971659919, Δg = −0.1931511470985155 (1e−9); HB4 M2 and M3_main as stored; T11 E6 clinical values (1e−9); stage order assertion; model alignment assertions.
- G2 Protected files: SHA-256 of every file under `cache/` (except `cache/t14/`), `src/` (except the new file), `paper/P10_v1.1_work/`, `paper/tables/` (except `t14/`) identical before and after. Report the count.
- G3 Synthetic tests: (i) votes generated with no session change → placebo Δshare mean ≈ 0 and X3 transition matrix diagonal; (ii) injected shift of +0.2 toward a displayed label only → X1 placebo ≈ 0, Δf ≈ 0.2; (iii) TIB parser on a hand-made annotation file.
- G4 Determinism: two runs give identical registry JSON (byte-identical except timestamps).
- G5 No training/inference: no model file opened for weights; only cached probability arrays read.

## 5. Report back to the Director (paste in chat)

PASS/FAIL per gate; for X1 the table of sets × (n, f_man(ℓ), Δshare(ℓ) with CI, Δshare(a_e), same-sign count) and the null summary; X2 (a)–(d) headline rows; X3 pooled transition matrix and M3-split table; X4 the five TIB values and the largest absolute change per parameter; X5 flip counts; X6 three HB4 values; X7 four numbers; environment changes (if statsmodels was installed).
