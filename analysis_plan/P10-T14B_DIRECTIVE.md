# P10-T14b DIRECTIVE — Sensitivity to an unedited semi-automatic scoring (post hoc)

Director: Claude. Coder: GPT. Runner: Tuan on PC-A (Git Bash, env `pn`).
Root: `<workspace>`. Raw PSG-IPA: `<PSG-IPA-Sleep_stages>`.
Seed 42. No training, no new model inference (cached probabilities only). All outputs labelled POST HOC.

Reply format required from the coder: (1) one cell that creates/opens each file, (2) the full content of each file in one cell, (3) one cell that runs compile + SHA-256 + run-check together.

## 0. Why

While preparing manuscript v1.5, the Director found that the semi-automatic annotation file of scorer 4 for SN1 is byte-identical to the automatic annotation file (`semiauto/SN1_SleepStages_semiauto_scorer4.txt` and `auto/SN1_SleepStages_auto.txt`, SHA-256 e0c7d709…; listed in `cache/t14/t14_registry.json` → inputs_sha256). Agreement of that scorer's semi-automatic labels with the automatic labels in SN1 is 1.000; in the other 59 scorer–recording pairs it is 0.770 to 0.994. This pair is the only SOREMP change found in T14 X5. Director preview (not a gate): excluding this pair, Δf in S7 is about 0.196 (n ≈ 479), SN1 0.125, the other four recordings unchanged; excluding scorer 4 entirely, Δf about 0.215 (n ≈ 425).

The paper must report this case and show which conclusions depend on it.

## 1. Inputs (read-only; record SHA-256)

Same as T14: `cache/t07_votes.npz`, `cache/t07_partA.json`, `cache/t09_partB.json`, `cache/t12/t12_X2.json`, `cache/t11/t11_yasa_m3_dual.npz`, `cache/t08_pred_psgipa.npz`, the annotation .txt files. Reuse functions from `src/partA_t07.py`, `src/analysis_t11.py`, `src/analysis_t12.py`, `src/analysis_t14.py` by import; do not modify existing files.

## 2. Analyses

### Y1 — Unedited semi-automatic scorings
For all 60 scorer–recording pairs: (a) whether the semi-automatic .txt file is byte-identical to the automatic .txt file; (b) whether the decoded semi-automatic stage sequence equals the automatic sequence on all epochs; (c) the share of analysed epochs where the semi-automatic label equals the automatic label. Output a 60-row table; report the pairs that are identical (expected: SN1 scorer 4 only) and the range of (c) in the others.

### Y2 — Exclude the identical pair (primary sensitivity)
Set the votes of the identical pair(s) to invalid in BOTH sessions (so the scorer's manual SN1 votes are removed too and the comparison stays paired), reapply the inclusion rule (≥ 10 valid votes per session) and recompute with the same code and settings as the frozen analyses:
- HA1, HA2, S1 (both contrasts), HA3 (Δf in S7), S2 (Δg in S7), S10, with two-stage bootstrap 95% CIs (B = 10,000, blocks of 10) and per-recording estimates;
- HA4 (scorer-level D for 12 scorers, with scorer 4 computed on its remaining four recordings): D per scorer, Hodges–Lehmann, exact CI and Wilcoxon p;
- T14 X2(a) recording-level t-interval and sign test for Δf in S7; X2(b) per-scorer Δf in S7 (HL, exact CI, Wilcoxon);
- T14 X1 placebo for M3_main P7 (Δshare with CI, Δ for the automatic label);
- edit behaviour (Table 1 of the manuscript): acceptance, retention, third label for All, S7 and Unanimous, pooled; share of semi-automatic labels equal to the automatic label (88% in the paper); number of epochs where all valid semi-automatic labels equal the automatic label;
- scorer-resampling null for Δf in S7 (T12 X2 method, R = 2,000): mean, q97.5, q99.9, p;
- T14 X5: SOREMP and SE < 85% changes (expected: none).

### Y3 — Exclude scorer 4 entirely (secondary sensitivity)
Same as Y2 with all of scorer 4's votes set to invalid (11 scorers; HA4 on 11 scorers). Report the same headline rows.

## 3. Outputs

- Code: `src/analysis_t14b.py`, `directives/run_t14b.py`, `directives/test_t14b_synthetic.py`.
- `cache/t14b/t14b_registry.json`, `cache/t14b/t14b_details.json`.
- `paper/tables/t14b/`: `T14b_Y1_unedited_pairs.csv`, `T14b_Y2_Y3_headline.csv` (rows = estimand; columns = original, Y2, Y3, each with estimate and CI/p), `T14b_Y2_Y3_HA4_scorers.csv`, `T14b_Y2_Y3_edit.csv`.
- `directives/T14b_README.txt`.

## 4. Gates

- G1 Replay: with no exclusion the code reproduces the frozen values exactly (Δf 0.2090080971659919, Δg −0.1931511470985155, n(S7) 494, HA4 HL 0.04424431274548826, M3_main placebo −0.07391793142214728, acceptance all 0.514).
- G2 Protected files unchanged (same scope as T14 plus `cache/t14/` and `paper/tables/t14/`).
- G3 Synthetic: a pair made identical to the automatic sequence is detected by Y1; excluding a pair removes its votes in both sessions.
- G4 Two runs byte-identical.
- G5 No training or inference.

## 5. Report back (paste in chat)

PASS/FAIL per gate; Y1 identical pairs and range of (c); one table with Original / Y2 / Y3 for every estimand in Y2; HA4 per-scorer D under Y2 and Y3; edit-behaviour rows; null summary; SOREMP/SE flip counts.
