# P10-T14 — Director decision (2026-12-13)

T14 technical status: PASS G1–G5, deterministic, 155 protected files unchanged, no training, no new inference. Director spot-checked on PC: registry/details SHA-256 match the report (a8fadca8…, 7248faca…), 9 tables present, X4 "closer to auto" counts unchanged.

Accepted outputs: X1, X2(a), X2(b), X3, X4, X5, X6, X7.
Not accepted as results: X2(c) MixedLM (non-converged, non-positive-definite Hessian), X2(d) GLMM (NOT_RUN, timeout). No rerun: with five recordings the recording variance component is not identifiable; the exact recording- and scorer-level analyses answer F02 more transparently.

## D1 — X1 placebo (F01): decision rule met, claim kept

M3_main P7 (593 epochs): Δshare for the undisplayed M3 label −0.074 [−0.099, −0.052]; same epochs, displayed automatic label +0.106. Scorer-resampling null for the placebo: mean +0.025 (q2.5 −0.037, q97.5 +0.100); observed below every null replicate but one (CDF 0.0005). Rule: placebo ≤ 0.03 and upper CI < 0.181 → **keep "votes moved toward the displayed label"**.
Robust across all 13 placebo sets (M3_F4, M2, M1, Q7 sets with a_e = m_e, label-agnostic L7): every Δ negative, every CI below zero, blocks 20/40 unchanged.
Interpretation for the paper: regression to the mean predicts a small rise for any minority label; the undisplayed label lost votes while the displayed label gained them in the same epochs. This answers "drift toward algorithm-like scoring": a pretrained model scoring the same signals attracted no votes.

## D2 — X2 inference (F02)

- Recording level, Δf in S7: per-recording 0.187, 0.201, 0.186, 0.259, 0.275; mean 0.222, t-interval (df 4) 0.169 to 0.274; exact sign test two-sided p = 0.0625 (five of five; the minimum attainable with five recordings), one-sided 0.031. Δg: −0.209 [−0.276, −0.142].
- Scorer level, Δf in S7: 11 of 12 positive, Hodges–Lehmann 0.188, exact CI 0.095 to 0.316, Wilcoxon p = 0.001. Δg: HL −0.183 [−0.306, −0.087], p = 0.002.
- Manuscript: abstract reports the effect with its range over recordings (0.19 to 0.28 in each recording) instead of the bootstrap CI; Results add the recording t-interval, the sign test stated honestly (p = 0.0625 is the floor with five recordings), and the scorer-level HL; bootstrap CIs stay in Table 3. Supplement: one sentence that crossed mixed models were attempted and did not converge with five recordings.

## D3 — X3 vote flow (F09, claim C12)

Transitions in S7 (5,928 scorer–epoch pairs): of manual votes for the automatic label, 70.3% stayed and 28.7% moved to the manual majority; of manual-majority votes, 36.7% moved to the automatic label and 60.8% stayed. Net flow reproduces Δf 0.209 and Δg −0.193 exactly. The flow is two-way (consistent with regression to the mean), and the net balance favours the automatic label.
M3 split: where M3 sided with the manual majority (316 epochs) Δf 0.237 and baseline-normalised gain 0.30; where M3 sided with the algorithm (136) Δf 0.154, gain 0.22. Same with M3_F4. The Discussion sentence "votes moved toward the algorithm even where the peers and the model supported another stage" is kept, with the normalised gain added.
Manuscript: transition matrix in the supplement; one sentence in Results.

## D4 — X4 lights-off/on (F06)

Markers present in every annotation file; TIB 6.0–13.6 h. Largest changes: sleep latency 3.25 min (SN3 median D −3.75 → −0.5), SE 0.63 points, WASO 3.1 min; "closer to auto" counts unchanged; pooled descriptive p values move slightly, none crosses a conclusion. Manuscript: replace Table 2 and Table S2 with T14 X4 values; Methods: sleep latency from lights off, SE = TST/TIB; delete "lights-off times were not available" (main and supplement).

## D5 — X5 clinical flips (F08)

SE < 85%: no scorer changed class. REM latency < 15 min: only in SN1, scorer 4 changed from 76.0 to 9.0 min, the automatic hypnogram's value, creating a sleep-onset REM period that was absent in the manual session. Manuscript: one sentence in Results/Discussion as an individual-level example; per-scorer SN1 values in the supplement. (Count is 1 of 60 scorer–recording pairs; no patient-level information.)

## D6 — X6 HB4 (F07)

M3_F4: 0.632 − 0.269 = 0.362 [0.197, 0.575], same as M3_main 0.364 [0.180, 0.628]. The abstract sentence on the pretrained model holds with either EEG derivation; add the F4-M1 value in Table 3 or the supplement.

## D7 — X7 (F12)

Report κ to four decimals: pairwise 0.7650 → 0.8152; Fleiss 0.7647 → 0.8150.

## Next

No further experiments. Remaining before the single edit pass: (1) template decision (deferred by the author); (2) optional PDFs of the four nearest studies. Edit pass v1.5 will apply D1–D7 plus the text items in Review_pre\R6\P10_R6_REVIEW_ANALYSIS_PLAN.md (JSR format, reframing around S7 / unanimous epochs / acceptance–retention, DOI, references). Word budget: JSR counts abstract + keywords + main text ≤ 5,000; additions ≈ 150 words, so ≈ 400–450 words must be cut (move HB1/HB2/calibration detail to the supplement).
Code: T14 and T13 code go into the next public release (v1.2.0) after the edit pass.
