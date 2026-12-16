# P10-T15 DIRECTIVE — Hierarchical models for the S7 shift (post hoc)

Director: Claude. Coder: GPT. Runner: Tuan on PC-A (Git Bash, env `pn`).
Root: `<workspace>`. Seed 42. No training, no model inference. All outputs labelled POST HOC.

Reply format required from the coder: (1) one cell that creates/opens each file, (2) the full content of each file in one cell, (3) one cell that runs compile + SHA-256 + run-check together.

## 0. Why

The independent review (round 1, F02; round 2, N03) asked for a hierarchical model that respects the crossed structure (scorers × recordings, epochs nested in recordings). In T14 the cell-level crossed model did not converge and the epoch-level GLMM (which also included 2,000 non-S7 epochs and an interaction) exceeded 30 min. With five recordings a recording variance component is not identifiable, so this directive uses recording as a FIXED effect and keeps random effects only where there are enough levels (12 scorers, 494 epochs). The goal is a converged model-based estimate of the session effect in S7 to report next to the recording- and scorer-level summaries.

## 1. Inputs (read-only; record SHA-256)

`cache/t07_votes.npz` (V_man, V_semi 5111×12, −1 invalid; a; psg_id; epoch_idx), `cache/t11/t11_yasa_m3_dual.npz` (M3 probabilities, aligned), `cache/t14/t14_registry.json`, `paper/tables/t14/T14_X2_inference.csv`. Reuse T07/T14 helpers by import; do not modify existing files. Stage codes 0..4 = W, N1, N2, N3, REM.

S7 = epochs with a_e ≠ m_e and manual majority ≥ 7 of 12 (n = 494; replay exactly as T07).

## 2. Models

### H1 — Epoch-level logistic GLMM (primary)
Long data: one row per S7 epoch × scorer × session with a valid vote (expected ≈ 11,800 rows). Outcome y = 1[vote = a_e]. Fixed effects: intercept, session (semi = 1), C(recording) (4 dummies, SN1 reference). Random effects (variance components): scorer intercept (12), scorer × session slope (12), epoch intercept (494).
Fit with `statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM`, `fit_vb()` (and `fit_map()` as a check; report both). Report: session coefficient (posterior mean, SD, 95% interval = mean ± 1.96 SD), odds ratio, variance-component SDs, and the average marginal effect of session on the probability scale (mean over rows of p(session=1) − p(session=0), using posterior means of fixed and random effects). Report convergence/optimizer status and wall time. Time limit 30 min; if it fails, record NOT_RUN with the reason and do not tune further.

### H2 — Cell-level linear mixed model (frequentist check)
y_sr = Δf for scorer s in recording r (60 cells; the per-scorer per-recording mean over valid S7 epochs). Fixed effects: C(recording); random intercept for scorer (`MixedLM`, groups = scorer, REML), cell weights = number of valid S7 epochs in the cell (implement as weighted least squares inside MixedLM or, if weights are not supported, fit unweighted and report that). Report the recording-averaged effect (mean of the five fitted recording means) with a Wald 95% CI by the delta method, the scorer variance, and the convergence flag.

### H3 — Same two models for the placebo (secondary)
M3_main placebo set P7 (T14 X1: M3 top class ≠ a_e and ≠ m_e, manual majority ≥ 7; 593 epochs), outcome y = 1[vote = M3 label]. Report the session effect as in H1 and H2.

### H4 — Sensitivity without the unedited pair
Repeat H1 and H2 with the votes of scorer 4 in SN1 removed from both sessions (T14b Y2).

## 3. Outputs

- Code: `src/analysis_t15.py`, `directives/run_t15.py`, `directives/test_t15_synthetic.py`, `directives/T15_README.txt`.
- `cache/t15/t15_registry.json`, `cache/t15/t15_details.json`.
- `paper/tables/t15/T15_models.csv` (rows: H1, H2, H3-GLMM, H3-LMM, H4-GLMM, H4-LMM; columns: estimate, scale, CI low, CI high, marginal effect, converged, wall time, n rows/cells).

## 4. Gates

- G1 Replay: n(S7) = 494; mean over S7 epochs of (share semi − share manual) for a_e = 0.2090080971659919 (1e−9); placebo set n = 593, Δ = −0.07391793142214728.
- G2 Protected files unchanged (same scope as T14b plus `cache/t14b/`, `paper/tables/t14b/`).
- G3 Synthetic: simulate 12 scorers × 5 recordings × 100 epochs with a known session log-odds of 1.0 and scorer slope SD 0.5; H1 recovers the session coefficient within ±0.25 and H2 recovers the probability-scale effect within ±0.03; with a null effect both intervals cover 0.
- G4 Two runs give identical registry JSON (except wall time and timestamps).
- G5 No training or inference.

## 5. Report back (paste in chat)

PASS/FAIL per gate; the T15_models.csv rows; convergence status and wall time of each model; package versions (statsmodels).
