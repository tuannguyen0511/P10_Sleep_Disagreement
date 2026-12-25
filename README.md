# Scorer votes move toward the algorithm in computer-assisted sleep staging: an epoch-level reanalysis of twelve technologists on a public multi-scorer dataset

Version: `v1.3.0`. This repository contains analysis code, trained model weights,
protocol snapshots and **aggregate** results for P10 Sleep Disagreement.
Paper DOI: **to be inserted after publication**. Do not cite a provisional DOI.

## Data provenance and permissions

Download original data from the providers, subject to their terms and access rules:
- https://doi.org/10.13026/esx0-nw71
- https://physionet.org/content/hmc-sleep-staging/1.1/
- https://physionet.org/content/sleep-edfx/1.0.0/

The PSG-IPA clinical dataset is not redistributed. Neither EDF waveforms,
scorer annotations, nor epoch-level predictions/probabilities are included.
Public summary cells originally suppressed as `<10` remain suppressed.

## Installation and data layout

`environment.yml` provenance: `venv-installed-distribution-pins`. The original PC-A `pn`
interpreter is a Python virtual environment; if this file was generated from
venv pins it is **not** a literal conda export. Confirm platform wheel support.
Set up the environment and obtain data separately. Put input data under
`../data_raw/` relative to your **workspace** and generated intermediates under
`<workspace>/cache/`; code and scripts are in the clone. Run release runners
with `--root <workspace>` and the same T01–T11 execution order.

The frozen output JSONs and CSVs are supplied for inspection. Exactly reproducing
original model fitting or bootstrap estimates requires protected intermediate
files regenerated from separately acquired raw datasets. The repository alone
cannot independently replay all epoch-level analyses.

## Execution order and output traceability

| Step / script | Output used in study |
|---|---|
| T01 / run_t01.py, extract_features.py | Sleep-EDF features |
| T02 / run_t02.py, train_lgbm.py | M0 baseline metrics, `t02_metrics.json` |
| T03 / run_t03.py, model_cnn.py | CNN hard model, `t03_metrics.json` |
| T04 / run_t04.py, train_soft_cnn.py | Soft-label baseline, `t04_results.json` |
| T06 / run_t06.py, audit_t06.py | Input integrity and calibration, `t06_audit.json` |
| T07 / run_t07.py, partA_t07.py | HA1–HA4 and S1–S3, `t07_partA.json` |
| T08 / run_t08.py, train_t08.py | M1/M2, `t08_metrics.json` |
| T09 / run_t09.py, partB_t09.py | HB1–HB4, S4, `t09_partB.json` |
| T10/T10b / run_t10.py, run_t10b.py | Registry and recovered aggregate data |
| T11 HF1 / run_t11_phaseA_hf1.py | E1, E2, E4, E5, E8-M2, E9, E12, E13 |
| T11 B1 / run_t11_phaseB1.py | E6, E10, E11; `results/paper/tables/t11/` |
| T11 B2D / run_t11_phaseB2_dual.py | E3b, E7, E8-M3 (two EEG montages) |
| T11 final / run_t11_registry_hf1.py | `results/t11/t11_registry.json` |
| figures_director.py | Seven figures, their data CSVs and `results/qa_report.json` |

Copied 27 source modules and 34 runners/tests. Original `src/`
bytes, models and published aggregate results are SHA256-verified. Runners are
portable **derivatives**, not byte-identical copies; their fixed local path
literals were replaced with a `--root` workspace parameter.

## Scientific and reproducibility qualifications

T11 is post hoc. E3b-main is the prospectively selected montage for this review
phase; E3b-F4 is the sensitivity analysis. A sign flip of near-zero S4 estimates
is not an interpretable direction reversal. G3 is a method-level replay; YASA
pretraining subject overlap was not independently verified. G7 is limited to
checked artifacts. E6 has a valid-annotation-time SE denominator; E7 is
exploratory and its PSG-by-bin intervals are not independently cluster-valid.

The two archived T11 manifests are distinct: `t11_registry_final_hf1.sha256`
is canonical and `t11_manifest.sha256` is superseded. The original manifest
is preserved with a note. The release-wide `MANIFEST_SHA256.txt` covers only
this public snapshot. Original manifests may refer to protected data not
shipped here; they are provenance, not necessarily self-checkable in this clone.

## Citation

Citation metadata are in `CITATION.cff`. Three authors are listed in the revised manuscript order. Link the future article DOI when available.

## Reproducibility and limitations

Original data remain available only from the provider; this archive excludes
patient-level records. Generated model checkpoints are provided with MIT-licensed
repository code, subject to any applicable upstream dataset/model terms.
Analysis-plan files were deposited retrospectively; stored file hashes and
modification times do not establish prospective preregistration.

## Public plan snapshot and redaction provenance

Machine-specific file paths in the **public copies only** of the analysis plan were replaced with neutral placeholders. The original frozen files remain untouched. `analysis_plan/preregistration_hashes.txt` records original-source SHA256 and timestamps; `analysis_plan/PUBLIC_REDACTION_PROVENANCE.json` records both original and redacted-copy SHA256. Therefore, hashes of redacted public plans intentionally differ from their original-source hashes. This is a retrospective public deposit and is not evidence of prospective preregistration.


## Authors and software citation (v1.2.0)

1. Quoc Tuan Nguyen Diep (ORCID: 0000-0002-5878-6152)
2. Hoang Nhut Huynh (ORCID: 0000-0003-3056-3341)
3. Congo Tak Shing Ching (ORCID: 0000-0001-9796-9827)

All three authors are affiliated with the Graduate Institute of Biomedical
Engineering, National Chung Hsing University, Taichung, Taiwan.
The manuscript cites the Zenodo concept DOI `10.5281/zenodo.24274546`.
The v1.2.0 version DOI is recorded separately after publication.

## T12 (post hoc analyses X1–X6)

**Status:** Post hoc analyses conducted for second-round manuscript review;
these do not replace the T01–T11 preregistered or frozen analyses. No additional
models were trained. The `results/t12/` directory contains only aggregate
JSON and CSV reports. The 2,000 X2 null draws are simulated summaries,
not clinical epoch-level records. Small counts originally suppressed as `<10`
remain suppressed.

**Execution sequence with separately acquired raw/derived inputs:**

1. Reconstruct the original T01–T11 workspace and protected intermediates.
2. Run `python -I runners/test_t12_synthetic.py --root <workspace>`.
3. Run `python -I runners/run_t12.py --root <workspace> --preflight-only`.
4. After reviewing preflight, run `python -I runners/run_t12.py --root
   <workspace> --run --preflight-reviewed`. This runner refuses to overwrite
   existing T12 outputs. Do not rerun it against the archived source workspace.
5. Verify the frozen T12 output manifest against the original workspace. The
   archived `manifests/t12_manifest.sha256` references protected files that are
   **not** present in this public release and is therefore provenance only.

| Script / output | Manuscript or supplementary result |
|---|---|
| `src/analysis_t12.py`, `results/t12/t12_X1.json` | X1: E7 sensitivity intervals and analytic HB3/S4 p-values |
| `runners/run_t12.py`, `results/t12/t12_X2.json`, `X2_null_draws.csv` | X2: scorer-preserving RTM null, S7 and S10 |
| `results/t12/t12_X3.json`, `TableX3_per_recording.csv`, `TableX3_summary.csv` | X3: hypnogram dispersion and Supplementary Table S2 |
| `results/t12/t12_X4.json`, `TableX4_scorers.csv` | X4: scorer acceptance, exact Spearman p-values |
| `results/t12/t12_X5.json`, `TableX5_threshold.csv` | X5: majority threshold sensitivity (k = 7–12) |
| `results/t12/t12_X6.json` | X6: within-scorer Cohen's kappa summaries |
| `src/figures_director_v2.py` | Figure generation for the revised manuscript submission |

The script `figures_director_v2.py` generates the figures for this submission
version. The previous `figures_director.py` remains archived as an earlier
reference and is not modified.

## Changelog

- v1.1.0-submission: adds T12 post hoc analyses; author list updated.
- v1.0.0-submission: original frozen public release with T01–T11 analyses.

## Post hoc analyses T13–T15 (v1.2.0)

All analyses are **POST HOC**. The archive provides code, plans and aggregate
outputs. It does **not** redistribute EDF, annotation TXT, cached per-epoch
NPZ or other subject-level data. Independent recalculation requires lawful
access to the source datasets and re-creation of the frozen local workspace.
The 12-scorer setting, exclusion masks, and original frozen source definitions
are preserved in the archived source modules.

Run order on a reconstructed private workspace (`<workspace>`):

1. Recreate the earlier frozen T01–T12 inputs from the providers.
2. `python -B -I runners/run_t13.py --root <workspace> --preflight-only`,
   followed by `--run --preflight-reviewed` only when T13 outputs do not exist.
3. T14: `python -B -I runners/run_t14.py --root <workspace> --raw <PSG-IPA-Sleep_stages> --preflight-only`;
   then the reviewed `--run` mode.
4. T14b: `python -B -I runners/run_t14b.py --root <workspace> --raw <PSG-IPA-Sleep_stages> --preflight-only`;
   then reviewed `--run`.
5. T15: `python -B -I runners/run_t15.py --root <workspace> --preflight-only`;
   then reviewed `--run`. For already-released frozen workspaces, do not
   overwrite completed T13–T15 reports.

| Release script | Manuscript v1.7 item |
|---|---|
| T13 (`run_t13.py`) | Supplementary Table S4 |
| T14 X1 (`run_t14.py`) | Table S5; Table 1 row Plac. |
| T14 X2 | Table 1 HA3 recording/scorer rows; Supplementary Table S4 scorer columns |
| T14 X3 | Supplementary Table S6 |
| T14 X4 | Table 3 and Supplementary Table S2, lights-off/on time in bed |
| T14 X5 | Clinical-classification flip counts |
| T14 X6 | Table 1 HB4 sensitivity (F4-M1) |
| T14b (`run_t14b.py`) | Supplementary Table S7 and Table 1 unedited-scoring exclusion row |
| T15 (`run_t15.py`) | Hierarchical GLMM/LMM models |

T14 X4 recomputes sleep efficiency with a lights-off/on time-in-bed
denominator. This supersedes the initial T11 E6 descriptive SE denominator.
T15 VB converged for GLMMs; MAP optimizations were unsuccessful and must not
be reported as converged evidence. The recorded G4 criterion uses registry
reporting-precision agreement plus raw numerical tolerance, not byte equality
of optimizer diagnostics. The public release can regenerate the manuscript
results only after independently rebuilding protected inputs.

## Post hoc analyses T16 to T19 (v1.3.0)

`python -B src/analysis_t16.py --root <workspace> --raw <PSG-IPA-Sleep_stages> --out <new folder>`
`python -B src/analysis_t17.py --root <workspace> --raw <PSG-IPA-Sleep_stages> --out <new folder>`
`python -B src/analysis_t18.py --root <workspace> --raw <PSG-IPA-Sleep_stages> --out <new folder>`
`python -B src/analysis_t19.py --root <workspace> --raw <PSG-IPA-Sleep_stages> --out <new folder>`
`python src/figure_shift.py results <figure.png>` (Figure 4)

They take between one and three minutes each, run no model, share `src/t16_core.py` and need the cached M1, M2 and M3
probabilities. Aggregate results: `results/t16/`, `results/t17/`, `results/t18/` and `results/t19/`. T16 gives the estimate with the scorer's own
vote left out of epoch selection, stage pairs and expected edit rates (manuscript Tables 1, 2 and 4, Supplementary
Tables S3, S5 and S7). T17 gives the matched contrast between displayed and undisplayed stages (Tables 1 and 2,
Supplementary Table S4). T18 gives the validation measures of Rault et al. 2023 and the agreement of scorers with
the displayed algorithm and with undisplayed models (Tables 1 and 3, Supplementary Table S10). T19 gives the share of labels each scorer changed, the
estimates without barely edited scorings and the matching on slow waves, and reads the F4-M1 signal from the PSG files (Supplementary Table S11).
Table numbers here refer to manuscript v2.3; the T13 to T15 section above uses v1.7 numbers.
An English summary of the plan is in `analysis_plan/ANALYSIS_PLAN_EN.md`.

**Correction to T14b.** `edit_stats` in `src/analysis_t14b.py` requires valid votes from all other
scorers, so masking scorer 4 in SN1 removed every unanimous epoch of SN1. The acceptance rate in
unanimous epochs without that file is 0.166 (70 of 421 pairs), not 0.202. T16 (X4) gives the
corrected value; the T14b files are kept as released.

**Changelog:** v1.3.0: adds T16 (scorer's own vote left out of epoch selection, stage pairs, expected edit rates, placebo subsets), T17 (matched contrast), T18 (displayed and undisplayed algorithms) and T19 (barely edited scorings, slow waves), the T14b correction and an English summary of the plan. v1.2.0: adds post hoc analyses T13–T15 (mask sensitivity, placebo, recording/scorer inference, vote flow, time-in-bed hypnogram parameters, unedited-scoring sensitivity, hierarchical models).
