# Computer-assisted sleep staging pulls scorers toward the algorithm: an epoch-level reanalysis of twelve technologists on a public multi-scorer dataset

Version: `v1.0.0-submission`. This repository contains analysis code, trained model weights,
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

Citation metadata are in `CITATION.cff`. Four authors are listed in the
submitted manuscript order. Please verify title and author spellings before
publication. Link the future article DOI when available.

## Reproducibility and limitations

Original data remain available only from the provider; this archive excludes
patient-level records. Generated model checkpoints are provided with MIT-licensed
repository code, subject to any applicable upstream dataset/model terms.
Analysis-plan files were deposited retrospectively; stored file hashes and
modification times do not establish prospective preregistration.

## Public plan snapshot and redaction provenance

Machine-specific file paths in the **public copies only** of the analysis plan were replaced with neutral placeholders. The original frozen files remain untouched. `analysis_plan/preregistration_hashes.txt` records original-source SHA256 and timestamps; `analysis_plan/PUBLIC_REDACTION_PROVENANCE.json` records both original and redacted-copy SHA256. Therefore, hashes of redacted public plans intentionally differ from their original-source hashes. This is a retrospective public deposit and is not evidence of prospective preregistration.
