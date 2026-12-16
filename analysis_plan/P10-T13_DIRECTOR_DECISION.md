# P10-T13 — Director decision (acceptance recorded 2026-12-16)

The Director accepted T13 in the working session of 2026-12-08, when the T13 report was received and its results were entered in manuscript v1.2 as Supplementary Table S4. No separate decision file was written at the time; this file records that acceptance for the release (T15R). Nothing in T13 was re-run or changed.

## Technical status (from `cache/t13/t13_registry.json`, dated 2026-12-08)
- Status PASS, G1–G5 PASS; post hoc; no training; 236 frozen files verified unchanged.
- Code SHA-256: `src/analysis_t13.py` 1d4308912dd5b5e3…, `directives/run_t13.py` 84022bef4d04fd5c…, `directives/test_t13_synthetic.py` c333ad7c2278f5fb…
- Results SHA-256: `t13_registry.json` f49ad0be65a7bb3b…, `t13_details.json` b2d4efb5c74d7db3…, `TableS4_HA4_common_masks.csv` 5e9f54fba7048d23…, `TableS4_HA4_summary.csv` 498dd7d75fa8ce61… (verified on PC 2026-12-16).

## Accepted results (HA4 mask sensitivity, Supplementary Table S4)
- H1 original HA4: Hodges–Lehmann 0.0442, exact p 0.0024, D > 0 for 11 of 12 scorers.
- H2 per-scorer common mask: 0.0422, p 0.0034, 11 of 12.
- H3 global common mask (5,000 epochs): 0.0439, p 0.0024, 11 of 12.
- H4 raw agreement instead of κ: 0.0322, p 0.0049, 10 of 12 (scorer 6 changes sign).
- H5 (ceiling association) descriptive only, not interpreted.

## Decision
HA4 is not sensitive to the epoch mask; the raw-agreement version keeps the direction for 10 of 12 scorers. T13 is a post hoc sensitivity analysis and does not replace the pre-specified HA4. Results are reported in Supplementary Table S4 and the Results text of manuscript v1.7. T13 code and results go into release v1.2.0.
