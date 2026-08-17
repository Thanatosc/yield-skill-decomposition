## Material Passport

- **Material ID:** `phase2-validation-20260817`
- **Type:** completed-experiment statistical validation
- **Source runs:** `phase2_formal_plan_20260813_r2`; `phase2_missingness_plan_20260813_r3`
- **Verification status:** `ANALYZED` (read-only validation; no rerun of model fits)
- **Generated:** `2026-08-17T04:33:12.094749+00:00`

## Outcome

Artifact and ledger checks passed: **36/36**.
The primary run contains 750 model-scheme-seed summaries and 300 bootstrap contrasts; the sensitivity run contains 390 contrasts.
Direction conflicts: **25 / 390** (6.4%), all in `trend_contrast`.

## Bootstrap Interpretation

In the primary run, 295/300 contrast intervals exclude zero: split 100/100, trend 95/100, spatial 100/100.
Among the 25 direction conflicts, CI patterns are: {"both_exclude_zero": 20, "primary_cross_zero_only": 1, "sensitivity_cross_zero_only": 4}.
The conflict flag is a direction-consistency diagnostic, not a causal or significance test. Bootstrap intervals are county-cluster intervals for the MSE difference (comparison minus reference).

## Conflict Pattern

| Source dataset | Missingness subset | Model | Conflicts | Sensitivity CI crosses zero | Primary CI crosses zero |
|---|---|---:|---:|---:|---:|
| ia_corn | complete_counties_within_crop_state | ridge | 5 | 0 | 0 |
| ia_soybeans | balanced_prefix_where_supported | xgboost | 5 | 0 | 0 |
| ia_soybeans | complete_counties_within_crop_state | xgboost | 5 | 4 | 0 |
| il_corn | balanced_prefix_where_supported | xgboost | 5 | 0 | 1 |
| il_soybeans | balanced_prefix_where_supported | ridge | 5 | 0 | 0 |

## S3 Weather Skill

Weather skill is reported only for S3 and is descriptive: `1 - model MSE / S3 climatology MSE`. See `phase2_dataset_model_s3_summary.csv` for seed means and standard deviations.

## Statistical Fallacy Scan

All 11 validation categories were checked; statuses below are boundaries for interpretation, not editorial recommendations.

| Category | Status | Evidence / boundary |
|---|---|---|
| Simpson's paradox | ADVISORY | Results are kept stratified by dataset and model; no pooled causal trend is used. |
| Ecological fallacy | CHECKED_BOUNDARY | The unit is county-year and the report makes no individual-level inference. |
| Berkson's paradox | ADVISORY | Missingness subsets change the analyzed population; selection effects remain a sensitivity limitation. |
| Collider bias | NOT_DETECTABLE_FROM_SUMMARIES | The frozen summaries do not expose a causal adjustment graph. |
| Base-rate neglect | NOT_APPLICABLE | No sensitivity, specificity, PPV, or NPV is reported. |
| Regression to the mean | NOT_APPLICABLE | This is blocked out-of-sample prediction, not an extreme-group pre/post intervention. |
| Survivorship bias | CHECKED | No participant attrition process exists; subset retention is reported as missingness sensitivity. |
| Look-elsewhere effect | CAUTION | Three frozen contrasts are primary; the 390-cell sensitivity matrix is descriptive and must not be mined for significance. |
| Garden of forking paths | CAUTION | Execution and seeds are frozen, but confirmatory claims must remain limited to the preregistered contrasts. |
| Correlation != causation | CAUTION | The county panel is observational; predictive error differences are not causal effects of weather. |
| Reverse causality | CAUTION | Temporal feature windows support prediction, not identification of a one-way causal mechanism. |

## Reproducibility Notes

- Formal run status, SQLite ledger counts, summary artifact hashes, and advertised row counts were checked.
- No network access, API key, model rerun, or raw-data mutation was used.
- The sensitivity run is complete but should be described as a missingness sensitivity analysis; `MISSINGNESS_SENSITIVE` is not a causal conclusion.

## Output Files

- `phase2_direction_conflicts_enriched.csv`
- `phase2_core_contrast_summary.csv`
- `phase2_sensitivity_contrast_summary.csv`
- `phase2_dataset_model_s3_summary.csv`
- `phase2_fallacy_scan.csv`
- `phase2_direction_conflicts.svg`
