# Yield Skill Decomposition

Reproducibility repository for the study *Auditing Information Sets in Machine-Learning Crop-Yield Prediction: Temporal, Spatial, and Weather Skill Across Two States and Two Crops*.

## Training-coverage and trend-estimator extension

The follow-up study *Training coverage and trend estimation jointly shape county-level crop-yield prediction* is implemented in [experiments/training_coverage_v0.2.0](experiments/training_coverage_v0.2.0/README.md). It compares raw-yield, county-linear and global-linear pipelines under exact-count training masks and strictly forward evaluation. The compact code includes a no-fit numerical replay and an explicit opt-in fitting adapter; input data and prediction checkpoints are distributed through the matching Zenodo data version.

Version 0.2.0 is published in the existing Zenodo series: [software DOI 10.5281/zenodo.23102227](https://doi.org/10.5281/zenodo.23102227) and [data DOI 10.5281/zenodo.23102228](https://doi.org/10.5281/zenodo.23102228). Public record access and uploaded-file checksums have been verified. Follow the extension README for the matching files and run commands. The new intervals are exploratory and conditional on existing predictions and masks; the historical calibration used pre-mask history. The original version 0.1.0 results and citations below remain unchanged.

## Study purpose

The project measures how apparent county-level crop-yield prediction skill changes when the permitted information set is made progressively stricter. Four Iowa and Illinois corn and soybean panels from 2000-2024 are evaluated with five model classes and five protocol-frozen seeds.

The main schemes are:

- **S0:** year-stratified random interpolation reference.
- **S1:** leave-one-year-out evaluation.
- **S1b:** rolling-origin forward-deployment sensitivity.
- **S2:** S1 with fold-local county detrending and original-scale reconstruction.
- **S3:** joint held-out-year by held-out-agricultural-district evaluation.

Sequential MSE contrasts are order-dependent changes in prediction tasks. They are not independent, additive, or causal temporal, trend, and spatial components.

## Frozen result status

Phase 2 is complete and frozen. Replacing the matched random reference with held-out-year evaluation increased median MSE by 261.8% across the 100 dataset-model-seed cells; adding the agricultural-district holdout increased it by a further 62.4%. Under S3, the best model in each panel retained mean \(R^2\) of 0.372-0.441 and reduced MSE by 42.3%-49.3% relative to the global outer-training mean.

The lower-tail analysis is a retrospective outcome-stratified diagnostic. Outer-training anomalies determine the thresholds, and held-out observed yield assigns the district-year stratum only after prediction. It is not a prospective disaster classifier. Trend effects are heterogeneous and sensitive to panel completeness.

## Public repository contents

```text
configs/                         frozen protocol and implementation specifications
data/processed/phase2/           compact processed panels and manifests
docs/                            protocol and preparation records
src/                             ingestion, features, splitters, models, and execution code
scripts/                         orchestration, validation, and reproducibility utilities
tests/                           unit and protocol tests
results/phase2/validation/       final validation reports and compact ledgers
results/phase2/formal_runs/      selected final summary files
paper/figures/                   canonical figures and retained figure sources
paper/supplement/                frozen supplementary result tables
```

Internal manuscript drafts, review records, caches, credentials, raw downloads, superseded runs, and multi-gigabyte fold artifacts are excluded from Git. The complete frozen final-run artifacts, including row-level predictions and ledgers, are archived separately on Zenodo. The published software version DOI is [10.5281/zenodo.21978235](https://doi.org/10.5281/zenodo.21978235), and the published dataset version DOI is [10.5281/zenodo.21978237](https://doi.org/10.5281/zenodo.21978237).

## Installation and tests

Python 3.11 is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,full]"
python -m pytest -q
```

All tests included in the public release pass. A clean environment is recommended before any future rerun because the working environment emitted a nonblocking NumPy binary-compatibility warning.

## Credentials and source data

USDA NASS Quick Stats and NASA Earthdata credentials must be supplied through user environment variables. Never place credentials in configuration files, command history committed to Git, issue text, or archives.

Raw USDA, Daymet, and Census downloads are excluded. The repository includes source manifests and derived compact panels needed to audit the frozen analysis. Users remain responsible for complying with each upstream provider's terms.

## Artifact tiers

- **GitHub:** maintained code, frozen configurations, tests, compact processed inputs, compact result ledgers, figures, and supplementary tables.
- **Zenodo software record:** immutable release snapshot of the GitHub repository with a version DOI.
- **Zenodo dataset record:** complete frozen final-run outputs and audit artifacts with a separate version DOI.

The manuscript cites the two version DOIs for the exact archived release. Concept DOIs may additionally be supplied as links to future versions.

## Citation

Use [CITATION.cff](CITATION.cff) for author metadata and the software citation. Cite the frozen Phase 2 dataset separately as `10.5281/zenodo.21978237`.

## License

Source code is released under the MIT License. The derived processed data and result artifacts are released under CC BY 4.0. Raw upstream USDA, Daymet, and Census downloads are not redistributed.

## Author

Siyu Cai  
School of Computing and Artificial Intelligence, Southwest Jiaotong University  
ORCID: 0009-0003-3716-0008
