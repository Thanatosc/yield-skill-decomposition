from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.blocking import SplitFold, state_transfer_year_folds
from src.models.phase2_analysis import missingness_subset_manifest
from src.models.phase2_runner import (
    _inner_folds,
    build_formal_missingness_plan,
    execute_formal_fold_unit,
    fold_local_year_strata,
    formal_model_units,
    matched_training_fold,
    phase2_panel_sets,
    s0_matched_to_s1_folds,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_formal_inner_folds_mirror_rolling_and_joint_spatiotemporal_schemes() -> None:
    frame = pd.DataFrame(
        [
            {"year": year, "ag_district": block}
            for year in range(2000, 2006)
            for block in ("10", "20")
            for _ in range(2)
        ]
    )
    rolling = _inner_folds(frame, "S1b", 11, 3)
    assert rolling
    for inner_train, validation, _ in rolling:
        assert frame.iloc[inner_train]["year"].max() < frame.iloc[validation]["year"].min()
    joint = _inner_folds(frame, "S3", 11, 3)
    assert joint
    for inner_train, validation, _ in joint:
        validation_year = int(frame.iloc[validation]["year"].iloc[0])
        validation_block = str(frame.iloc[validation]["ag_district"].iloc[0])
        assert validation_year not in set(frame.iloc[inner_train]["year"])
        assert validation_block not in set(frame.iloc[inner_train]["ag_district"])


def test_missingness_plan_reuses_primary_and_duplicate_row_sets() -> None:
    rows = []
    for state, prefix in (("IA", "19"), ("IL", "17")):
        for crop in ("corn", "soybeans"):
            for county_number in range(1, 5):
                county = f"{prefix}{county_number:03d}"
                block = "10" if county_number <= 2 else "20"
                for year in range(2000, 2025):
                    if county_number == 4 and year == 2024:
                        continue
                    rows.append(
                        {
                            "row_id": f"{state}_{crop}_{county}_{year}",
                            "state_alpha": state,
                            "crop": crop,
                            "county_fips": county,
                            "ag_district": block,
                            "year": year,
                        }
                    )
    panel = pd.DataFrame(rows)
    units, subsets = build_formal_missingness_plan(
        panel,
        missingness_subset_manifest(panel),
        models=["ridge"],
        seeds=[11],
        schemes=["S1"],
    )
    assert len(subsets) == 8
    assert len(units) == sum(frame["year"].nunique() for frame in subsets.values())
    assert all(unit["dataset_scope"] == "missingness_sensitivity" for unit in units)
    assert {unit["subset_name"] for unit in units} == {
        "complete_counties_within_crop_state",
        "balanced_prefix_where_supported",
    }


def test_state_transfer_holds_out_year_and_state_everywhere() -> None:
    frame = pd.DataFrame(
        [
            {"state_alpha": state, "year": year}
            for state in ("IA", "IL")
            for year in (2022, 2023, 2024)
            for _ in range(2)
        ]
    )
    folds = state_transfer_year_folds(frame)
    assert len(folds) == 6
    for fold in folds:
        train = frame.iloc[list(fold.train_index)]
        test = frame.iloc[list(fold.test_index)]
        year = fold.metadata["held_out_year"]
        state = fold.metadata["held_out_state"]
        assert set(test["year"]) == {year}
        assert set(test["state_alpha"]) == {state}
        assert year not in set(train["year"])
        assert state not in set(train["state_alpha"])


def test_single_formal_fold_executes_offline(tmp_path) -> None:
    rows = []
    for county_number, (state, county, block) in enumerate(
        (("IA", "19001", "70"), ("IA", "19003", "70"), ("IL", "17001", "30"), ("IL", "17003", "80"))
    ):
        for year in range(2000, 2008):
            rows.append(
                {
                    "row_id": f"{state}_{county}_{year}",
                    "county_fips": county,
                    "state_alpha": state,
                    "crop": "corn",
                    "year": year,
                    "ag_district": block,
                    "latitude": 40.0 + county_number,
                    "longitude": -95.0 + county_number,
                    "x1": county_number + year / 1000,
                    "yield": 100 + county_number + year - 2000,
                }
            )
    panel = pd.DataFrame(rows)
    train = tuple(np.flatnonzero(panel["year"].to_numpy() != 2007).tolist())
    test = tuple(np.flatnonzero(panel["year"].to_numpy() == 2007).tolist())
    unit = {
        "unit_id": "offline_fold",
        "dataset": "corn_joint",
        "model": "ridge",
        "seed": 11,
        "scheme": "S1",
        "fold": {
            "fold_id": "S1_year_2007",
            "train_index": list(train),
            "test_index": list(test),
            "metadata": {"held_out_year": 2007},
        },
    }
    implementation = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "phase2_implementation_freeze_v0.1.yaml").read_text(encoding="utf-8")
    )
    output, checksum = execute_formal_fold_unit(
        panel,
        unit,
        feature_columns=["year", "latitude", "longitude", "x1"],
        implementation=implementation,
        output=tmp_path / "fold.json",
    )
    assert output.is_file()
    assert len(checksum) == 64


def test_single_formal_fold_can_write_compressed_artifact(tmp_path) -> None:
    rows = []
    for county_number, county in enumerate(("19001", "19003")):
        for year in range(2000, 2006):
            rows.append(
                {
                    "row_id": f"IA_{county}_{year}",
                    "county_fips": county,
                    "state_alpha": "IA",
                    "crop": "corn",
                    "year": year,
                    "ag_district": "70",
                    "latitude": 40.0 + county_number,
                    "longitude": -95.0 + county_number,
                    "x1": county_number + year / 1000,
                    "yield": 100 + county_number + year - 2000,
                }
            )
    panel = pd.DataFrame(rows)
    train = tuple(np.flatnonzero(panel["year"].to_numpy() != 2005).tolist())
    test = tuple(np.flatnonzero(panel["year"].to_numpy() == 2005).tolist())
    implementation = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "phase2_implementation_freeze_v0.1.yaml").read_text(
            encoding="utf-8"
        )
    )
    output, checksum = execute_formal_fold_unit(
        panel,
        {
            "unit_id": "compressed_fold",
            "dataset": "ia_corn",
            "model": "ridge",
            "seed": 11,
            "scheme": "S1",
            "fold": {
                "fold_id": "S1_year_2005",
                "train_index": list(train),
                "test_index": list(test),
                "metadata": {"held_out_year": 2005},
            },
        },
        feature_columns=["year", "latitude", "longitude", "x1"],
        implementation=implementation,
        output=tmp_path / "fold.json.gz",
    )
    assert output.is_file()
    assert len(checksum) == 64


def test_matched_companion_preserves_test_rows_and_training_size() -> None:
    panel = pd.DataFrame(
        [{"county_fips": f"19{i:03d}", "year": year} for year in range(2000, 2005) for i in range(1, 11)]
    )
    reference = SplitFold(
        "S3",
        "reference",
        tuple(range(30)),
        tuple(range(40, 50)),
        {"held_out_year": 2004, "held_out_spatial_block": "70"},
    )
    matched = matched_training_fold(panel, reference, scheme="S2_MATCHED_TO_S3", seed=11)
    assert matched.test_index == reference.test_index
    assert matched.train_size == reference.train_size
    assert not set(matched.train_index) & set(matched.test_index)
    assert 2004 not in set(panel.iloc[list(matched.train_index)]["year"])


def test_s0_matched_collection_forces_same_year_non_test_rows_into_training() -> None:
    panel = pd.DataFrame(
        [
            {"county_fips": f"19{i:03d}", "year": year}
            for year in range(2000, 2005)
            for i in range(1, 11)
        ]
    )
    from src.blocking import s1_leave_one_year_out

    folds = s0_matched_to_s1_folds(
        panel,
        seed=11,
        s1_folds=s1_leave_one_year_out(panel),
    )
    assert len(folds) == 25
    test_counts = np.zeros(len(panel), dtype=int)
    years = panel["year"].to_numpy()
    for fold in folds:
        test_counts[list(fold.test_index)] += 1
        held_out_year = fold.metadata["held_out_test_year"]
        same_year_non_test = set(np.flatnonzero(years == held_out_year)) - set(
            fold.test_index
        )
        assert same_year_non_test <= set(fold.train_index)
        assert fold.train_size == 40
    np.testing.assert_array_equal(test_counts, np.ones(len(panel), dtype=int))


def test_dataset_partition_and_formal_unit_planning_never_mix_crops() -> None:
    rows = []
    for state, prefix in (("IA", "19"), ("IL", "17")):
        for crop in ("corn", "soybeans"):
            for county_number in range(1, 11):
                county = f"{prefix}{county_number:03d}"
                block = "10" if county_number <= 5 else "20"
                for year in range(2000, 2025):
                    rows.append(
                        {
                            "state_alpha": state,
                            "crop": crop,
                            "county_fips": county,
                            "ag_district": block,
                            "year": year,
                        }
                    )
    primary, transfer = phase2_panel_sets(pd.DataFrame(rows))
    assert len(primary) == 4
    assert len(transfer) == 2
    units = formal_model_units(
        primary,
        seeds=[11],
        state_transfer_panel_by_dataset=transfer,
    )
    assert units
    for unit in units:
        source = transfer[unit["dataset"]] if unit["scheme"] == "STATE_TRANSFER" else primary[unit["dataset"]]
        assert source["crop"].nunique() == 1
        if unit["scheme"] == "STATE_TRANSFER":
            assert set(source["state_alpha"]) == {"IA", "IL"}
        else:
            assert source["state_alpha"].nunique() == 1


def test_s2_matched_execution_uses_fold_local_detrending(tmp_path, monkeypatch) -> None:
    rows = []
    for county_number, county in enumerate(("19001", "19003", "19005", "19007")):
        for year in range(2000, 2006):
            rows.append(
                {
                    "row_id": f"IA_{county}_{year}",
                    "county_fips": county,
                    "state_alpha": "IA",
                    "crop": "corn",
                    "year": year,
                    "ag_district": "70",
                    "latitude": 40.0 + county_number,
                    "longitude": -95.0 + county_number,
                    "x1": county_number + year / 1000,
                    "yield": 100 + county_number + year - 2000,
                }
            )
    panel = pd.DataFrame(rows)
    train = tuple(np.flatnonzero(panel["year"].to_numpy() != 2005).tolist())
    test = tuple(np.flatnonzero(panel["year"].to_numpy() == 2005).tolist())
    observed: dict[str, bool] = {}

    def fake_tune(*args, **kwargs):
        observed["detrend"] = bool(kwargs["detrend"])
        test_frame = args[3]
        return np.full(len(test_frame), 100.0), {"selected_parameters": {}}

    monkeypatch.setattr("src.models.phase2_runner.tune_and_fit_predict", fake_tune)
    implementation = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "phase2_implementation_freeze_v0.1.yaml").read_text(
            encoding="utf-8"
        )
    )
    execute_formal_fold_unit(
        panel,
        {
            "unit_id": "s2_matched_offline",
            "dataset": "ia_corn",
            "model": "ridge",
            "seed": 11,
            "scheme": "S2_MATCHED_TO_S3",
            "fold": {
                "fold_id": "S2m_year_2005_block_70",
                "train_index": list(train),
                "test_index": list(test),
                "metadata": {"held_out_year": 2005},
            },
        },
        feature_columns=["year", "latitude", "longitude", "x1"],
        implementation=implementation,
        output=tmp_path / "s2_matched.json",
    )
    assert observed["detrend"] is True


def test_year_strata_thresholds_ignore_changed_test_targets() -> None:
    panel = pd.DataFrame(
        [
            {
                "county_fips": county,
                "year": year,
                "yield": 100 + (year - 2000) + county_number,
            }
            for county_number, county in enumerate(("19001", "19003"))
            for year in range(2000, 2006)
        ]
    )
    train = panel[panel["year"] < 2005].copy()
    test = panel[panel["year"] == 2005].copy()
    _, audit_a = fold_local_year_strata(train, test)
    changed = test.copy()
    changed["yield"] += 1000
    _, audit_b = fold_local_year_strata(train, changed)
    assert audit_a["training_year_anomaly_p10"] == audit_b["training_year_anomaly_p10"]
    assert audit_a["training_year_anomaly_p90"] == audit_b["training_year_anomaly_p90"]
