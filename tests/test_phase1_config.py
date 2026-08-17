from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "phase1_kill_test.yaml"


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_frozen_primary_metric_and_signed_attribution() -> None:
    config = load_config()
    assert config["protocol_version"] == "0.2"
    assert config["evaluation"]["target_scale"] == "raw_yield"
    assert config["evaluation"]["primary_loss"] == "oof_mse"
    assert config["attribution"]["allow_negative"] is True


def test_rolling_origin_window_is_explicit_2010_through_2024() -> None:
    config = load_config()
    rolling = config["schemes"]["S1b_rolling_origin"]
    assert rolling["minimum_training_years"] == 10
    assert rolling["test_years"] == list(range(2010, 2025))


def test_detrend_and_unseen_block_fallbacks_are_executable() -> None:
    config = load_config()
    detrend = config["schemes"]["S2_fold_local_detrend"]
    assert detrend["minimum_county_observations"] == 2
    assert detrend["fallback_order"] == ["global_linear", "global_training_mean"]
    climatology = config["baseline_options"]["climatology"]
    assert climatology["unseen_spatial_block_fallback"] == "global_training_mean"
    assert config["schemes"]["S3_joint_year_spatial_block"]["spatial_mapping"].endswith(
        "iowa_county_crd_v2023.csv"
    )


def test_missing_targets_have_preregistered_sensitivity_gates() -> None:
    config = load_config()
    assert config["data"]["missing_yield_policy"] == (
        "retain_missing_rows_as_absent_observations_no_imputed_targets"
    )
    assert config["data"]["complete_county_sensitivity_count"] == 48
    assert config["data"]["balanced_prefix_sensitivity_years"] == [2000, 2014]
    assert config["evaluation"]["missing_target_sensitivity"] == [
        "complete_counties_all_years",
        "balanced_prefix_all_counties",
    ]
    assert config["evaluation"]["missingness_conflict_policy"].startswith("downgrade")


def test_weather_representation_is_labeled_preliminary_and_gated() -> None:
    config = load_config()
    assert config["data"]["weather_aggregation_policy"].endswith(
        "weather_aggregation_policy_v0.1.yaml"
    )
    assert config["data"]["phase1_weather_scope"].startswith("preliminary")
    assert config["evaluation"]["weather_representation_conflict_policy"].startswith(
        "downgrade"
    )
