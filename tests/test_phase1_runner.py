from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from src.blocking import assert_fold_partition, s1_leave_one_year_out, s3_joint_year_spatial_block

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT_ROOT / "scripts" / "run_phase1_kill_test.py"
SPEC = importlib.util.spec_from_file_location("phase1_runner", RUNNER_PATH)
assert SPEC and SPEC.loader
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def matching_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year in range(2000, 2004):
        for county, block in (
            ("19001", "SW"),
            ("19003", "SW"),
            ("19005", "NE"),
            ("19007", "NE"),
            ("19009", "SW"),
            ("19011", "NE"),
        ):
            rows.append(
                {
                    "row_id": f"{county}_{year}",
                    "county_fips": county,
                    "year": year,
                    "crd_abbr": block,
                }
            )
    return pd.DataFrame(rows)


def test_s0_matched_folds_partition_rows_and_match_s1_training_size() -> None:
    frame = matching_frame()
    s1 = s1_leave_one_year_out(frame)
    folds = RUNNER.s0_matched_to_s1(frame, 11, s1)
    assert_fold_partition(folds, len(frame))
    assert len(folds) == 20
    assert all(fold.train_size == 18 for fold in folds)
    assert all(fold.train_size == fold.metadata["actual_training_size"] for fold in folds)
    for fold in folds:
        held_year = fold.metadata["held_out_test_year"]
        test = frame.iloc[list(fold.test_index)]
        assert (test["year"] == held_year).all()


def test_s1_matched_to_s3_preserves_s3_test_rows_and_training_size() -> None:
    frame = matching_frame()
    s3 = s3_joint_year_spatial_block(frame)
    folds = RUNNER.s1_matched_to_s3(frame, 11, s3)
    assert_fold_partition(folds, len(frame))
    assert [fold.test_index for fold in folds] == [fold.test_index for fold in s3]
    assert [fold.train_size for fold in folds] == [fold.train_size for fold in s3]
    for fold in folds:
        held_year = fold.metadata["held_out_year"]
        train = frame.iloc[list(fold.train_index)]
        assert (train["year"] != held_year).all()
