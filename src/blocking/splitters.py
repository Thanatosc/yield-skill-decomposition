"""Deterministic, information-set explicit splitters for Phase 1.

Indices in :class:`SplitFold` are *row positions*, not DataFrame labels.  This
keeps saved split files stable after a caller resets or changes a DataFrame index.
All transformations, baselines, and model fitting remain the caller's
responsibility and must consume only ``train_index`` rows.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

YEAR_COLUMN = "year"
COUNTY_COLUMN = "county_fips"
DEFAULT_SPATIAL_COLUMN = "crd_abbr"


@dataclass(frozen=True)
class SplitFold:
    """One outer fold with explicit row positions and provenance metadata."""

    scheme: str
    fold_id: str
    train_index: tuple[int, ...]
    test_index: tuple[int, ...]
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        train = tuple(int(value) for value in self.train_index)
        test = tuple(int(value) for value in self.test_index)
        if not train or not test:
            raise ValueError(f"{self.fold_id} must have non-empty train and test indices")
        if set(train) & set(test):
            raise ValueError(f"{self.fold_id} has overlapping train/test indices")
        if len(set(train)) != len(train) or len(set(test)) != len(test):
            raise ValueError(f"{self.fold_id} contains duplicate row positions")
        object.__setattr__(self, "train_index", tuple(sorted(train)))
        object.__setattr__(self, "test_index", tuple(sorted(test)))

    @property
    def train_size(self) -> int:
        return len(self.train_index)

    @property
    def test_size(self) -> int:
        return len(self.test_index)

    def as_dict(self) -> dict[str, Any]:
        return {
            "scheme": self.scheme,
            "fold_id": self.fold_id,
            "train_index": list(self.train_index),
            "test_index": list(self.test_index),
            "metadata": self.metadata,
        }


def _require_frame(frame: pd.DataFrame, *, spatial_column: str | None = None) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    required = {YEAR_COLUMN, COUNTY_COLUMN}
    if spatial_column:
        required.add(spatial_column)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"frame is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("frame must contain at least one row")
    if frame[YEAR_COLUMN].isna().any():
        raise ValueError("year cannot contain missing values")
    years = pd.to_numeric(frame[YEAR_COLUMN], errors="coerce")
    if years.isna().any() or (years % 1 != 0).any():
        raise ValueError("year must contain integer-like values")
    if frame[COUNTY_COLUMN].isna().any():
        raise ValueError("county_fips cannot contain missing values")
    if spatial_column and frame[spatial_column].isna().any():
        raise ValueError(f"{spatial_column} cannot contain missing values")


def _years(frame: pd.DataFrame) -> np.ndarray:
    return np.sort(pd.to_numeric(frame[YEAR_COLUMN]).astype(int).unique())


def _make_fold(
    scheme: str,
    fold_id: str,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    metadata: dict[str, Any],
) -> SplitFold:
    train_index = tuple(np.flatnonzero(train_mask).tolist())
    test_index = tuple(np.flatnonzero(test_mask).tolist())
    return SplitFold(scheme, fold_id, train_index, test_index, metadata)


def s0_random_crossfit(
    frame: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 11,
) -> list[SplitFold]:
    """Year-stratified shuffled cross-fitting reference (S0)."""

    _require_frame(frame)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    labels = pd.to_numeric(frame[YEAR_COLUMN]).astype(int).to_numpy()
    _, counts = np.unique(labels, return_counts=True)
    minimum_count = int(counts.min())
    if minimum_count < n_splits:
        raise ValueError(
            "year-stratified S0 requires at least n_splits rows in every year; "
            f"minimum observed count is {minimum_count}"
        )
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[SplitFold] = []
    for fold_number, (train, test) in enumerate(splitter.split(np.zeros(len(frame)), labels), start=1):
        train_mask = np.zeros(len(frame), dtype=bool)
        test_mask = np.zeros(len(frame), dtype=bool)
        train_mask[train] = True
        test_mask[test] = True
        folds.append(
            _make_fold(
                "S0",
                f"S0_fold_{fold_number:02d}",
                train_mask,
                test_mask,
                {
                    "seed": seed,
                    "n_splits": n_splits,
                    "train_years": sorted(set(labels[train].tolist())),
                    "test_years": sorted(set(labels[test].tolist())),
                    "target_transform": "raw_yield",
                    "index_semantics": "row_position",
                },
            )
        )
    return folds


def s1_leave_one_year_out(frame: pd.DataFrame) -> list[SplitFold]:
    """Leave-one-year-out outer folds (S1)."""

    _require_frame(frame)
    years = _years(frame)
    if len(years) < 2:
        raise ValueError("S1 requires at least two distinct years")
    year_values = pd.to_numeric(frame[YEAR_COLUMN]).astype(int).to_numpy()
    folds: list[SplitFold] = []
    for year in years:
        test_mask = year_values == year
        train_mask = ~test_mask
        folds.append(
            _make_fold(
                "S1",
                f"S1_year_{year}",
                train_mask,
                test_mask,
                {
                    "held_out_year": int(year),
                    "train_years": [int(value) for value in years if value != year],
                    "test_years": [int(year)],
                    "target_transform": "raw_yield",
                    "preprocessing_fit_scope": "outer_train_only",
                    "index_semantics": "row_position",
                },
            )
        )
    return folds


def s1b_rolling_origin(
    frame: pd.DataFrame,
    *,
    test_years: Sequence[int] | None = None,
    minimum_training_years: int = 10,
) -> list[SplitFold]:
    """Strict forward (rolling-origin) folds using only years before the test year."""

    _require_frame(frame)
    if minimum_training_years < 1:
        raise ValueError("minimum_training_years must be positive")
    available = _years(frame)
    requested = available if test_years is None else np.array(sorted({int(y) for y in test_years}))
    unknown = set(requested.tolist()) - set(available.tolist())
    if unknown:
        raise ValueError(f"rolling-origin test years are not in frame: {sorted(unknown)}")
    year_values = pd.to_numeric(frame[YEAR_COLUMN]).astype(int).to_numpy()
    folds: list[SplitFold] = []
    for year in requested:
        prior_years = available[available < year]
        if len(prior_years) < minimum_training_years:
            continue
        test_mask = year_values == year
        train_mask = year_values < year
        folds.append(
            _make_fold(
                "S1b",
                f"S1b_year_{year}",
                train_mask,
                test_mask,
                {
                    "held_out_year": int(year),
                    "train_years": [int(value) for value in prior_years],
                    "test_years": [int(year)],
                    "minimum_training_years": minimum_training_years,
                    "target_transform": "raw_yield",
                    "preprocessing_fit_scope": "outer_train_only",
                    "index_semantics": "row_position",
                },
            )
        )
    if not folds:
        raise ValueError("no rolling-origin fold has enough prior training years")
    return folds


def s2_fold_local_detrend(frame: pd.DataFrame) -> list[SplitFold]:
    """S1 outer folds annotated for fold-local anomaly fitting (S2)."""

    folds: list[SplitFold] = []
    for base in s1_leave_one_year_out(frame):
        metadata = dict(base.metadata)
        metadata.update(
            {
                "target_transform": "county_linear_anomaly",
                "trend_fit_scope": "outer_train_only",
                "reconstruct_to": "raw_yield",
                "trend_fallback": "global_linear_then_global_mean",
            }
        )
        folds.append(SplitFold("S2", base.fold_id.replace("S1_", "S2_"), base.train_index, base.test_index, metadata))
    return folds


def s3_joint_year_spatial_block(
    frame: pd.DataFrame,
    *,
    spatial_column: str = DEFAULT_SPATIAL_COLUMN,
) -> list[SplitFold]:
    """Joint held-out-year × held-out-district folds (S3).

    The training mask excludes the held-out year everywhere *and* the held-out
    spatial block in every other year.  The test set is their intersection.
    """

    _require_frame(frame, spatial_column=spatial_column)
    years = _years(frame)
    blocks = sorted(str(value) for value in frame[spatial_column].unique())
    year_values = pd.to_numeric(frame[YEAR_COLUMN]).astype(int).to_numpy()
    block_values = frame[spatial_column].astype(str).to_numpy()
    folds: list[SplitFold] = []
    for year in years:
        for block in blocks:
            test_mask = (year_values == year) & (block_values == block)
            if not test_mask.any():
                continue
            train_mask = (year_values != year) & (block_values != block)
            if not train_mask.any():
                continue
            folds.append(
                _make_fold(
                    "S3",
                    f"S3_year_{year}_block_{block}",
                    train_mask,
                    test_mask,
                    {
                        "held_out_year": int(year),
                        "held_out_spatial_block": block,
                        "spatial_column": spatial_column,
                        "train_years": sorted(set(year_values[train_mask].tolist())),
                        "test_years": [int(year)],
                        "train_spatial_blocks": sorted(set(block_values[train_mask].tolist())),
                        "test_spatial_blocks": [block],
                        "excluded_year_globally": True,
                        "excluded_spatial_block_all_years": True,
                        "target_transform": "county_linear_anomaly",
                        "trend_fit_scope": "outer_train_only",
                        "reconstruct_to": "raw_yield",
                        "index_semantics": "row_position",
                    },
                )
            )
    if not folds:
        raise ValueError("S3 produced no non-empty year × spatial-block test folds")
    return folds


def assert_fold_partition(folds: Sequence[SplitFold], n_rows: int) -> None:
    """Check that folds cover each row exactly once as test data."""

    if n_rows < 1 or not folds:
        raise ValueError("cannot validate an empty fold collection")
    counts = np.zeros(n_rows, dtype=int)
    for fold in folds:
        for index in (*fold.train_index, *fold.test_index):
            if not 0 <= index < n_rows:
                raise ValueError(f"{fold.fold_id} contains out-of-range row position {index}")
        counts[list(fold.test_index)] += 1
    if not np.all(counts == 1):
        bad = np.flatnonzero(counts != 1).tolist()
        raise ValueError(f"test folds do not partition rows exactly once; bad positions={bad[:10]}")


def save_split_indices(folds: Iterable[SplitFold], path: Path) -> None:
    """Persist split definitions as auditable JSON inside the project."""

    target = path.resolve()
    root = Path(__file__).resolve().parents[2]
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"split output must be inside project root: {target}") from exc
    payload = {"format": "yield-skill-split-v1", "folds": [fold.as_dict() for fold in folds]}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
