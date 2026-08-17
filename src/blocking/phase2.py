"""Phase 2 split helpers beyond the shared S0-S3 core."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.blocking.splitters import SplitFold


def state_transfer_year_folds(
    frame: pd.DataFrame,
    *,
    state_column: str = "state_alpha",
    year_column: str = "year",
) -> list[SplitFold]:
    """Joint held-out-year x held-out-state sensitivity folds."""

    required = {state_column, year_column}
    missing = sorted(required - set(frame))
    if missing:
        raise ValueError(f"frame is missing state-transfer columns: {missing}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("state-transfer frame must be non-empty and complete")
    years = pd.to_numeric(frame[year_column], errors="raise").astype(int).to_numpy()
    states = frame[state_column].astype(str).to_numpy()
    folds = []
    for year in sorted(set(years.tolist())):
        for state in sorted(set(states.tolist())):
            test_mask = (years == year) & (states == state)
            train_mask = (years != year) & (states != state)
            if not test_mask.any() or not train_mask.any():
                continue
            folds.append(
                SplitFold(
                    "STATE_TRANSFER",
                    f"state_transfer_year_{year}_state_{state}",
                    tuple(np.flatnonzero(train_mask).tolist()),
                    tuple(np.flatnonzero(test_mask).tolist()),
                    {
                        "held_out_year": int(year),
                        "held_out_state": state,
                        "excluded_year_globally": True,
                        "excluded_state_all_years": True,
                        "role": "sensitivity_not_sequential_attribution_input",
                        "target_transform": "county_linear_anomaly",
                        "trend_fit_scope": "outer_train_only",
                    },
                )
            )
    if not folds:
        raise ValueError("state-transfer splitter produced no folds")
    return folds
