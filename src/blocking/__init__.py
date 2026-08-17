"""Leakage-aware outer splitters for the frozen yield protocol."""

from .phase2 import state_transfer_year_folds
from .splitters import (
    SplitFold,
    assert_fold_partition,
    s0_random_crossfit,
    s1_leave_one_year_out,
    s1b_rolling_origin,
    s2_fold_local_detrend,
    s3_joint_year_spatial_block,
    save_split_indices,
)

__all__ = [
    "SplitFold",
    "assert_fold_partition",
    "s0_random_crossfit",
    "s1_leave_one_year_out",
    "s1b_rolling_origin",
    "s2_fold_local_detrend",
    "s3_joint_year_spatial_block",
    "save_split_indices",
    "state_transfer_year_folds",
]
