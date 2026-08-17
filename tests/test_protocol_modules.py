from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.blocking import (
    assert_fold_partition,
    s0_random_crossfit,
    s1_leave_one_year_out,
    s1b_rolling_origin,
    s2_fold_local_detrend,
    s3_joint_year_spatial_block,
)
from src.detrend import fit_fold_local_trend
from src.models.baselines import (
    fit_fold_matched_climatology,
    fit_fold_matched_spatial_nearest_neighbor,
    fit_fold_matched_trend_extrapolation,
)
from src.models.metrics import sequential_attribution, weather_skill


def synthetic_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year in range(2000, 2004):
        for county_number, (county, block, lat, lon) in enumerate(
            (("19001", "SW", 41.0, -94.0), ("19003", "SW", 41.2, -94.2),
             ("19005", "NE", 43.0, -91.0), ("19007", "NE", 43.2, -91.2)),
            start=1,
        ):
            rows.append(
                {
                    "county_fips": county,
                    "year": year,
                    "crd_abbr": block,
                    "latitude": lat,
                    "longitude": lon,
                    "yield": 100 + 2 * (year - 2000) + county_number,
                    "weather": float(year - 2000),
                }
            )
    return pd.DataFrame(rows)


class SplitterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = synthetic_frame()

    def test_s0_is_year_stratified_and_partitions_rows(self) -> None:
        folds = s0_random_crossfit(self.frame, n_splits=2, seed=11)
        assert_fold_partition(folds, len(self.frame))
        for fold in folds:
            train_years = set(self.frame.iloc[list(fold.train_index)]["year"])
            test_years = set(self.frame.iloc[list(fold.test_index)]["year"])
            self.assertEqual(train_years, {2000, 2001, 2002, 2003})
            self.assertEqual(test_years, {2000, 2001, 2002, 2003})

    def test_s1_and_s2_have_identical_outer_rows(self) -> None:
        s1 = s1_leave_one_year_out(self.frame)
        s2 = s2_fold_local_detrend(self.frame)
        assert_fold_partition(s1, len(self.frame))
        assert_fold_partition(s2, len(self.frame))
        self.assertEqual([(f.train_index, f.test_index) for f in s1], [(f.train_index, f.test_index) for f in s2])
        self.assertTrue(all(f.metadata["trend_fit_scope"] == "outer_train_only" for f in s2))

    def test_s1b_never_uses_future_year(self) -> None:
        folds = s1b_rolling_origin(self.frame, minimum_training_years=2)
        self.assertEqual([f.metadata["held_out_year"] for f in folds], [2002, 2003])
        for fold in folds:
            train_years = set(self.frame.iloc[list(fold.train_index)]["year"])
            held = fold.metadata["held_out_year"]
            self.assertTrue(all(year < held for year in train_years))

    def test_s3_excludes_year_and_block_from_training(self) -> None:
        folds = s3_joint_year_spatial_block(self.frame)
        self.assertEqual(len(folds), 8)
        for fold in folds:
            train = self.frame.iloc[list(fold.train_index)]
            test = self.frame.iloc[list(fold.test_index)]
            held_year = fold.metadata["held_out_year"]
            held_block = fold.metadata["held_out_spatial_block"]
            self.assertTrue((train["year"] != held_year).all())
            self.assertTrue((train["crd_abbr"] != held_block).all())
            self.assertTrue((test["year"] == held_year).all())
            self.assertTrue((test["crd_abbr"] == held_block).all())


class FoldLocalFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = synthetic_frame()
        cls.train = cls.frame[cls.frame.year < 2003].copy()
        cls.test = cls.frame[cls.frame.year == 2003].copy()

    def test_trend_fit_is_unchanged_by_test_target(self) -> None:
        model_a, train_anomaly_a, test_trend_a = fit_fold_local_trend(self.train, self.test)
        changed_test = self.test.copy()
        changed_test["yield"] += 100000
        model_b, train_anomaly_b, test_trend_b = fit_fold_local_trend(self.train, changed_test)
        self.assertEqual(model_a.as_dict(), model_b.as_dict())
        np.testing.assert_allclose(train_anomaly_a, train_anomaly_b)
        np.testing.assert_allclose(test_trend_a, test_trend_b)

    def test_climatology_s3_unseen_block_uses_global_training_mean(self) -> None:
        train = self.frame[self.frame.crd_abbr == "SW"].copy()
        test = self.frame[self.frame.crd_abbr == "NE"].copy()
        baseline = fit_fold_matched_climatology(train)
        predictions = baseline.predict(test)
        np.testing.assert_allclose(predictions, baseline.global_mean)
        self.assertNotIn("NE", baseline.spatial_means)

    def test_nearest_neighbor_uses_only_training_coordinates(self) -> None:
        baseline = fit_fold_matched_spatial_nearest_neighbor(self.train)
        changed = self.test.copy()
        changed["yield"] = -999999
        predictions_a = baseline.predict(self.test)
        predictions_b = baseline.predict(changed)
        np.testing.assert_allclose(predictions_a, predictions_b)

    def test_trend_baseline_has_raw_yield_scale(self) -> None:
        baseline = fit_fold_matched_trend_extrapolation(self.train)
        prediction = baseline.predict(self.test)
        self.assertEqual(prediction.shape, (len(self.test),))
        self.assertTrue(np.isfinite(prediction).all())


class MetricTests(unittest.TestCase):
    def test_signed_sequential_contrasts_allow_negative_values(self) -> None:
        result = sequential_attribution({"S0": 4, "S1": 3, "S2": 5, "S3": 2})
        self.assertEqual(result, {"split_contrast": -1, "trend_contrast": 2, "spatial_contrast": -3})

    def test_weather_skill_uses_matched_s3_baseline(self) -> None:
        self.assertAlmostEqual(weather_skill(2, 4), 0.5)


if __name__ == "__main__":
    unittest.main()
