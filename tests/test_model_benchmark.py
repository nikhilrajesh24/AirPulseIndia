import numpy as np
import pandas as pd
import pytest

from scripts.model_benchmark import (
    expanding_folds,
    feature_arrays,
    metric_bundle,
    seasonal_mase_scale,
)


def test_expanding_folds_are_chronological_and_leave_final_test_untouched():
    folds, final = expanding_folds(100)
    assert len(folds) == 5
    assert folds[0]["train_end_exclusive"] == 65
    assert folds[-1]["forecast_end_exclusive"] == 85
    assert final == {
        "train_end_exclusive": 85,
        "forecast_start": 85,
        "forecast_end_exclusive": 100,
    }
    for i, fold in enumerate(folds):
        assert fold["forecast_start"] == fold["train_end_exclusive"]
        if i:
            assert fold["train_end_exclusive"] == folds[i - 1]["forecast_end_exclusive"]


def test_expanding_folds_reject_insufficient_periods():
    with pytest.raises(ValueError):
        expanding_folds(10)


def test_feature_arrays_use_past_observations_and_station_context():
    history = [(0, 10.0), (1, 12.0), (3, 11.0)]
    sequence, features = feature_arrays(
        history, 4, pd.Timestamp("2024-01-05"), 0, 2, 10.0, 2.0, 3, "daily"
    )
    assert sequence.shape == (3, 2)
    assert np.allclose(sequence[:, 0], [0.0, 1.0, 0.5])
    assert np.allclose(sequence[:, 1], [4/3, 1.0, 1/3])
    assert features.shape == (3 * 2 + 2 + 2,)


def test_metric_bundle_reports_expected_errors():
    metrics = metric_bundle(
        np.asarray([10.0, 20.0, 30.0]),
        np.asarray([12.0, 18.0, 33.0]),
        mase_scale=2.0,
    )
    assert metrics["n_targets"] == 3
    assert metrics["mae"] == pytest.approx(7/3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(17/3))
    assert metrics["mase"] == pytest.approx(7/6)
