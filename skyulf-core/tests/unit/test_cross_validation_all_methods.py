"""Comprehensive cross-validation tests for all 5 CV methods across
both Simple (Basic Training) and Advanced (Tuning) flows.

Tests:
  - K-Fold
  - Stratified K-Fold
  - Shuffle Split
  - Time Series Split (with auto-sort and explicit time column)
  - Nested CV

Each method is tested for both classification and regression.
Advanced Tuning flow tests each CV method inside hyperparameter search.
"""

from typing import Literal

import numpy as np
import pandas as pd
import pytest

from skyulf.data.dataset import SplitDataset
from skyulf.modeling._tuning import TuningCalculator, TuningConfig, cv_policy, splitters
from skyulf.modeling.base import StatefulEstimator
from skyulf.modeling.classification import (
    LogisticRegressionApplier,
    LogisticRegressionCalculator,
)
from skyulf.modeling.cross_validation import _build_splitter
from skyulf.modeling.regression import (
    RidgeRegressionApplier,
    RidgeRegressionCalculator,
)


@pytest.mark.parametrize("train,valid", [(0, 0), (0, 3), (3, 0), (5, 2)])
def test_predefined_split_preserves_positions_with_overlapping_indices(train, valid):
    """Validation rows must stay last even when both frames start at index zero."""
    X = np.arange(train + valid).reshape(-1, 1)
    y = X.ravel() + 10
    array_cv, _, _ = splitters.build_predefined_split_cv(
        X[:train], y[:train], (X[train:], y[train:])
    )
    frame_cv, features, labels = splitters.build_predefined_split_cv_frames(
        (pd.DataFrame(X[:train]), pd.Series(y[:train])),
        (pd.DataFrame(X[train:]), pd.Series(y[train:])),
    )
    expected = [-1] * train + [0] * valid
    assert array_cv.test_fold.tolist() == frame_cv.test_fold.tolist() == expected
    pd.testing.assert_frame_equal(features, pd.DataFrame(X))
    pd.testing.assert_series_equal(labels, pd.Series(y))


@pytest.mark.parametrize("seed", [0, 83])
def test_shuffle_split_matches_training_and_first_holdout(seed):
    """ShuffleSplit always honors the seed even when K-fold shuffling is disabled."""
    config = TuningConfig(
        cv_type="shuffle_split", cv_folds=3, cv_shuffle=False, cv_random_state=seed
    )
    training = _build_splitter("shuffle_split", 3, "classification", False, seed)
    tuning = splitters.select_cv_by_type(config, "classification")
    holdout = splitters.build_holdout_cv(config)
    X = np.arange(23)
    expected = [rows.tolist() for _, rows in training.split(X)]
    assert len(expected) == 3 and all(len(rows) == 5 for rows in expected)
    assert [rows.tolist() for _, rows in tuning.split(X)] == expected
    repeated = splitters.build_shuffle_split_cv(config)
    assert [rows.tolist() for _, rows in repeated.split(X)] == expected
    assert [rows.tolist() for _, rows in holdout.split(X)] == expected[:1]


def test_standard_time_split_ignores_shuffle_but_policy_rejects_it():
    """Ordinary time folds accept the default shuffle flag without reordering input."""
    config = TuningConfig(cv_type="time_series_split", cv_folds=3, cv_shuffle=True)
    training = _build_splitter(config.cv_type, config.cv_folds, "regression")
    tuning = splitters.select_cv_by_type(config, "regression")
    X = np.arange(12)
    for splitter in (training, tuning):
        assert [test.tolist() for _, test in splitter.split(X)] == [
            [3, 4, 5],
            [6, 7, 8],
            [9, 10, 11],
        ]
    with pytest.raises(ValueError, match="Temporal CV requires cv_shuffle=false"):
        cv_policy.policy_splitter(config, "regression", X, {"times": X})


def test_stratified_regression_fallback_is_specific_to_ordinary_cv(caplog):
    """Only training warns on fallback and explicit policies still reject this combination."""
    config = TuningConfig(cv_type="stratified_k_fold", cv_folds=3, cv_shuffle=False)
    training = _build_splitter(config.cv_type, config.cv_folds, "regression", shuffle=False)
    tuning = splitters.select_cv_by_type(config, "regression")
    assert sum("falling back to plain KFold" in msg for msg in caplog.messages) == 1
    X = np.arange(12)
    for splitter in (training, tuning):
        assert [test.tolist() for _, test in splitter.split(X)] == X.reshape(3, 4).tolist()
    with pytest.raises(ValueError, match="Stratified CV requires classification"):
        cv_policy.policy_splitter(config, "regression", X, {})


@pytest.mark.parametrize(
    ("labels", "side"),
    [(["rare"] + ["usual"] * 8, "training"), ([0, 0, 0, 1, 0, 0, 1, 0, 0], "validation")],
)
def test_plain_kfold_warns_once_on_actual_class_loss(labels, side, caplog):
    """Diagnose missing classes without dropping folds or flooding candidate searches."""
    config = TuningConfig(cv_type="k_fold", cv_folds=3, cv_shuffle=False)
    tuning = splitters.select_cv_by_type(config, "classification")
    X = np.arange(len(labels))
    for _ in range(2):
        held_out = [test.tolist() for _, test in tuning.split(X, pd.Series(labels))]
        assert held_out == X.reshape(3, 3).tolist()
    messages = [message for message in caplog.messages if "stratified_k_fold" in message]
    assert len(messages) == 1
    assert side in messages[0] and "fold 1" in messages[0]


def test_imbalanced_classification_replays_legacy_folds_until_stratification_is_requested():
    """Saved searches without a CV method must keep their seeded validation rows."""
    from sklearn.model_selection import KFold

    labels = np.repeat(["common", "rare"], [27, 3])
    X = np.arange(len(labels))
    legacy = TuningConfig(cv_folds=3, cv_random_state=11)
    stratified = TuningConfig(cv_type="stratified_k_fold", cv_folds=3, cv_random_state=11)
    original = KFold(3, shuffle=True, random_state=11)
    plain = splitters.select_cv_by_type(legacy, "classification")
    balanced = splitters.select_cv_by_type(stratified, "classification")
    rows = [test.tolist() for _, test in plain.split(X, labels)]
    assert rows == [test.tolist() for _, test in original.split(X)]
    assert [sum(labels[test] == "rare") for test in rows] == [0, 2, 1]
    assert [sum(labels[test] == "rare") for _, test in balanced.split(X, labels)] == [1, 1, 1]


def test_plain_kfold_ignores_discarded_weight_check_for_diagnostics(caplog):
    """Only fitted folds should warn when the preliminary weight check draws different rows."""
    from skyulf.modeling._cv_weights import preflight_weights

    labels = np.array([0] * 9 + [1] * 3)
    X = np.arange(len(labels))
    tuning = splitters.build_standard_splitter("k_fold", 3, "classification", True, None)
    state = np.random.get_state()
    try:
        np.random.seed(3)
        preflight_weights(np.ones(len(labels)), tuning, X, labels)
        actual = [labels[test].sum() for _, test in tuning.split(X, labels)]
    finally:
        np.random.set_state(state)
    assert actual == [1, 1, 1]
    assert not any("stratified_k_fold" in message for message in caplog.messages)


def test_plain_kfold_checks_healthy_deterministic_search_once(monkeypatch):
    """Avoid recounting the same classes for every candidate on fixed folds."""
    from unittest.mock import Mock

    config = TuningConfig(cv_type="k_fold", cv_folds=3, cv_shuffle=False)
    tuning = splitters.select_cv_by_type(config, "classification")
    factorize = Mock(wraps=pd.factorize)
    monkeypatch.setattr(pd, "factorize", factorize)
    labels = pd.Series([0, 1, 2] * 3)
    for _ in range(2):
        assert len(list(tuning.split(np.arange(9), labels))) == 3
    factorize.assert_called_once()


def test_plain_kfold_leaves_unhashable_labels_to_the_estimator():
    """A diagnostic must not fail the split for labels sklearn KFold does not inspect."""
    config = TuningConfig(cv_type="k_fold", cv_folds=3, cv_shuffle=False)
    tuning = splitters.select_cv_by_type(config, "classification")
    labels = pd.Series([{"class": value} for value in range(6)])
    assert [test.tolist() for _, test in tuning.split(np.arange(6), labels)] == [
        [0, 1],
        [2, 3],
        [4, 5],
    ]


@pytest.mark.parametrize("problem", ["classification", "regression"])
def test_plain_kfold_does_not_warn_for_valid_splits(problem, caplog):
    """Ordinary regression and full class coverage should stay quiet."""
    config = TuningConfig(cv_type="k_fold", cv_folds=3, cv_shuffle=False)
    tuning = splitters.select_cv_by_type(config, problem)
    labels = [0, 1, 2] * 3 if problem == "classification" else list(range(9))
    assert len(list(tuning.split(np.arange(9), labels))) == 3
    assert not any("stratified_k_fold" in message for message in caplog.messages)


@pytest.mark.parametrize("method", ["k_fold", "stratified_k_fold"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_kfold_membership_matches_across_training_and_tuning(method, shuffle):
    """The same CV settings must score identical rows in training and both tuning paths."""
    labels = np.tile([0, 0, 1], 12)
    config = TuningConfig(cv_type=method, cv_folds=3, cv_shuffle=shuffle, cv_random_state=83)
    training = _build_splitter(method, 3, "classification", shuffle, 83)
    tuning = splitters.select_cv_by_type(config, "classification")
    policy = cv_policy.policy_splitter(config, "classification", labels, {})

    def test_rows(splitter):
        """Compare held-out row positions including fold order."""
        return [test.tolist() for _, test in splitter.split(np.arange(len(labels)), labels)]

    assert test_rows(training) == test_rows(tuning) == test_rows(policy)


# ---------------------------------------------------------------------------
# Fixtures â€” larger datasets so multi-fold CV doesn't starve
# ---------------------------------------------------------------------------


@pytest.fixture
def classification_dataset():
    """Binary classification: 50 samples, two features."""
    rng = np.random.RandomState(42)
    n = 50
    X = rng.randn(n, 2)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    df = pd.DataFrame({"f1": X[:, 0], "f2": X[:, 1], "target": y})
    train = df.iloc[:40].reset_index(drop=True)
    test = df.iloc[40:].reset_index(drop=True)
    return SplitDataset(train=train, test=test)


@pytest.fixture
def regression_dataset():
    """Linear regression: y = 2*x1 + x2 + noise, 50 samples."""
    rng = np.random.RandomState(42)
    n = 50
    X = rng.randn(n, 2)
    y = 2 * X[:, 0] + X[:, 1] + rng.randn(n) * 0.1
    df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "target": y})
    train = df.iloc[:40].reset_index(drop=True)
    test = df.iloc[40:].reset_index(drop=True)
    return SplitDataset(train=train, test=test)


@pytest.fixture
def timeseries_classification_dataset():
    """Classification dataset with a datetime column, intentionally unsorted."""
    rng = np.random.RandomState(42)
    n = 50
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    X = rng.randn(n, 2)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    df = pd.DataFrame({"date": dates, "f1": X[:, 0], "f2": X[:, 1], "target": y})
    # Shuffle rows to simulate unsorted data
    df = df.sample(frac=1, random_state=99).reset_index(drop=True)
    train = df.iloc[:40].reset_index(drop=True)
    test = df.iloc[40:].reset_index(drop=True)
    return SplitDataset(train=train, test=test)


@pytest.fixture
def timeseries_regression_dataset():
    """Regression dataset with a datetime column, intentionally unsorted."""
    rng = np.random.RandomState(42)
    n = 50
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    X = rng.randn(n, 2)
    y = 2 * X[:, 0] + X[:, 1] + rng.randn(n) * 0.1
    df = pd.DataFrame({"date": dates, "x1": X[:, 0], "x2": X[:, 1], "target": y})
    df = df.sample(frac=1, random_state=99).reset_index(drop=True)
    train = df.iloc[:40].reset_index(drop=True)
    test = df.iloc[40:].reset_index(drop=True)
    return SplitDataset(train=train, test=test)


def _make_classification_estimator() -> StatefulEstimator:
    return StatefulEstimator(
        LogisticRegressionCalculator(),
        LogisticRegressionApplier(),
        "test_node",
    )


def _make_regression_estimator() -> StatefulEstimator:
    return StatefulEstimator(
        RidgeRegressionCalculator(),
        RidgeRegressionApplier(),
        "test_node",
    )


def _assert_cv_result(result: dict, n_folds: int, problem_type: str) -> None:
    """Shared assertions for any CV result."""
    assert "aggregated_metrics" in result, "Missing aggregated_metrics key"
    assert "folds" in result, "Missing folds key"
    assert "cv_config" in result, "Missing cv_config key"
    assert len(result["folds"]) == n_folds, f"Expected {n_folds} folds, got {len(result['folds'])}"

    agg = result["aggregated_metrics"]
    assert len(agg) > 0, "No aggregated metrics returned"

    # Each metric should have mean/std/min/max
    for metric_name, stats in agg.items():
        assert "mean" in stats, f"{metric_name} missing mean"
        assert "std" in stats, f"{metric_name} missing std"
        assert "min" in stats, f"{metric_name} missing min"
        assert "max" in stats, f"{metric_name} missing max"

    if problem_type == "classification":
        assert "accuracy" in agg, "Classification should have accuracy"
        assert 0.0 <= agg["accuracy"]["mean"] <= 1.0
    else:
        assert "r2" in agg or "mse" in agg, "Regression should have r2 or mse"

    # Per-fold checks
    for fold in result["folds"]:
        assert "fold" in fold
        assert "metrics" in fold
        assert isinstance(fold["metrics"], dict)
        assert len(fold["metrics"]) > 0


# =========================================================================
# SIMPLE FLOW â€” Basic Training cross_validate (all 5 CV methods)
# =========================================================================


class TestSimpleCVClassification:
    """Basic Training CV â€” Classification with all 5 methods."""

    def test_k_fold(self, classification_dataset: SplitDataset) -> None:
        est = _make_classification_estimator()
        result = est.cross_validate(
            classification_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="k_fold",
            shuffle=True,
        )
        _assert_cv_result(result, n_folds=3, problem_type="classification")
        assert result["cv_config"]["cv_type"] == "k_fold"

    def test_stratified_k_fold(self, classification_dataset: SplitDataset) -> None:
        est = _make_classification_estimator()
        result = est.cross_validate(
            classification_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="stratified_k_fold",
            shuffle=True,
        )
        _assert_cv_result(result, n_folds=3, problem_type="classification")
        assert result["cv_config"]["cv_type"] == "stratified_k_fold"

    def test_shuffle_split(self, classification_dataset: SplitDataset) -> None:
        est = _make_classification_estimator()
        result = est.cross_validate(
            classification_dataset,
            "target",
            {},
            n_folds=4,
            cv_type="shuffle_split",
        )
        _assert_cv_result(result, n_folds=4, problem_type="classification")
        assert result["cv_config"]["cv_type"] == "shuffle_split"

    def test_time_series_split_auto_detect(
        self, timeseries_classification_dataset: SplitDataset
    ) -> None:
        """Time Series Split with auto-detected datetime column."""
        est = _make_classification_estimator()
        logs: list[str] = []
        result = est.cross_validate(
            timeseries_classification_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="time_series_split",
            log_callback=logs.append,
        )
        _assert_cv_result(result, n_folds=3, problem_type="classification")
        assert result["cv_config"]["cv_type"] == "time_series_split"
        # Should have auto-detected and sorted
        assert any("auto-detected" in log or "sorted" in log for log in logs), (
            f"Expected auto-detect log, got: {logs}"
        )

    def test_time_series_split_explicit_column(
        self, timeseries_classification_dataset: SplitDataset
    ) -> None:
        """Time Series Split with user-specified time column."""
        est = _make_classification_estimator()
        logs: list[str] = []
        result = est.cross_validate(
            timeseries_classification_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="time_series_split",
            time_column="date",
            log_callback=logs.append,
        )
        _assert_cv_result(result, n_folds=3, problem_type="classification")
        assert any("sorted by 'date'" in log for log in logs), (
            f"Expected sort-by-date log, got: {logs}"
        )

    def test_nested_cv(self, classification_dataset: SplitDataset) -> None:
        est = _make_classification_estimator()
        result = est.cross_validate(
            classification_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="nested_cv",
            shuffle=True,
        )
        _assert_cv_result(result, n_folds=3, problem_type="classification")
        assert result["cv_config"]["cv_type"] == "nested_cv"
        assert "inner_folds" in result["cv_config"]
        # Each fold should have inner_cv_mean
        for fold in result["folds"]:
            assert "inner_cv_mean" in fold, "Nested CV fold missing inner_cv_mean"


class TestSimpleCVRegression:
    """Basic Training CV â€” Regression with all 5 methods."""

    def test_k_fold(self, regression_dataset: SplitDataset) -> None:
        est = _make_regression_estimator()
        result = est.cross_validate(
            regression_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="k_fold",
            shuffle=True,
        )
        _assert_cv_result(result, n_folds=3, problem_type="regression")

    def test_stratified_k_fold_fallback(self, regression_dataset: SplitDataset) -> None:
        """Stratified K-Fold on regression should fall back to regular K-Fold."""
        est = _make_regression_estimator()
        result = est.cross_validate(
            regression_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="stratified_k_fold",
        )
        _assert_cv_result(result, n_folds=3, problem_type="regression")

    def test_shuffle_split(self, regression_dataset: SplitDataset) -> None:
        est = _make_regression_estimator()
        result = est.cross_validate(
            regression_dataset,
            "target",
            {},
            n_folds=4,
            cv_type="shuffle_split",
        )
        _assert_cv_result(result, n_folds=4, problem_type="regression")

    def test_time_series_split_auto_detect(
        self, timeseries_regression_dataset: SplitDataset
    ) -> None:
        est = _make_regression_estimator()
        logs: list[str] = []
        result = est.cross_validate(
            timeseries_regression_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="time_series_split",
            log_callback=logs.append,
        )
        _assert_cv_result(result, n_folds=3, problem_type="regression")
        assert any("auto-detected" in log or "sorted" in log for log in logs)

    def test_time_series_split_explicit_column(
        self, timeseries_regression_dataset: SplitDataset
    ) -> None:
        est = _make_regression_estimator()
        logs: list[str] = []
        result = est.cross_validate(
            timeseries_regression_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="time_series_split",
            time_column="date",
            log_callback=logs.append,
        )
        _assert_cv_result(result, n_folds=3, problem_type="regression")
        assert any("sorted by 'date'" in log for log in logs)

    def test_time_series_split_no_datetime_column(self, regression_dataset: SplitDataset) -> None:
        """Time Series Split without any datetime column â€” should warn and use row order."""
        est = _make_regression_estimator()
        logs: list[str] = []
        result = est.cross_validate(
            regression_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="time_series_split",
            log_callback=logs.append,
        )
        _assert_cv_result(result, n_folds=3, problem_type="regression")
        assert any(
            "no datetime column" in log.lower() or "already sorted" in log.lower() for log in logs
        )

    def test_nested_cv(self, regression_dataset: SplitDataset) -> None:
        est = _make_regression_estimator()
        result = est.cross_validate(
            regression_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="nested_cv",
        )
        _assert_cv_result(result, n_folds=3, problem_type="regression")
        assert result["cv_config"]["cv_type"] == "nested_cv"
        for fold in result["folds"]:
            assert "inner_cv_mean" in fold


# =========================================================================
# ADVANCED FLOW â€” Tuning with each CV method Ã— each search strategy
# =========================================================================

# All 5 tuning strategies
TUNING_STRATEGIES = ["grid", "random", "halving_grid", "halving_random", "optuna"]

# All 5 CV methods
CV_METHODS = ["k_fold", "stratified_k_fold", "shuffle_split", "time_series_split", "nested_cv"]


def _run_tuning_test(
    dataset: SplitDataset,
    problem_type: str,
    cv_type: Literal[
        "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
    ],
    strategy: Literal["grid", "random", "optuna", "halving_grid", "halving_random"],
) -> None:
    """Run a tuning session with the given strategy and cv_type.

    Halving strategies may fail on small data â€” we accept that as expected.
    """
    if problem_type == "classification":
        calculator = LogisticRegressionCalculator()
        metric = "accuracy"
        search_space = {"C": [0.1, 1.0], "solver": ["lbfgs"]}
    else:
        calculator = RidgeRegressionCalculator()
        metric = "r2"
        search_space = {"alpha": [0.01, 1.0]}

    tuner = TuningCalculator(calculator)
    config = TuningConfig(
        strategy=strategy,
        metric=metric,
        n_trials=2,
        cv_folds=3,
        cv_type=cv_type,
        cv_shuffle=True,
        cv_random_state=42,
        search_space=search_space,
    )

    assert isinstance(dataset.train, pd.DataFrame)
    X = dataset.train.drop(columns=["target"])
    y = dataset.train["target"]

    # Drop datetime columns (not features)
    datetime_cols = X.select_dtypes(include=["datetime64", "datetimetz"]).columns
    if len(datetime_cols) > 0:
        X = X.drop(columns=datetime_cols)

    try:
        result = tuner.tune(X.values, y.values, config)
        assert result.best_params is not None
        assert result.best_score != 0.0
        assert result.n_trials >= 1
        assert len(result.trials) >= 1
    except ValueError as e:
        # Halving strategies can legitimately fail on small datasets
        err = str(e)
        if "min_resources_" in err and "max_resources_" in err:
            pytest.skip(f"Halving strategy needs more data: {err}")
        raise


class TestAdvancedTuningCV:
    """Grid Search â€” verify each CV method works."""

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_grid_classification(
        self,
        classification_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        _run_tuning_test(classification_dataset, "classification", cv_type, "grid")

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_grid_regression(
        self,
        regression_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        _run_tuning_test(regression_dataset, "regression", cv_type, "grid")


class TestRandomSearchCV:
    """Random Search â€” verify each CV method works."""

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_random_classification(
        self,
        classification_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        _run_tuning_test(classification_dataset, "classification", cv_type, "random")

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_random_regression(
        self,
        regression_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        _run_tuning_test(regression_dataset, "regression", cv_type, "random")


class TestHalvingGridCV:
    """Halving Grid Search â€” verify each CV method works."""

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_halving_grid_classification(
        self,
        classification_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        _run_tuning_test(classification_dataset, "classification", cv_type, "halving_grid")

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_halving_grid_regression(
        self,
        regression_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        _run_tuning_test(regression_dataset, "regression", cv_type, "halving_grid")


class TestHalvingRandomCV:
    """Halving Random Search â€” verify each CV method works."""

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_halving_random_classification(
        self,
        classification_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        _run_tuning_test(classification_dataset, "classification", cv_type, "halving_random")

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_halving_random_regression(
        self,
        regression_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        _run_tuning_test(regression_dataset, "regression", cv_type, "halving_random")


class TestOptunaCV:
    """Optuna Search â€” verify each CV method works."""

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_optuna_classification(
        self,
        classification_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        try:
            _run_tuning_test(classification_dataset, "classification", cv_type, "optuna")
        except ImportError:
            pytest.skip("Optuna not installed")

    @pytest.mark.parametrize("cv_type", CV_METHODS)
    def test_optuna_regression(
        self,
        regression_dataset: SplitDataset,
        cv_type: Literal[
            "k_fold", "stratified_k_fold", "time_series_split", "shuffle_split", "nested_cv"
        ],
    ) -> None:
        try:
            _run_tuning_test(regression_dataset, "regression", cv_type, "optuna")
        except ImportError:
            pytest.skip("Optuna not installed")


# =========================================================================
# EDGE CASES
# =========================================================================


class TestCVEdgeCases:
    """Edge cases and special scenarios."""

    def test_progress_callback_called(self, classification_dataset: SplitDataset) -> None:
        """Verify progress_callback is invoked with correct fold numbers."""
        est = _make_classification_estimator()
        progress_calls: list[tuple[int, int]] = []

        def progress_cb(current: int, total: int) -> None:
            progress_calls.append((current, total))

        est.cross_validate(
            classification_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="k_fold",
            progress_callback=progress_cb,
        )
        assert len(progress_calls) == 3
        assert progress_calls == [(1, 3), (2, 3), (3, 3)]

    def test_nested_cv_inner_folds_capped(self, classification_dataset: SplitDataset) -> None:
        """With n_folds=3, inner folds should be min(3, 3-1) = 2."""
        est = _make_classification_estimator()
        result = est.cross_validate(
            classification_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="nested_cv",
        )
        assert result["cv_config"]["inner_folds"] == 2

    def test_nested_cv_inner_folds_for_5_folds(self, classification_dataset: SplitDataset) -> None:
        """With n_folds=5, inner folds should be min(3, 5-1) = 3."""
        est = _make_classification_estimator()
        result = est.cross_validate(
            classification_dataset,
            "target",
            {},
            n_folds=5,
            cv_type="nested_cv",
        )
        assert result["cv_config"]["inner_folds"] == 3

    def test_time_series_missing_column_warns(self, classification_dataset: SplitDataset) -> None:
        """Specifying a nonexistent time column should warn and use row order."""
        est = _make_classification_estimator()
        logs: list[str] = []
        result = est.cross_validate(
            classification_dataset,
            "target",
            {},
            n_folds=3,
            cv_type="time_series_split",
            time_column="nonexistent_column",
            log_callback=logs.append,
        )
        _assert_cv_result(result, n_folds=3, problem_type="classification")
        assert any("not found" in log for log in logs), f"Expected 'not found' warning, got: {logs}"

    def test_cv_2_folds_minimum(self, classification_dataset: SplitDataset) -> None:
        """Minimum 2 folds should work for all methods."""
        est = _make_classification_estimator()
        for cv_type in [
            "k_fold",
            "stratified_k_fold",
            "shuffle_split",
            "time_series_split",
            "nested_cv",
        ]:
            result = est.cross_validate(
                classification_dataset,
                "target",
                {},
                n_folds=2,
                cv_type=cv_type,
            )
            _assert_cv_result(result, n_folds=2, problem_type="classification")
