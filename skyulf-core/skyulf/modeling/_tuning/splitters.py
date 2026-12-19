"""CV splitter construction for hyperparameter tuning.

Leaf module (F-18 split of ``engine.py``): the ``_build_*_cv`` family.
Splitters only need the problem type from the wrapped calculator, so it is
taken as an explicit ``problem_type`` argument.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold,
    PredefinedSplit,
    ShuffleSplit,
    StratifiedKFold,
    TimeSeriesSplit,
)

from .schemas import TuningConfig


def build_cv_splitter(
    X: Any,
    y: Any,
    config: TuningConfig,
    validation_data: tuple[Any, Any] | None,
    problem_type: str,
) -> tuple[Any, Any, Any]:
    """Builds the CV splitter (or ``PredefinedSplit``) plus the ``X``/``y`` to search over.

    When ``validation_data`` is provided, it is concatenated with ``X``/``y`` and a
    ``PredefinedSplit`` is used so the searcher trains on ``X`` and validates on it.
    Otherwise a CV splitter is chosen from ``config`` (holdout, nested CV inner folds,
    time series, shuffle, stratified, or plain K-fold).
    """
    if validation_data is not None:
        return build_predefined_split_cv(X, y, validation_data)

    return select_cv_by_type(config, problem_type), X, y


def build_predefined_split_cv(
    X: Any,
    y: Any,
    validation_data: tuple[Any, Any],
) -> tuple[Any, Any, Any]:
    """Concatenates train/val data and builds a ``PredefinedSplit`` over it.

    Numpy (frameless) variant — the frame-based per-fold-refit variant is
    ``build_predefined_split_cv_frames``.

    The search treats ``X`` (train) as always-in-training-set (-1) and the concatenated
    ``validation_data`` as the single test fold (0), so the searcher trains on ``X`` and
    validates on ``validation_data``.
    """
    X_val, y_val = validation_data

    X_for_search = np.concatenate([X, X_val], axis=0)
    y_for_search = np.concatenate([y, y_val], axis=0)
    return _validation_split(len(X), len(X_val)), X_for_search, y_for_search


def build_predefined_split_cv_frames(
    preprocessing_frames: tuple[Any, Any],
    validation_frames: tuple[Any, Any],
) -> tuple[Any, Any, Any]:
    """Frame variant of ``build_predefined_split_cv`` for per-fold refit.

    Concatenates the pre-transform train and validation frames (positional
    index reset so the mask aligns) and builds a ``PredefinedSplit`` where
    train rows are always in training (-1) and validation rows form the
    single scoring fold (0): the preprocessing chain refits on train rows
    only and candidates score against untouched validation rows.
    """

    def _as_pandas(frame: Any) -> Any:
        return frame.to_pandas() if hasattr(frame, "to_pandas") else frame

    X_train, y_train = preprocessing_frames
    X_val, y_val = validation_frames

    X_for_search = pd.concat([_as_pandas(X_train), _as_pandas(X_val)], ignore_index=True)
    y_for_search = pd.concat([_as_pandas(y_train), _as_pandas(y_val)], ignore_index=True)
    return _validation_split(len(X_train), len(X_val)), X_for_search, y_for_search


def _validation_split(train_rows: int, validation_rows: int) -> PredefinedSplit:
    """Assign the trailing validation rows to fold zero and keep training rows out of it."""
    test_fold = np.zeros(train_rows + validation_rows, dtype=int)
    test_fold[:train_rows] = -1
    return PredefinedSplit(test_fold)


def build_shuffle_split(n_splits: int, random_state: int | None) -> ShuffleSplit:
    """Reserve 20% for each split, independent of the K-fold shuffle flag."""
    return ShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=random_state)


def build_holdout_cv(config: TuningConfig) -> Any:
    """Builds the single-split (20% holdout) CV used when ``cv_enabled`` is False."""
    return build_shuffle_split(1, config.cv_random_state)


def build_shuffle_split_cv(config: TuningConfig) -> Any:
    """Builds a repeated shuffle-split CV splitter for ``cv_type == "shuffle_split"``."""
    return build_shuffle_split(config.cv_folds, config.cv_random_state)


class _ClassificationKFold(KFold):
    """Diagnose missing classes on the actual folds without consuming an extra RNG draw."""

    _checked = False
    # Preflight draws its own folds. Diagnose only the rows actually used by training.
    split_for_weight_check = KFold.split

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
        """Keep sklearn membership and warn once per search, even across many candidates."""
        folds = super().split(X, y, groups)
        if self._checked or np.ndim(y) != 1:
            yield from folds
            return
        try:
            codes, classes = pd.factorize(np.asarray(y), use_na_sentinel=False)
        except TypeError:
            # KFold does not require hashable labels. Leave validation to the estimator.
            yield from folds
            return
        totals = np.bincount(codes)
        for index, (train, test) in enumerate(folds, start=1):
            counts = np.bincount(codes[test], minlength=len(classes))
            missing_train = np.any(counts == totals)
            if missing_train or np.any(counts == 0):
                side = "training" if missing_train else "validation"
                logging.getLogger(__name__).warning(
                    "Classification fold %d is missing a class in its %s rows. "
                    "Consider stratified_k_fold and no more folds than the smallest class count.",
                    index,
                    side,
                )
                self._checked = True
                yield train, test
                yield from folds
                return
            yield train, test
        self._checked = not self.shuffle or isinstance(self.random_state, (int, np.integer))


def build_kfold(
    n_splits: int,
    shuffle: bool,
    random_state: int | None,
    *,
    stratified: bool,
    classification: bool = False,
) -> KFold | StratifiedKFold:
    """Construct the selected K-fold splitter, omitting the seed for unshuffled folds."""
    cls = StratifiedKFold if stratified else _ClassificationKFold if classification else KFold
    return cls(n_splits=n_splits, shuffle=shuffle, random_state=random_state if shuffle else None)


def build_standard_splitter(
    method: str, folds: int, problem_type: str, shuffle: bool, seed: int | None
) -> Any:
    """Share ordinary training and tuning folds without applying explicit policy rules."""
    if method == "time_series_split":
        return TimeSeriesSplit(n_splits=folds)
    if method == "shuffle_split":
        return build_shuffle_split(folds, seed)
    return build_kfold(
        folds,
        shuffle,
        seed,
        stratified=method == "stratified_k_fold" and problem_type == "classification",
        classification=problem_type == "classification",
    )


def select_cv_by_type(config: TuningConfig, problem_type: str) -> Any:
    """Expose the inner splitter for nested capability checks, otherwise use ordinary folds."""
    if not config.cv_enabled:
        return build_holdout_cv(config)
    if config.cv_type == "nested_cv":
        return build_nested_inner_cv(config, problem_type)
    return build_standard_splitter(
        config.cv_type, config.cv_folds, problem_type, config.cv_shuffle, config.cv_random_state
    )


def nested_inner_folds(config: TuningConfig) -> int:
    """Resolve explicit inner folds or preserve the historical nested default."""
    inner = config.cv_inner_folds
    if inner is None:
        inner = min(3, config.cv_folds - 1) if config.cv_folds > 2 else 2
    if type(inner) is not int or inner < 2:
        raise ValueError("cv_inner_folds must be an integer of at least 2.")
    return inner


def build_nested_inner_cv(config: TuningConfig, problem_type: str) -> Any:
    """Builds the inner-fold CV splitter used for candidate scoring during nested CV tuning."""
    return build_kfold(
        nested_inner_folds(config),
        config.cv_shuffle,
        config.cv_random_state,
        stratified=problem_type == "classification",
    )
