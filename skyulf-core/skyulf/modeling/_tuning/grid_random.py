"""The grid/random search strategy: candidate generation and the per-fold CV loop.

Leaf module (F-18 split of ``engine.py``). The wrapped model calculator is
passed through whole (never destructured) so that attribute failures — e.g.
a calculator without ``default_params`` — still surface inside each fold's
try/except and degrade to a ``-inf`` fold score instead of aborting the
search.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.svm import SVC

from ...engines.sklearn_bridge import SklearnBridge
from .._class_weights import sample_weight_for_fit, split_class_weight_params
from .._cv_weights import prepare_weights, take_weights
from .._evaluation.common import sanitize_metrics
from .._evaluation.metrics import calculate_classification_metrics, calculate_regression_metrics
from .._sample_weights import SampleWeightError
from ..base import BaseModelCalculator
from ..cross_validation import _apply_fold_preprocessing
from .cv_policy import FrozenSplit, take_rows
from .fold_pipeline import FoldAwareModelStep
from .metrics import CUSTOM_SCORER_BUILDERS, resolve_scorer
from .params import clean_search_space, instantiate_model, seed_params
from .schemas import TuningConfig, TuningResult

if TYPE_CHECKING:
    from ..fold_preprocessing import FoldPreprocessor


def generate_search_candidates(config: TuningConfig) -> list[dict[str, Any]]:
    """Generates the list of hyperparameter candidates for grid or random search."""
    param_space = clean_search_space(config.search_space)
    if config.strategy == "grid":
        return list(ParameterGrid(param_space))
    # Random Search
    return list(
        ParameterSampler(
            param_space,
            n_iter=config.n_trials,
            random_state=config.random_state,
        )
    )


def _complete_candidate_score(
    fold_scores: list[float], candidate_idx: int, log_callback: Callable[[str], None] | None
) -> float:
    """Reject candidates with failed folds rather than averaging a surviving subset."""
    n_failed = sum(1 for s in fold_scores if s == -float("inf"))
    if n_failed:
        if log_callback and n_failed < len(fold_scores):
            log_callback(
                f"  [Candidate {candidate_idx + 1}] disqualified: "
                f"{n_failed}/{len(fold_scores)} CV folds failed"
            )
        return -float("inf")
    return float(np.mean(fold_scores)) if fold_scores else -float("inf")


def _score_candidate_fold(
    model: Any,
    X_valid: Any,
    y_valid: Any,
    y_original: Any,
    y_encoded: Any,
    preprocessing: Any,
    metric: str | Callable[..., float],
    model_calculator: BaseModelCalculator,
    evaluation_metrics: dict[str, float] | None,
) -> float:
    """Score and report outer metrics using the same original-label view."""
    scorer = resolve_scorer(metric, y_original, getattr(model_calculator, "problem_type", None))
    view, original_valid = _candidate_evaluation_view(
        model, y_valid, y_original, y_encoded, preprocessing
    )
    score = scorer(view, X_valid, original_valid)
    if evaluation_metrics is not None:
        calculate = (
            calculate_classification_metrics
            if model_calculator.problem_type == "classification"
            else calculate_regression_metrics
        )
        # A custom scorer may mutate its view or decoded targets.
        if not isinstance(metric, str):
            view, original_valid = _candidate_evaluation_view(
                model, y_valid, y_original, y_encoded, preprocessing
            )
        evaluation_metrics.update(sanitize_metrics(calculate(view, X_valid, original_valid)))
    return score


def _candidate_evaluation_view(
    model: Any, y_valid: Any, y_original: Any, y_encoded: Any, preprocessing: Any
) -> tuple[Any, Any]:
    """Expose predictions and probability columns in the original target class order."""
    mapping = FoldAwareModelStep._build_label_map(y_original, y_encoded, model, preprocessing)
    if mapping is None:
        return model, y_valid
    view = FoldAwareModelStep(estimator=model)
    view.model_ = model
    view.preprocessor_ = None
    view.label_map_ = mapping
    original_valid = np.array([mapping[label] for label in np.asarray(y_valid)])
    return view, original_valid


def _uses_only_labels(metric: Any) -> bool:
    """Keep calibration for callable and registered scorers, including built-in overrides."""
    return (
        type(metric) is str
        and metric not in CUSTOM_SCORER_BUILDERS
        and metric
        in (
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
        )
    )


def _skip_unused_svc_calibration(
    model: Any, params: dict[str, Any], metric: Any, evaluation_metrics: dict | None
) -> None:
    """Avoid Platt's internal CV on disposable fits scored only through predict."""
    if (
        type(model) is SVC
        and evaluation_metrics is None
        and _uses_only_labels(metric)
        and model.probability is True
        and "probability" not in params
        and type(model.random_state) is int
        and model.verbose is False
        and model.max_iter == -1
    ):
        model.probability = False


def fit_and_score_candidate_fold(
    candidate_idx: int,
    fold_idx: int,
    params: dict[str, Any],
    model_class: Any,
    cv: Any,
    X_any: Any,
    y_any: Any,
    X_arr: Any,
    y_arr: Any,
    train_idx: Any,
    val_idx: Any,
    metric: str,
    log_callback: Callable[[str], None] | None,
    preprocessing: FoldPreprocessor | None = None,
    fold_errors: list[str] | None = None,
    seed_params_overlay: dict[str, Any] | None = None,
    *,
    model_calculator: BaseModelCalculator,
    sample_weight: Any = None,
    evaluation_metrics: dict[str, float] | None = None,
    evaluation_coverage: dict[str, Any] | None = None,
) -> float:
    """Fits one candidate on a single CV fold and returns its score, or ``-inf`` on failure.

    Errors (e.g. incompatible params) are caught and logged rather than raised, so a single
    bad fold doesn't abort the whole candidate evaluation. When ``fold_errors`` is provided,
    every failure message is appended so the search can surface them if every trial fails.
    """
    # Split
    X_train_fold = take_rows(X_any, train_idx)
    y_train_fold = take_rows(y_any, train_idx)
    X_val_fold = take_rows(X_any, val_idx)
    y_val_fold = take_rows(y_any, val_idx)
    y_original = y_train_fold

    fold_weight = prepare_weights(
        take_weights(sample_weight, train_idx), len(train_idx), preprocessing
    )

    try:
        # Contain preprocessing failures within the fold just like model-fit failures.
        X_train_fold, y_train_fold, X_val_fold, y_val_fold, fold_weight = _apply_fold_preprocessing(
            preprocessing,
            X_train_fold,
            y_train_fold,
            X_val_fold,
            y_val_fold,
            fold_weight,
            evaluation_coverage=evaluation_coverage,
        )

        X_train_fold, y_train_fold = SklearnBridge.to_sklearn(
            (X_train_fold, y_train_fold), validate_features=True
        )
        X_val_fold, y_val_fold = SklearnBridge.to_sklearn(
            (X_val_fold, y_val_fold), validate_features=True
        )
        constructor_params, class_weight = split_class_weight_params(
            model_class,
            {**model_calculator.default_params, **(seed_params_overlay or {}), **params},
        )
        model = instantiate_model(model_class, constructor_params)
        _skip_unused_svc_calibration(model, params, metric, evaluation_metrics)
        sample_weight = sample_weight_for_fit(model, class_weight, y_train_fold, fold_weight)
        fit_kwargs = {"sample_weight": sample_weight} if sample_weight is not None else {}
        model.fit(X_train_fold, y_train_fold, **fit_kwargs)

        score = _score_candidate_fold(
            model,
            X_val_fold,
            y_val_fold,
            y_original,
            y_train_fold,
            preprocessing,
            metric,
            model_calculator,
            evaluation_metrics,
        )

        if log_callback:
            n_splits = cv.get_n_splits(X_arr, y_arr)
            log_callback(
                f"  [Candidate {candidate_idx + 1}] CV Fold {fold_idx + 1}/{n_splits} Score: {score:.4f}"
            )
        return score
    except SampleWeightError:
        raise
    except Exception as e:  # noqa: BLE001 - per-fold failures are collected for reporting, must not abort tuning
        if fold_errors is not None:
            fold_errors.append(str(e))
        if log_callback:
            n_splits = cv.get_n_splits(X_arr, y_arr)
            log_callback(
                f"  [Candidate {candidate_idx + 1}] CV Fold {fold_idx + 1}/{n_splits} Failed: {str(e)}"
            )
        return -float("inf")


def evaluate_search_candidates(
    candidates: list[dict[str, Any]],
    X_for_search: Any,
    y_for_search: Any,
    model_class: Any,
    cv: Any,
    metric: str,
    progress_callback: Callable[[int, int, float | None, dict | None], None] | None,
    log_callback: Callable[[str], None] | None,
    preprocessing: FoldPreprocessor | None = None,
    fold_errors: list[str] | None = None,
    seed_params_overlay: dict[str, Any] | None = None,
    *,
    model_calculator: BaseModelCalculator,
    sample_weight: Any = None,
) -> tuple[list[dict[str, Any]], float, dict[str, Any] | None]:
    """Evaluates every candidate via CV, emitting progress/log callbacks, and tracks the best.

    Returns the collected trials, the best score, and the best params (or ``None`` if all failed).
    """

    def score_candidate(
        candidate_idx: int, params: dict[str, Any]
    ) -> tuple[float, list[dict[str, Any]]]:
        """Keep per-fold logging and reject partial CV results for both search strategies."""
        evaluation_coverage: list[dict[str, Any]] = []
        fold_scores = []

        # Verified partitions already contain every index, independent of the frame.
        X_arr, y_arr = X_for_search, y_for_search
        if type(cv) is not FrozenSplit:
            X_arr = X_arr.to_numpy() if hasattr(X_arr, "to_numpy") else X_arr
            y_arr = y_arr.to_numpy() if hasattr(y_arr, "to_numpy") else y_arr

        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_arr, y_arr)):
            coverage: dict[str, Any] = {"input_rows": len(val_idx)}
            score = fit_and_score_candidate_fold(
                candidate_idx=candidate_idx,
                fold_idx=fold_idx,
                params=params,
                model_class=model_class,
                cv=cv,
                X_any=X_for_search,
                y_any=y_for_search,
                X_arr=X_arr,
                y_arr=y_arr,
                train_idx=train_idx,
                val_idx=val_idx,
                metric=metric,
                log_callback=log_callback,
                preprocessing=preprocessing,
                fold_errors=fold_errors,
                seed_params_overlay=seed_params_overlay,
                model_calculator=model_calculator,
                sample_weight=sample_weight,
                evaluation_coverage=coverage,
            )
            evaluation_coverage.append({"fold": fold_idx + 1, **coverage})
            fold_scores.append(score)

        return _complete_candidate_score(
            fold_scores, candidate_idx, log_callback
        ), evaluation_coverage

    total_candidates = len(candidates)
    trials: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_params = None

    for i, params in enumerate(candidates):
        if log_callback:
            log_callback(f"Evaluating Candidate {i + 1}/{total_candidates}: {params}")

        mean_score, coverage = score_candidate(i, params)

        if log_callback:
            log_callback(f"Candidate {i + 1} Mean Score: {mean_score:.4f}")

        if progress_callback:
            progress_callback(i + 1, total_candidates, mean_score, params)

        trials.append({"params": params, "score": mean_score, "evaluation_coverage": coverage})

        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    return trials, best_score, best_params


def run_grid_or_random_search(
    X_for_search: Any,
    y_for_search: Any,
    config: TuningConfig,
    model_class: Any,
    cv: Any,
    metric: str,
    progress_callback: Callable[[int, int, float | None, dict | None], None] | None,
    log_callback: Callable[[str], None] | None,
    preprocessing: FoldPreprocessor | None = None,
    *,
    model_calculator: BaseModelCalculator,
    sample_weight: Any = None,
) -> TuningResult:
    """Runs a custom grid/random search loop instead of sklearn's searchers.

    The custom loop exists so per-candidate and per-fold progress/log
    callbacks can be emitted during tuning.
    """
    if log_callback:
        log_callback(f"Starting {config.strategy} search with custom loop for detailed logging...")

    # 1. Generate Candidates
    candidates = generate_search_candidates(config)
    total_candidates = len(candidates)
    if log_callback:
        log_callback(f"Total candidates to evaluate: {total_candidates}")

    # 2. Iterate Candidates
    fold_errors: list[str] = []
    trials, best_score, best_params = evaluate_search_candidates(
        candidates,
        X_for_search,
        y_for_search,
        model_class,
        cv,
        metric,
        progress_callback,
        log_callback,
        preprocessing,
        fold_errors,
        seed_params(config),
        model_calculator=model_calculator,
        sample_weight=sample_weight,
    )

    if log_callback:
        log_callback(f"Tuning Completed. Best Score: {best_score:.4f}")
        log_callback(f"Best Params: {best_params}")

    if best_params is None:
        detail = ""
        if fold_errors:
            detail = f" First trial error: {fold_errors[0]}"
            if len(fold_errors) > 1:
                detail += f" ({len(fold_errors) - 1} more fold failures suppressed)"
        raise ValueError(
            "Hyperparameter tuning failed: All trials failed. "
            "This usually means the model failed to train with the provided hyperparameter combinations. "
            f"Please check your search space and data.{detail}"
        )

    return TuningResult(
        best_params=best_params,
        best_score=best_score,
        n_trials=total_candidates,
        trials=trials,
        scoring_metric=metric,
    )
