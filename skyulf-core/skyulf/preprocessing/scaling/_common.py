"""Shared numeric-column selection and Decimal conversion for scaling nodes.

Automatic selection includes pandas Decimal object columns and Polars Decimal
dtypes. Selected Decimal values use float64 for scaling; source frames and
unselected columns keep their original values. Refit older artifacts to include
Decimal columns that their automatic selection previously omitted.
"""

from collections.abc import Callable
from decimal import Decimal
from math import isfinite
from numbers import Real
from typing import Any

import numpy as np
import polars as pl

from ...core.capabilities import ExecutionCapability
from ...core.schema import SkyulfSchema
from ...utils import detect_numeric_columns, resolve_columns, user_picked_no_columns
from .._helpers import decimal_columns_to_float, promote_configured_columns_to_float64
from ..base import BaseCalculator
from ..dispatcher import FitFunction, fit_dual_engine


class _ScalerCalculator(BaseCalculator):
    """Predict float promotion unless every configured scaling operation is off."""

    _scale_flags: tuple[str, ...] = ()

    def infer_output_schema(
        self, input_schema: SkyulfSchema, config: dict[str, Any]
    ) -> SkyulfSchema:
        """Leave disabled centering and scaling as a schema-preserving no-op."""
        if self._scale_flags and not any(config.get(flag, True) for flag in self._scale_flags):
            return input_schema
        return promote_configured_columns_to_float64(input_schema, config)


def local_scaler_capability(
    state: dict, engine: str, validate: Callable[[dict], dict]
) -> ExecutionCapability | None:
    """Check saved state only on engines supported by the local scaler hook."""
    if engine not in ("pandas", "polars"):
        return None
    validate(state)
    return ExecutionCapability(engine, "apply", "local", "preserve", "row")


def divide_polars_column(X: Any, column: pl.Expr | pl.Series, scale: Any) -> Any:
    """Keep native bulk division and promotion identical across eager and lazy batches."""
    denominator = scale if scale != 0 else 1.0
    divided = column / denominator
    if isinstance(column, pl.Series):
        return divided
    dtype = X.lazy().select(column).collect_schema().dtypes()[0]
    if not (dtype in (pl.Float32, pl.Float64) or (dtype.is_integer() and dtype != pl.Int128)):
        return divided
    output_dtype = X.lazy().select(divided).collect_schema().dtypes()[0]
    if output_dtype not in (pl.Float32, pl.Float64):
        return divided
    denominator = denominator.item() if isinstance(denominator, np.generic) else denominator
    return column.cast(output_dtype).map_batches(
        lambda values: values / denominator, return_dtype=output_dtype, is_elementwise=True
    )


def validate_scaler_vector(value: Any, size: int, *, nonnegative: bool = False) -> None:
    """Inspect saved numeric arrays, retaining NaN statistics from all-null columns."""
    if type(value) is not list or len(value) != size:
        raise ValueError("Fitted scaler arrays must match the fitted columns.")
    for item in value:
        if not isinstance(item, Real) or isinstance(item, bool):
            raise ValueError("Fitted scaler arrays must contain real numbers.")
        if item in (float("inf"), float("-inf")) or (nonnegative and item < 0):
            raise ValueError("Fitted scaler arrays contain invalid statistics.")


def validate_scaling_range(value: Any, name: str) -> tuple[Any, Any]:
    """Normalize two finite bounds and validate the scaler's interval contract."""
    try:
        bounds = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must contain exactly two finite numbers.") from exc
    if len(bounds) != 2:
        raise ValueError(f"{name} must contain exactly two finite numbers.")
    if not all(_finite_bound(bound) for bound in bounds):
        raise ValueError(f"{name} must contain exactly two finite numbers.")
    lower, upper = bounds
    if name == "feature_range" and lower >= upper:
        raise ValueError("feature_range minimum must be less than maximum.")
    if name == "quantile_range" and not 0 <= lower <= upper <= 100:
        raise ValueError("quantile_range must satisfy 0 <= minimum <= maximum <= 100.")
    return lower, upper


def _finite_bound(value: Any) -> bool:
    """Accept real numeric endpoints without coercing booleans or nulls."""
    return isinstance(value, (Real, Decimal)) and not isinstance(value, bool) and isfinite(value)


def fit_scaler(
    X: Any,
    config: dict[str, Any],
    fit_local: Callable[[Any, list[str], dict[str, Any]], dict[str, Any]],
    *,
    fit_spark: FitFunction | None = None,
) -> dict[str, Any]:
    """Fit selected numeric columns locally or delegate a native Spark fit."""
    if user_picked_no_columns(config):
        return {}

    def _fit_polars(frame: Any, _y: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Select columns in their requested order without converting the frame."""
        cols = resolve_columns(frame, params, detect_numeric_columns)
        return fit_local(frame.select(cols), cols, params) if cols else {}

    def _fit_pandas(frame: Any, _y: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Convert decimal columns only in the selected pandas subset."""
        cols = resolve_columns(frame, params, detect_numeric_columns)
        if not cols:
            return {}
        return fit_local(decimal_columns_to_float(frame[cols], cols), cols, params)

    implementations: dict[str, FitFunction] = {"polars": _fit_polars, "pandas": _fit_pandas}
    if fit_spark is not None:
        implementations["spark"] = fit_spark
    return fit_dual_engine(X, config, implementations)
