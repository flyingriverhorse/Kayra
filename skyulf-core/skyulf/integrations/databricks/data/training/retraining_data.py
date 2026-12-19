"""Assess bounded eligible training changes before requesting an on-drift fit."""

import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from numbers import Integral, Real
from typing import Any

import pandas as pd

from ...observability.monitoring.monitoring_config import MonitorConfig
from ...training.fitting.candidate import (
    TrainingSpec,
    restore_training_steps,
    validate_pre_split_step,
)
from ...training.fitting.pre_split import FIXED_TYPES


def _number(value: Any) -> str:
    """Normalize equivalent integer and floating values without rounding to machine floats."""
    number = Decimal(str(value))
    if not number.is_finite():
        return str(number)
    numerator, denominator = number.as_integer_ratio()
    return f"{numerator}/{denominator}"


def scalar_identity(value: Any) -> tuple[str, Any]:
    """Encode supported scalar feature values without unstable object representations."""
    if pd.isna(value):
        return "null", None
    if isinstance(value, bool):
        return "bool", value
    if isinstance(value, (Integral, Real, Decimal)):
        return "number", _number(value)
    if isinstance(value, datetime):
        stamp = value.astimezone(UTC) if value.tzinfo is not None else value
        return "datetime", stamp.isoformat()
    if isinstance(value, date):
        return "date", value.isoformat()
    if isinstance(value, bytes):
        return "bytes", value.hex()
    if isinstance(value, str):
        return "str", value
    raise ValueError(f"Unsupported training freshness value type: {type(value).__name__}.")


def row_identity_counts(frame: pd.DataFrame, columns: list[str]) -> Counter[str]:
    """Hash feature-target multisets, preserving duplicates but ignoring order and dtype widening."""
    counts: Counter[str] = Counter()
    for row in frame.loc[:, columns].itertuples(index=False, name=None):
        payload = json.dumps([scalar_identity(value) for value in row], separators=(",", ":"))
        counts[hashlib.sha256(payload.encode()).hexdigest()] += 1
    return counts


def validate_compatible_specs(saved: TrainingSpec, current: TrainingSpec) -> None:
    """Prevent automatic comparisons across unrelated training source contracts."""
    fields = (
        "table",
        "training_label_table",
        "training_label_table_id",
        "record_key_columns",
        "input_columns",
        "target_column",
        "split_strategy",
        "event_column",
        "group_column",
        "event_time_parsing",
        "result_available_at_column",
        "result_time_parsing",
        "drop_missing_labels",
    )
    if any(getattr(saved, field) != getattr(current, field) for field in fields):
        raise ValueError(
            "On-drift training source and split contract differ from the active model."
        )


def comparison_spec(spec: TrainingSpec) -> TrainingSpec:
    """Keep historical label alternatives without requiring a viable model-fit population."""
    steps = deepcopy(list(spec.pre_split_steps))
    for step in steps:
        if step["transformer"] == "Deduplicate":
            subset = step["params"]["subset"]
            step["params"]["subset"] = list(dict.fromkeys([*subset, spec.target_column]))
    steps.append(
        {
            "name": "freshness_available_target",
            "transformer": "DropMissingRows",
            "params": {"subset": [spec.target_column]},
        }
    )
    return replace(
        spec,
        pre_split_steps=tuple(steps),
        weight_column=None,
        holdout_key_sha256=None,
        survivor_key_sha256=None,
        training_evidence_sha256=None,
    )


def filter_weight_columns(saved: TrainingSpec, current: TrainingSpec) -> set[str]:
    """Find declared source weights read by the original eligibility recipe."""
    weights = {
        column.casefold()
        for spec in (saved, current)
        for column in (*spec.reserved_weight_columns, spec.weight_column)
        if column is not None
    }
    return {
        column
        for index, step in enumerate(saved.pre_split_steps, 1)
        if step["transformer"] not in FIXED_TYPES
        for column in validate_pre_split_step(step, index, saved.target_column, ())
        if column.casefold() in weights
    }


def restore_retraining_spec(spec: TrainingSpec, source: str | None) -> TrainingSpec:
    """Isolate mutable steps before running builders, then revalidate against their registry."""
    steps = deepcopy(spec.pre_split_steps)
    restore_training_steps(source)
    return replace(spec, pre_split_steps=steps)


def assess_training_data(spark: Any, monitor: MonitorConfig, workflow: dict, now: datetime) -> dict:
    """Compare actual eligible fit values to the active model without fitting or writing.

    Random splitting treats the previous train and holdout union as already seen:
    shuffling old rows cannot justify retraining. Temporal splitting instead permits
    former holdout rows to enter training when the configured time boundary advances.
    Null and unavailable targets follow the existing training eligibility policy;
    invalid training inputs fail rather than silently changing that policy.
    """
    from .spark_retraining_data import assess_spark_training_data  # noqa: PLC0415

    monitor.require_spark()
    return assess_spark_training_data(spark, monitor, workflow, now)
