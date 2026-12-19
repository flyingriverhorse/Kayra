"""Bounded monitoring reads bound to actual prediction and source Delta commits."""

import importlib
import json
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any

from ...data.delta_io.delta import MAINTENANCE_OPERATIONS, history
from ...feature_store.monitoring import bind_observation_reader
from .monitoring_config import MonitorConfig

# Performance state while the configured label table does not exist yet.
AWAITING_LABELS = "awaiting_labels"


def observation_readers(
    config: MonitorConfig, artifact: Any, spec: Any
) -> tuple[Any, Any, tuple[str, ...]]:
    """Select readers and join keys for drift and performance before reading a window."""
    # The serving and Spark adapters import the snapshot helpers in this module.
    from .serving.serving_labels import serving_record_keys  # noqa: PLC0415
    from .serving.serving_observation import (  # noqa: PLC0415
        observation_keys,
        read_serving_observation,
    )
    from .spark.spark_monitoring_sources import (  # noqa: PLC0415
        read_spark_labels,
        read_spark_observation,
    )

    config.require_spark()
    reader = bind_observation_reader(read_spark_observation, config, artifact)
    keys = observation_keys(config, spec)
    if config.serving_endpoint:
        reader = partial(
            read_serving_observation,
            artifact=artifact,
            record_keys=serving_record_keys(config, spec),
        )
    return reader, read_spark_labels, keys


def observation_window(
    as_of: datetime,
    start: datetime | None,
    end: datetime | None,
) -> tuple[datetime, datetime]:
    """Use an explicit half-open scoring-commit window and UTC observation cutoff."""
    end = as_of if end is None else end
    start = end - timedelta(days=1) if start is None else start
    for value in (as_of, start, end):
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Monitoring cutoffs must be timezone-aware.")
    if not start < end <= as_of:
        raise ValueError("Monitoring requires window_start < window_end <= as_of.")
    return start.astimezone(UTC), end.astimezone(UTC)


def snapshot_at(spark: Any, table: str, as_of: datetime) -> int:
    """Pin the most recent commit available at the observation cutoff."""
    functions = importlib.import_module("pyspark.sql.functions")
    row = (
        history(spark, table)
        .where(functions.col("timestamp") <= functions.lit(as_of))
        .orderBy(functions.desc("version"))
        .select("version")
        .first()
    )
    if row is None:
        raise ValueError(f"No Delta snapshot is available at the monitoring cutoff: {table}.")
    return int(row["version"])


def read_snapshot(spark: Any, table: str, version: int) -> Any:
    """Never fall back to latest data if a pinned snapshot has expired."""
    return spark.read.format("delta").option("versionAsOf", version).table(table)


def receipt_index(rows: list[Any]) -> dict[str, dict]:
    """Require a unique scoring receipt for each run rather than guessing source versions."""
    receipts = {}
    for row in rows:
        receipt = _commit_receipt(row)
        if receipt is None:
            continue
        run_id = receipt["run_id"]
        if run_id in receipts:
            raise ValueError("Duplicate prediction receipts for one run_id.")
        receipts[run_id] = {
            "receipt": receipt,
            "commit_version": int(row["version"]),
            "committed_us": row.get("committed_us")
            if isinstance(row, dict)
            else row["committed_us"],
        }
    return receipts


def _commit_receipt(row: Any) -> dict | None:
    """Ignore maintenance metadata but reject unreceipted writes to prediction values."""
    values = row if isinstance(row, dict) else row.asDict()
    raw = values.get("userMetadata")
    try:
        receipt = json.loads(raw) if raw else None
    except (TypeError, json.JSONDecodeError):
        receipt = None
    if isinstance(receipt, dict) and receipt.get("run_id"):
        return receipt
    if values.get("operation") in MAINTENANCE_OPERATIONS | {"CREATE TABLE"}:
        return None
    raise ValueError("Prediction window contains an unreceipted data or schema change.")


def validate_receipt(
    receipt: dict,
    source_id: str,
    target_id: str,
    model_name: str,
    model_version: str,
) -> int:
    """Verify source-table incarnation, prediction target and concrete model identity."""
    expected = {
        "source_table_id": source_id,
        "target_table_id": target_id,
        "model_name": model_name,
        "model_version": model_version,
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("Prediction receipt source, target or model identity differs.")
    version = receipt.get("source_end_version", receipt.get("source_version"))
    if type(version) is not int or version < 0:
        raise ValueError("Prediction receipt has no valid pinned source version.")
    return version


def window_receipts(spark: Any, config: MonitorConfig, start: datetime, end: datetime) -> dict:
    """Bound history transfer and reject writes whose source provenance is unavailable."""
    functions = importlib.import_module("pyspark.sql.functions")
    rows = (
        history(spark, config.prediction_table)
        .where(
            (functions.col("timestamp") >= functions.lit(start))
            & (functions.col("timestamp") < functions.lit(end))
        )
        .select(
            "version",
            "userMetadata",
            "operation",
            functions.expr("unix_micros(timestamp)").alias("committed_us"),
        )
    )
    records = rows.orderBy("version").limit(config.max_batches + 1).collect()
    if len(records) > config.max_batches:
        raise ValueError("Monitoring window exceeds max_batches.")
    return receipt_index(records)


def prediction_columns(frame: Any, keys: tuple[str, ...], probabilities: int) -> tuple[str, ...]:
    """Select only raw saved model outputs, excluding unrelated business projections."""
    columns = (*keys, "run_id", "prediction", *(f"probability_{i}" for i in range(probabilities)))
    columns += tuple(
        name for name in ("scoring_status", "exclusion_reason") if name in frame.columns
    )
    return columns


def model_predictions(
    frame: Any, config: MonitorConfig, version: str, keys: tuple[str, ...], probabilities: int
) -> Any:
    """Normalize raw component outputs without confusing similarly named model-set branches."""
    functions = importlib.import_module("pyspark.sql.functions")
    if config.model_set_name is None:
        return frame.where(
            (functions.col("model_name") == config.model_name)
            & (functions.col("model_version") == version)
        )
    frame = frame.where(
        (functions.col("model_set_name") == config.model_set_name)
        & (functions.col("model_set_version") == config.model_set_version)
    )
    outputs = ["prediction", *(f"probability_{i}" for i in range(probabilities))]
    outputs.extend(
        name
        for name in ("scoring_status", "exclusion_reason")
        if f"{config.model_set_branch}__{name}" in frame.columns
    )
    return frame.select(
        *keys,
        "run_id",
        *(functions.col(f"{config.model_set_branch}__{name}").alias(name) for name in outputs),
    )


def prediction_source_version(
    receipt: dict, config: MonitorConfig, version: str, source_id: str, target_id: str
) -> int:
    """Verify either ordinary output identity or its explicitly selected parent release."""
    if config.model_set_name is None:
        return validate_receipt(receipt, source_id, target_id, config.model_name, version)
    normalized = receipt | {
        "model_name": receipt.get("model_set_name"),
        "model_version": receipt.get("model_set_version"),
    }
    return validate_receipt(
        normalized, source_id, target_id, config.model_set_name, str(config.model_set_version)
    )
