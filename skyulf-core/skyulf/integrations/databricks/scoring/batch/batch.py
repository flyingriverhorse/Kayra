"""Explicit scheduled batch execution through the existing Spark predictor."""

import importlib
from importlib.metadata import version
from typing import Any

from skyulf.integrations.databricks.shared._batch_manifest import batch_manifest

from .....core.execution import ExecutionOptions, FrameSpec
from .....inference.bundle import InferenceBundle, validate_bundle_contract
from .....inference.spark import predict_spark
from ...data.admission import PublishAdmission, validate_admission
from ...data.delta_io.delta import history, publish_replace_period, table_identity
from ...shared._contracts import PREDICTION_METADATA_COLUMNS, BatchResult, BatchSpec, table_name
from ..shared.prediction_output import align_prediction_output, stamp_identity

__all__ = ["BatchResult", "BatchSpec", "run_batch"]


def run_batch(
    spark: Any,
    spec: BatchSpec,
    *,
    source: str,
    bundle: InferenceBundle,
    options: ExecutionOptions,
    admission: PublishAdmission | None = None,
) -> BatchResult:
    """Score a pinned Delta snapshot and commit a period under explicit admission.

    Source is a Delta table name, not an arbitrary mutable DataFrame. Its recorded
    commit must precede ``as_of``. This proves snapshot availability, not temporal
    correctness of upstream feature joins. The caller binds a concrete registry
    version to ``model_digest`` when constructing the spec. Both existing Spark
    inference modes are supported. Tables and Spark sessions remain caller-owned.
    Output stays distributed when serverless rejects persistence; classic Spark
    caches it through receipt validation and then releases the cached frame.
    """
    admission = _validate_batch_request(spark, spec, source, bundle, options, admission)
    source_id = table_identity(spark, source)
    if source_id == table_identity(spark, spec.output_table):
        raise ValueError("Batch source and output table must be different.")
    functions = importlib.import_module("pyspark.sql.functions")
    committed_us = snapshot_commit_time(spark, source, spec, functions)
    frame = spark.read.format("delta").option("versionAsOf", spec.source_version).table(source)
    if table_identity(spark, source) != source_id:
        raise ValueError("Source table was replaced while pinning the snapshot.")
    selected, input_count = _select_batch_period(frame, spec, bundle, functions)
    predictions = predict_spark(
        selected,
        bundle,
        frame_spec=FrameSpec(record_key_columns=spec.record_key_columns),
        options=options,
        mode=spec.mode,
    )
    output = join_prediction_period(
        predictions, selected, spec.record_key_columns, spec.period_column
    )
    output = _complete_batch_output(spark, output, spec, functions)
    output, persisted = _persist_batch_output(output)
    try:
        output_count = output.count()
        if input_count != output_count:
            raise ValueError("Prediction changed source row membership.")
        manifest = batch_manifest(spec, source_id, source, committed_us, input_count, output_count)
        return publish_period(spark, output, spec, manifest, admission)
    finally:
        if persisted:
            output.unpersist()


def snapshot_commit_time(spark: Any, source: str, spec: BatchSpec, functions: Any) -> int:
    """Require the pinned Delta commit to have been available at the requested instant."""
    snapshot = (
        history(spark, source)
        .where(functions.col("version") == spec.source_version)
        .select(functions.unix_micros("timestamp").alias("committed_us"))
        .first()
    )
    if snapshot is None or snapshot.committed_us > int(spec.as_of_utc.timestamp() * 1_000_000):
        raise ValueError("Source snapshot was not available at as_of or its history expired.")
    return snapshot.committed_us


def join_prediction_period(
    predictions: Any, selected: Any, keys: tuple[str, ...], period: str | None
) -> Any:
    """Restore event time by source key when the target carries a period."""
    if period is None:
        return predictions
    return predictions.join(selected.select(*keys, period), on=list(keys), how="inner")


def publish_period(
    spark: Any, output: Any, spec: BatchSpec, manifest: dict[str, Any], admission: PublishAdmission
) -> BatchResult:
    """Report counts from the committed receipt, including on replay."""
    committed_version, recorded, replayed = publish_replace_period(
        spark, output, spec, manifest=manifest, admission=admission
    )
    return BatchResult(
        spec,
        recorded["input_count"],
        recorded["output_count"],
        committed_version,
        recorded,
        replayed,
    )


def _validate_batch_request(
    spark: Any,
    spec: BatchSpec,
    source: str,
    bundle: InferenceBundle,
    options: ExecutionOptions,
    admission: PublishAdmission | None,
) -> PublishAdmission:
    """Validate execution, admission and artifact identity before reading tables."""
    if not isinstance(options, ExecutionOptions) or options.engine != "spark":
        raise ValueError("run_batch requires ExecutionOptions(engine='spark').")
    if not isinstance(spec, BatchSpec):
        raise TypeError("spec must be BatchSpec.")
    if spec.mode == "local_pipeline":
        raise ValueError("run_batch requires a Spark inference mode.")
    admission = validate_admission(spark, admission)
    table_name(source)
    validate_bundle_contract(bundle, options)
    if bundle.semantic_digest != spec.model_digest:
        raise ValueError("Bundle digest differs from the selected model identity.")
    runtime_version = version("skyulf-core")
    if spec.code_version != runtime_version:
        raise ValueError("code_version differs from the installed skyulf-core runtime.")
    if bundle.input_stage != "raw":
        raise ValueError("Spark batch inference requires a raw bundle.")
    return admission


def _select_batch_period(
    frame: Any, spec: BatchSpec, bundle: InferenceBundle, functions: Any
) -> tuple[Any, int]:
    """Select the bounded period and validate row count and output names."""
    period = frame[spec.period_column]
    if frame.schema[spec.period_column].dataType.typeName() != "timestamp":
        raise ValueError("period_column requires Spark timestamp, not a string/date/timestamp_ntz.")
    if frame.where(period.isNull()).limit(1).count():
        raise ValueError("Source period_column contains null timestamps.")
    selected = frame.where(
        (period >= functions.lit(spec.period_start_utc))
        & (period < functions.lit(spec.period_end_utc))
    )
    input_count = selected.count()
    if not input_count and not spec.allow_empty:
        raise ValueError("Empty period replacement requires allow_empty=True.")
    output_names = {column.name.lower() for column in bundle.manifest.output_schema}
    if spec.period_column.lower() in output_names:
        raise ValueError("period_column collides with a model output column.")
    if output_names.intersection(PREDICTION_METADATA_COLUMNS):
        raise ValueError("Model output column collides with prediction metadata.")
    return selected, input_count


def _persist_batch_output(output: Any) -> tuple[Any, bool]:
    """Persist classic Spark output while accepting only the serverless limitation."""
    persisted = False
    try:
        output = output.persist()
    except Exception as exc:  # noqa: BLE001 - Spark Connect wraps structured runtime errors
        condition = getattr(exc, "getCondition", None)
        if not callable(condition):
            condition = getattr(exc, "getErrorClass", None)
        if not callable(condition) or condition() != "NOT_SUPPORTED_WITH_SERVERLESS":
            raise
    else:
        persisted = True
    return output, persisted


def _complete_batch_output(spark: Any, output: Any, spec: BatchSpec, functions: Any) -> Any:
    """Attach concrete model metadata and check the precreated Delta schema."""
    output = stamp_identity(output, functions, spec.run_id, spec.model_name, spec.model_version)
    return align_prediction_output(
        output,
        spark.table(spec.output_table),
        error="Output schema must match the precreated Delta target exactly.",
    )
