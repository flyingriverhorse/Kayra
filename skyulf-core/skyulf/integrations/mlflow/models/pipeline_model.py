"""Optional MLflow pyfunc adapter for fitted pandas/Polars pipeline artifacts.

The artifact is for whole-frame pandas/Polars batches. A pyfunc model here does not
certify row-local HTTP serving or Spark partition safety.
"""

import tempfile
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import mlflow  # ty: ignore[unresolved-import]
import pandas as pd

from skyulf.integrations.mlflow.shared._client import make_tracking_client
from skyulf.integrations.mlflow.shared._model_metadata import (
    column_schema,
    normalized_dtype,
    scrub_local_artifact_uri,
    signature_inputs,
)

from ....inference.fitted_pipeline import (
    FittedPipelineArtifact,
    FittedPipelineManifest,
    load_pipeline,
)
from ....inference.model_set import ModelSetArtifact
from ....inference.pipeline_scoring import (
    score_pipeline,
    scoring_output_schema,
)
from ...databricks.feature_store.online_policy import (
    ONLINE_FEATURES_KEY,
    OnlineFeaturePolicy,
    saved_online_policy,
    validate_online_features,
)
from ..shared._nullable_transport import (
    TRANSPORT_KEY,
    decode_frame,
    encode_frame,
    restore_nullable_dtypes,
    transport_spec,
    validated_transport,
)
from ..shared._nullable_transport import (  # noqa: F401 - public compatibility re-export
    prepare_pyfunc_input as prepare_pyfunc_input,
)
from ..spark._spark_environment import pyfunc_environment
from ..spark._spark_output import (
    nullable_outputs,
    prepare_spark_output,
    require_spark_output,
    score_prediction_batches,
    spark_output_params,
)
from ..spark.spark_model import (
    SAFETY_KEY,
    SOURCE_KEY,
    artifact_inputs,
    artifact_outputs,
    optional_partition_certificate,
    validate_worker_certificate,
)


class _ArtifactPythonModel[T: FittedPipelineArtifact | ModelSetArtifact](mlflow.pyfunc.PythonModel):
    """Validate saved policy and transport consistently for local and Spark pyfunc calls."""

    def __init__(
        self,
        input_transport: dict[str, Any] | None = None,
        safety_certificate: dict[str, Any] | None = None,
        source_sha256: str | None = None,
        online_policy: OnlineFeaturePolicy | None = None,
    ) -> None:
        """Start unloaded until MLflow provides the saved artifact path."""
        self._artifact: T | None = None
        self._input_transport = deepcopy(input_transport)
        self._safety_certificate = deepcopy(safety_certificate)
        self._source_sha256 = source_sha256
        self._online_policy = None if online_policy is None else online_policy.to_dict()

    def __getstate__(self) -> dict[str, Any]:
        """Reload saved project classes through context in each fresh process."""
        return {**self.__dict__, "_artifact": None}

    def _loaded(self) -> T:
        """Require load_context before accessing fitted data."""
        if self._artifact is None:
            raise RuntimeError(f"{type(self).__name__}.load_context() was not called.")
        return self._artifact

    def _validate_loaded(self, artifact: T, context: Any) -> None:
        """Validate transport, online policy and any worker certificate before prediction."""
        self._artifact = artifact
        self.input_transport()
        saved_online_policy(
            getattr(self, "_online_policy", None),
            dict(artifact_inputs(artifact)),
            getattr(context, "model_config", None),
        )
        validate_worker_certificate(
            artifact,
            getattr(self, "_safety_certificate", None),
            getattr(self, "_source_sha256", None),
        )

    def input_transport(self) -> dict[str, Any] | None:
        """Return a detached transport contract checked against the loaded artifact."""
        return validated_transport(
            getattr(self, "_input_transport", None), artifact_inputs(self._loaded())
        )

    def _predict(
        self,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None,
        score: Callable[[pd.DataFrame, T], pd.DataFrame],
    ) -> pd.DataFrame:
        """Decode named inputs once, score certified chunks and encode nullable results."""
        artifact = self._loaded()
        if not isinstance(model_input, pd.DataFrame):
            kind = "model set" if isinstance(artifact, ModelSetArtifact) else "local"
            raise TypeError(f"Skyulf {kind} pyfunc requires a pandas DataFrame.")
        inputs = artifact_inputs(artifact)
        policy = saved_online_policy(getattr(self, "_online_policy", None), dict(inputs))
        validate_online_features(model_input, policy)
        spark_output = require_spark_output(params, getattr(self, "_safety_certificate", None))
        model_input = decode_frame(model_input, self.input_transport())
        if (
            not isinstance(artifact, FittedPipelineArtifact)
            or artifact.manifest.fitted_engine == "pandas"
        ):
            model_input = restore_nullable_dtypes(model_input, inputs)
        result = score_prediction_batches(
            model_input, lambda chunk: score(chunk, artifact), params, spark_output
        )
        return prepare_spark_output(
            result,
            artifact_outputs(artifact),
            spark_output,
            nullable=nullable_outputs(artifact),
            record_key_columns=(
                artifact.manifest.record_key_columns
                if isinstance(artifact, ModelSetArtifact)
                else ()
            ),
        )


class SkyulfPipelinePythonModel(_ArtifactPythonModel[FittedPipelineArtifact]):
    """Load one fitted pandas/Polars pipeline and retain its recorded execution engine."""

    def load_context(self, context: Any) -> None:
        """Validate the trusted pipeline artifact before the first prediction."""
        try:
            artifact_path = context.artifacts["local_pipeline"]
        except (AttributeError, KeyError) as exc:
            raise ValueError("MLflow model is missing the local pipeline artifact.") from exc
        self._validate_loaded(load_pipeline(artifact_path), context)

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Apply the saved fit engine to MLflow's named pandas input columns."""
        return self._predict(model_input, params, score_pipeline)


def log_pipeline_model(
    local_artifact_path: str | Path,
    *,
    run_id: str,
    artifact_path: str,
    tracking_uri: str | None = None,
) -> str:
    """Log a fitted pandas/Polars pipeline under one explicit MLflow run and artifact path."""
    validate_model_destination(run_id, artifact_path, tracking_uri)
    local_path = Path(local_artifact_path).resolve()
    artifact = load_pipeline(local_path)
    client = make_tracking_client(tracking_uri)
    client.get_run(run_id)
    with tempfile.TemporaryDirectory(prefix="skyulf-local-mlflow-") as directory:
        model_path = Path(directory) / "model"
        mlflow.pyfunc.save_model(
            path=str(model_path),
            mlflow_model=mlflow.models.Model(run_id=run_id, artifact_path=artifact_path),
            **pipeline_model_save_options(artifact, local_path, Path(directory)),
        )
        scrub_local_artifact_uri(model_path, "local_pipeline")
        client.log_artifacts(run_id, str(model_path), artifact_path=artifact_path)
    return f"runs:/{run_id}/{artifact_path}"


def pipeline_model_save_options(
    artifact: FittedPipelineArtifact,
    local_path: Path,
    directory: Path,
    *,
    online_policy: OnlineFeaturePolicy | None = None,
) -> dict[str, Any]:
    """Share the exact fitted pyfunc, schema and worker evidence across loggers."""
    transport = transport_spec(artifact_inputs(artifact))
    certificate = optional_partition_certificate(artifact)
    options, source_sha256 = pyfunc_environment(
        directory, pip_requirements(artifact), spark_certified=bool(certificate)
    )
    return {
        **options,
        **(
            {"model_config": {ONLINE_FEATURES_KEY: online_policy.to_dict()}}
            if online_policy
            else {}
        ),
        "python_model": SkyulfPipelinePythonModel(
            transport, certificate, source_sha256, online_policy
        ),
        "artifacts": {"local_pipeline": str(local_path)},
        "signature": _signature(artifact, spark_certified=certificate is not None),
        "input_example": _input_example(artifact),
        "metadata": {
            **({ONLINE_FEATURES_KEY: online_policy.to_dict()} if online_policy else {}),
            "skyulf_artifact_kind": "local_pipeline",
            "skyulf_fitted_engine": artifact.manifest.fitted_engine,
            "skyulf_execution_scope": "whole_frame_local",
            "local_pipeline_digest": artifact.manifest.pipeline_sha256,
            **({TRANSPORT_KEY: transport} if transport else {}),
            **({SAFETY_KEY: certificate, SOURCE_KEY: source_sha256} if certificate else {}),
        },
    }


def _signature(artifact: FittedPipelineArtifact, *, spark_certified: bool = False) -> Any:
    """Declare ordered raw inputs and prediction/probability output columns."""
    from mlflow.models import (  # noqa: PLC0415 - optional dependency boundary  # ty: ignore[unresolved-import]
        ModelSignature,
    )

    inputs = column_schema(signature_inputs(artifact_inputs(artifact)))
    outputs = column_schema(
        (column.name, column.dtype) for column in scoring_output_schema(artifact)
    )
    options = {"params": spark_output_params()} if spark_certified else {}
    return ModelSignature(inputs=inputs, outputs=outputs, **options)


def _input_example(artifact: FittedPipelineArtifact) -> pd.DataFrame:
    """Build a synthetic typed row without retaining training data."""
    values: dict[str, pd.Series] = {}
    for name, dtype in artifact_inputs(artifact):
        normalized = normalized_dtype(dtype)
        if normalized == "string":
            values[name] = pd.Series(["example"], dtype="object")
        elif normalized == "bool":
            values[name] = pd.Series([False], dtype="bool")
        elif normalized.startswith(("int", "uint")):
            values[name] = pd.Series([0], dtype=normalized)
        elif normalized.startswith("float"):
            values[name] = pd.Series([0.0], dtype=normalized)
        else:
            raise ValueError(f"Unsupported MLflow local input dtype: {dtype}.")
    transport = transport_spec(artifact_inputs(artifact))
    return encode_frame(pd.DataFrame(values), transport)


def pip_requirements(artifact: FittedPipelineArtifact) -> list[str]:
    """Pin the fitted runtime and optional MLflow flavor for reproducible loading."""
    return _manifest_requirements(artifact.manifest)


def _manifest_requirements(manifest: FittedPipelineManifest) -> list[str]:
    """Build ordered environment pins from the validated component metadata alone."""
    return list(
        dict.fromkeys(
            [
                *manifest.project_requirements,
                *(f"{name}=={value}" for name, value in manifest.requirements if name != "python"),
                f"mlflow=={mlflow.__version__}",
            ]
        )
    )


def validate_model_destination(run_id: str, artifact_path: str, tracking_uri: str | None) -> None:
    """Validate the explicit run and upload destination before reading the artifact."""
    if type(run_id) is not str or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")
    if type(artifact_path) is not str or not artifact_path.strip():
        raise ValueError("artifact_path must be a non-empty string.")
    if any(marker in artifact_path for marker in ("#", "?")):
        raise ValueError("artifact_path cannot contain URI delimiters.")
    if tracking_uri is not None and (type(tracking_uri) is not str or not tracking_uri.strip()):
        raise ValueError("tracking_uri must be a non-empty string or None.")
