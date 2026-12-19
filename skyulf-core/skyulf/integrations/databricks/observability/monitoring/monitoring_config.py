"""Explicit, bounded enrollment contracts for shared model monitoring."""

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import Any, Self

from skyulf.profiling._drift_settings import (
    MAX_MONITOR_BATCHES,
    MAX_MONITOR_BYTES,
    MAX_MONITOR_ROWS,
    merge_drift_settings,
)

from ...shared._contracts import column_name, table_name
from ...shared.json_contracts import finite_json_digest
from .missing_markers import split_missing_markers
from .performance.performance_policy import validate_performance_policy


def qualified_name(value: str) -> str:
    """Require a concrete Unity Catalog object rather than a session default."""
    table_name(value)
    if len(value.split(".")) != 3:
        raise ValueError("Monitoring objects require catalog.schema.name.")
    return value


def store_namespace(catalog: str, schema: str) -> str:
    """Validate central object identifiers independently of source catalogs."""
    column_name(catalog)
    column_name(schema)
    return f"{catalog}.{schema}"


def validate_monitor_scope(environment: str, project: str) -> None:
    """Require the same unambiguous routing keys for inventory reads and enrollments."""
    for value in (environment, project):
        if type(value) is not str or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
            raise ValueError("Monitoring environment/project must be bounded identifiers.")


def json_digest(value: Any) -> str:
    """Fingerprint finite configuration and evidence without process-specific values."""
    return finite_json_digest(value)


@dataclass(frozen=True, slots=True, kw_only=True)
class MonitorConfig:
    """Enroll a model with independent source, result and registry locations.

    Spark keeps observation rows distributed and bounds prediction history with
    ``max_batches``. The local engine marker and driver budgets are retained only
    for interpreting historical inventory payloads without changing their digests.
    """

    environment: str
    project: str
    model_name: str
    source_table: str
    prediction_table: str
    model_version: str | None = None
    model_alias: str | None = None
    label_table: str | None = None
    result_available_at_column: str | None = None
    expected_interval_hours: float = 24.0
    max_rows: int = 10000
    max_bytes: int = 67108864
    max_batches: int = 100
    enabled: bool = True
    thresholds: dict[str, Any] | None = None
    model_set_name: str | None = None
    model_set_version: str | None = None
    model_set_branch: str | None = None
    performance_policy: dict[str, Any] | None = None
    execution_engine: str = "local"
    reference_namespace: str | None = None
    serving_endpoint: str | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous or unbounded work before registry and Spark access."""
        validate_monitor_scope(self.environment, self.project)
        for value in (self.model_name, self.source_table, self.prediction_table):
            qualified_name(value)
        _validate_selection(self.model_version, self.model_alias)
        _validate_label_source(self.label_table, self.result_available_at_column)
        _validate_thresholds(self.thresholds)
        _apply_budget_overrides(self)
        _validate_budgets(self)
        # Validate the SDK history limit before applying the project override.
        if self.thresholds and "monitor_max_batches" in self.thresholds:
            object.__setattr__(self, "max_batches", self.thresholds["monitor_max_batches"])
        _validate_model_set(self)
        _validate_performance_enrollment(self)
        _validate_execution(self)
        _validate_serving(self)
        if type(self.enabled) is not bool:
            raise ValueError("Monitoring enabled must be a boolean.")

    def require_spark(self) -> None:
        """Prevent legacy inventory entries from silently changing execution or identity."""
        if self.execution_engine != "spark":
            raise ValueError(
                f"Local monitoring was removed for {self.model_name}. "
                "Please re-enroll with Spark (execution_engine='spark') and an explicit "
                "reference_namespace, then prepare the training reference."
            )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Self:
        """Reject unknown fields instead of quietly dropping misspelled policy."""
        if type(value) is not dict or set(value) - {field.name for field in fields(cls)}:
            raise ValueError("Unknown monitoring configuration fields.")
        return cls(**value)

    @property
    def monitor_id(self) -> str:
        """Retain history across version upgrades without colliding across namespaces."""
        identity: list[str | None] = [self.environment, self.project, self.model_name.lower()]
        if self.serving_endpoint is not None:
            identity += [
                self.serving_endpoint,
                self.model_version,
                self.model_set_name,
                self.model_set_version,
                self.model_set_branch,
            ]
        return json_digest(identity)

    def payload(self) -> dict[str, Any]:
        """Return the complete enrollment policy for report identity and audit."""
        payload = asdict(self)
        if self.performance_policy is None:
            payload.pop("performance_policy")
        if self.execution_engine == "local":
            payload.pop("execution_engine")
        if self.reference_namespace is None:
            payload.pop("reference_namespace")
        if self.serving_endpoint is None:
            payload.pop("serving_endpoint")
        return payload


def observation_references(
    namespace: str, configs: list[MonitorConfig], start: datetime, end: datetime
) -> dict[str, Any]:
    """Bind reporting and retraining to the exact observation windows in component order."""
    references = [
        {
            "status": "ready",
            "namespace": namespace,
            "monitor_id": config.monitor_id,
            "config_digest": json_digest(config.payload()),
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
        }
        for config in configs
    ]
    return (
        references[0] if len(references) == 1 else {"status": "ready", "observations": references}
    )


def _validate_serving(config: MonitorConfig) -> None:
    """Require immutable attribution and native payload storage for online observations."""
    endpoint = config.serving_endpoint
    if endpoint is None:
        return
    if type(endpoint) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", endpoint):
        raise ValueError("serving_endpoint must be a valid endpoint name.")
    if config.execution_engine != "spark":
        raise ValueError("Serving monitoring requires Spark execution.")
    if config.model_version is None:
        raise ValueError("Serving monitoring requires a concrete model version.")
    if config.source_table != config.prediction_table:
        raise ValueError("Serving source and predictions must use the same inference table.")


def _validate_execution(config: MonitorConfig) -> None:
    """Require explicit distributed reference ownership."""
    if config.execution_engine not in {"local", "spark"}:
        raise ValueError("monitoring execution_engine must be local or spark.")
    if config.execution_engine == "spark" and config.reference_namespace is None:
        raise ValueError("Spark monitoring requires reference_namespace.")
    if config.reference_namespace is not None:
        qualified_name(f"{config.reference_namespace}.monitoring_references")


def _validate_selection(version: str | None, alias: str | None) -> None:
    """Permit exactly one pinned version or explicit alias resolved at observation time."""
    if (version is None) == (alias is None):
        raise ValueError("Set exactly one of model_version and model_alias.")
    if version is not None and (
        type(version) is not str or not re.fullmatch(r"[1-9][0-9]*", version)
    ):
        raise ValueError("model_version must be a concrete positive version string.")
    if alias is not None and (
        type(alias) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", alias)
    ):
        raise ValueError("model_alias must be a bounded registry alias.")


def _validate_label_source(table: str | None, available: str | None) -> None:
    """Labels require an explicit availability column; observation time is never fabricated."""
    if (table is None) != (available is None):
        raise ValueError("label_table and result_available_at_column must be configured together.")
    if table is not None and available is not None:
        qualified_name(table)
        column_name(available)


def _validate_budgets(config: MonitorConfig) -> None:
    """Validate legacy budget metadata and bound Spark history replay."""
    for name, maximum in (
        ("max_rows", MAX_MONITOR_ROWS),
        ("max_bytes", MAX_MONITOR_BYTES),
        ("max_batches", MAX_MONITOR_BATCHES),
    ):
        value = getattr(config, name)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be a positive integer at most {maximum}.")
    interval = config.expected_interval_hours
    if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("expected_interval_hours must be finite and positive.")


def _validate_thresholds(value: dict[str, Any] | None) -> None:
    """Accept only Core drift thresholds with finite positive values, plus valid markers."""
    merge_drift_settings(split_missing_markers(value)[0])


def _apply_budget_overrides(config: MonitorConfig) -> None:
    """Reconstruct legacy driver budgets for saved inventory digest checks only."""
    if config.execution_engine != "local":
        return
    for key in ("max_rows", "max_bytes"):
        value = (config.thresholds or {}).get(f"monitor_{key}")
        if value is not None:
            object.__setattr__(config, key, value)


def _validate_performance_enrollment(config: MonitorConfig) -> None:
    """Require explicit labels for active policy after ordinary enrollment checks."""
    if config.performance_policy is None:
        return
    if type(config.performance_policy) is not dict or not config.performance_policy:
        raise ValueError("performance_policy must be an explicit policy object.")
    policy = validate_performance_policy(config.performance_policy)
    if policy["mode"] != "off" and config.label_table is None:
        raise ValueError(
            "Active performance_policy requires label_table and result_available_at_column."
        )
    baseline = policy.get("baseline", {})
    if baseline and "model_version" not in baseline:
        if config.model_version is None:
            raise ValueError("baseline.model_version is required with model_alias selection.")
        baseline["model_version"] = config.model_version
    object.__setattr__(config, "performance_policy", policy)


def parse_drift_thresholds(value: str) -> dict[str, Any]:
    """Parse the Bundle policy; an empty object selects Core's default thresholds."""
    try:
        thresholds = json.loads(value)
    except (TypeError, ValueError) as error:
        raise ValueError("monitoring_drift_thresholds must be a JSON object.") from error
    if type(thresholds) is not dict:
        raise ValueError("monitoring_drift_thresholds must be a JSON object.")
    _validate_thresholds(thresholds)
    return thresholds


def parse_performance_policies(value: str) -> dict[str, dict]:
    """Validate every named model policy before any model writes predictions."""
    try:
        policies = json.loads(value, object_pairs_hook=_unique_json_object)
    except (TypeError, ValueError) as error:
        raise ValueError("monitoring_performance_policies must be a JSON object.") from error
    if type(policies) is not dict:
        raise ValueError("monitoring_performance_policies must be a JSON object.")
    for name, policy in policies.items():
        qualified_name(name)
        if type(policy) is not dict or not policy:
            raise ValueError("Each performance policy must be an explicit policy object.")
        validate_performance_policy(policy)
    return policies


def _unique_json_object(
    pairs: list[tuple[str, Any]],
    *,
    message: str = "Duplicate monitoring performance policy JSON key.",
) -> dict[str, Any]:
    """Reject duplicate policy, identity and model keys before JSON discards them."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(message)
        result[key] = value
    return result


def _validate_model_set(config: MonitorConfig) -> None:
    """Bind projected component outputs to one explicit parent release."""
    values = (config.model_set_name, config.model_set_version, config.model_set_branch)
    if all(value is None for value in values):
        return
    if any(value is None for value in values):
        raise ValueError("Model-set monitoring requires name, version and branch together.")
    qualified_name(str(config.model_set_name))
    _validate_selection(config.model_set_version, None)
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", str(config.model_set_branch)):
        raise ValueError("Invalid model-set monitoring branch.")
