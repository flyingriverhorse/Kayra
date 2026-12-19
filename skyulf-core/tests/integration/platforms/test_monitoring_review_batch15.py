"""Monitoring keeps label availability and producer budgets independent."""

from datetime import UTC, datetime
from unittest.mock import Mock

import pandas as pd
import pytest

from skyulf.integrations.databricks.observability.monitoring.monitoring_config import MonitorConfig
from skyulf.integrations.databricks.observability.monitoring.monitoring_metrics import (
    build_monitoring_report,
)
from skyulf.integrations.databricks.scoring.incremental.incremental_batch import bounded_frame

AS_OF = datetime(2026, 10, 4, 12, tzinfo=UTC)


def _selected(records):
    """Keep the real bounded reader while replacing only Spark transport."""
    selected = Mock()
    selected.select.return_value = selected
    selected.orderBy.return_value = selected
    selected.join.return_value = selected
    selected.schema = {"available_at": Mock(dataType=Mock(typeName=lambda: "string"))}

    def limited(count):
        """Honor max_rows plus one instead of silently bypassing the transfer bound."""
        result = Mock()
        result.schema.fields = []
        result.toLocalIterator.return_value = [
            Mock(asDict=Mock(return_value=row)) for row in records[:count]
        ]
        return result

    selected.limit.side_effect = limited
    return selected


def _report(labels):
    """Exercise availability filtering and uniqueness through the public metrics API."""
    features = pd.DataFrame({"id": [1, 2], "x": [2.0, 3.0]})
    return build_monitoring_report(
        features,
        features,
        pd.DataFrame({"id": [1, 2], "prediction": [5.0, 9.0]}),
        labels,
        feature_columns=("x",),
        record_key_columns=("id",),
        target_column="target",
        result_available_at_column="available_at",
        as_of=AS_OF,
        task="regression",
    )


@pytest.mark.parametrize("future_count", [1, 2])
def test_future_label_revisions_do_not_hide_available_truth(future_count):
    """Future revisions must not reject an otherwise unique, already available label."""
    records = [{"id": 1, "target": 4.0, "available_at": "2026-10-04T11:00:00Z"}]
    records += [
        {"id": 1, "target": 999.0, "available_at": "2026-10-05T12:00:00+03:00"}
    ] * future_count
    records.append({"id": 2, "target": 8.0, "available_at": "2026-10-04T11:00:00Z"})
    result = _report(pd.DataFrame(records))
    assert result["labeled_rows"] == 2
    assert result["label_coverage"] == 1.0
    mae = next(item for item in result["metrics"] if item["metric_name"] == "mae")
    assert mae["value"] == 1.0


def test_two_available_label_revisions_remain_ambiguous():
    """Deferring the key check must not invent a winner among eligible duplicates."""
    records = [
        {"id": 1, "target": target, "available_at": "2026-10-04T11:00:00Z"} for target in (4.0, 9.0)
    ]
    labels = pd.DataFrame(records)
    with pytest.raises(ValueError, match="labels has duplicate record keys"):
        _report(labels)


@pytest.mark.parametrize("available", [None, "2026-10-04T11:00:00", "invalid"])
def test_invalid_label_availability_remains_an_error(available):
    """Malformed availability cannot be treated as a future label and ignored."""
    labels = pd.DataFrame([{"id": 1, "target": 4.0, "available_at": available}])
    with pytest.raises(ValueError, match="availability"):
        _report(labels)


@pytest.mark.parametrize("budget", [{"max_rows": 1}, {"max_bytes": 1}])
def test_label_revision_transfer_remains_bounded(budget):
    """Ineligible revisions still consume bounded driver transfer capacity."""
    records = [{"id": 1, "target": 4.0, "available_at": "2026-10-05T11:00:00Z"}] * 2
    with pytest.raises(ValueError, match="exceeds max_"):
        bounded_frame(
            _selected(records),
            ("id", "target", "available_at"),
            ("id",),
            budget.get("max_rows", 10),
            budget.get("max_bytes", 10000),
            require_unique_keys=False,
        )


def test_ordinary_bounded_reader_still_rejects_duplicate_keys():
    """Feature and prediction readers retain their original strict uniqueness guard."""
    with pytest.raises(ValueError, match="globally unique"):
        bounded_frame(_selected([{"id": 1}, {"id": 1}]), ("id",), ("id",), 10, 10000)


@pytest.mark.parametrize("enabled", ["true", "false"])
@pytest.mark.parametrize(
    "changes",
    [{"max_rows": 2_000_000}, {"max_input_mb": 2048}, {"max_bytes": 2 * 1024**3}],
)
def test_enrollment_preserves_spark_budgets_without_reducing_producer(changes, enabled):
    """A larger producer allowance must not change Spark monitoring metadata."""
    from copy import deepcopy

    from test_monitoring_registration import settings, workflow

    from skyulf.integrations.databricks.observability.monitoring.monitoring_registration import (
        build_monitor_enrollment_config,
        validate_monitoring_settings,
    )

    producer = workflow(**changes)
    before = deepcopy(producer)
    values = settings(monitoring_enabled=enabled)
    validate_monitoring_settings(values, producer)
    config = build_monitor_enrollment_config(producer, values, "2")
    assert (config.max_rows, config.max_bytes) == (10000, 64 * 1024**2)
    assert config.enabled is (enabled == "true")
    assert producer == before


@pytest.mark.parametrize(
    "changes",
    [
        {"max_rows": True},
        {"max_rows": 2e6},
        {"max_rows": -1},
        {"max_bytes": True},
        {"max_bytes": 2e10},
        {"max_bytes": 0},
    ],
)
def test_invalid_legacy_monitor_budget_types(changes):
    """Clamping must never convert booleans, floats or invalid bounds into valid integers."""
    with pytest.raises(ValueError, match="positive integer"):
        MonitorConfig(
            environment="test",
            project="bounded",
            model_name="a.b.model",
            model_version="1",
            source_table="a.b.features",
            prediction_table="a.b.predictions",
            **changes,
        )


@pytest.mark.parametrize("limits", [{"max_rows": 1_000_001}, {"max_bytes": 1024**3 + 1}])
def test_explicit_monitor_config_keeps_driver_budget_caps(limits):
    """Separating producer budgets must not remove the monitoring SDK's memory protection."""
    with pytest.raises(ValueError, match="at most"):
        MonitorConfig(
            environment="test",
            project="bounded",
            model_name="a.b.model",
            model_version="1",
            source_table="a.b.features",
            prediction_table="a.b.predictions",
            **limits,
        )


@pytest.mark.parametrize("enabled", ["true", "false"])
@pytest.mark.parametrize("activation", [True, False])
def test_large_producer_can_register_or_pause_monitor(monkeypatch, enabled, activation):
    """Both activation and scoring retain explicit enable/disable semantics with large producers."""
    from test_monitoring_registration import settings, workflow

    from skyulf.integrations.databricks.observability.monitoring import (
        monitoring_registration as registration,
    )
    from skyulf.integrations.databricks.observability.monitoring.spark import (
        spark_monitoring_reference,
    )

    prepare = Mock()
    monkeypatch.setattr(spark_monitoring_reference, "prepare_spark_monitoring_reference", prepare)
    enroll = Mock()
    monkeypatch.setattr(registration, "ensure_monitoring_store", Mock())
    monkeypatch.setattr(registration, "enroll_monitor", enroll)
    producer = workflow(max_rows=2_000_000, max_input_mb=2048)
    values = settings(monitoring_enabled=enabled)
    if activation:
        result = registration.register_deployed_monitor(
            Mock(),
            producer,
            values,
            {
                "action": "train",
                "result": {
                    "alias_change": {
                        "kind": "promotion",
                        "model_name": producer["model_name"],
                        "new_version": "2",
                    }
                },
            },
            activation_started_ms=123,
        )
    else:
        result = registration.register_scoring_monitor(
            Mock(),
            producer,
            values,
            {
                "result": {
                    "selected_model_name": producer["model_name"],
                    "selected_model_version": "2",
                }
            },
        )
    assert prepare.call_count == int(activation and enabled == "true")
    assert result is not None
    config = enroll.call_args.args[2]
    assert (config.max_rows, config.max_bytes) == (10000, 64 * 1024**2)
    assert config.enabled is (enabled == "true")
    assert producer["max_rows"] == 2_000_000
