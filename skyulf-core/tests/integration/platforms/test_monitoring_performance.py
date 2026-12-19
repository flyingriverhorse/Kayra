"""Performance policies reuse saved outcomes and never infer health from absent labels."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from skyulf.integrations.databricks.observability.monitoring import (
    monitoring_metrics,
)


def policy():
    """Pin an explicit error baseline and one completed daily performance window."""
    return {
        "mode": "retrain",
        "metric": "mae",
        "direction": "lower",
        "baseline": {"kind": "training_holdout", "model_version": "2"},
        "tolerance": 1.0,
        "tolerance_mode": "absolute",
        "window_hours": 24,
        "label_delay_hours": 24,
        "minimum_labeled_rows": 2,
        "minimum_label_coverage": 0.5,
        "consecutive_windows": 1,
    }


@pytest.mark.parametrize(
    ("initial", "outcome", "expected"),
    [
        ("healthy", "error", "degraded"),
        ("drift", "error", "drift"),
        ("no_data", "error", "no_data"),
        ("healthy", "awaiting", "healthy"),
        ("healthy", "disabled", "healthy"),
    ],
)
def test_performance_error_prevents_healthy_summary(monkeypatch, initial, outcome, expected):
    """Broken policy reads must be visible without turning late labels into feature drift."""
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock

    from skyulf.integrations.databricks.observability.monitoring import (
        monitoring,
        monitoring_output,
        monitoring_performance,
    )
    from skyulf.integrations.databricks.observability.monitoring.monitoring_config import (
        MonitorConfig,
    )
    from skyulf.integrations.databricks.observability.monitoring.spark import (
        spark_monitoring_metrics,
        spark_monitoring_reference,
    )

    config = MonitorConfig(
        environment="test",
        project="demo",
        model_name="cat.models.model",
        model_version="2",
        source_table="cat.data.source",
        prediction_table="cat.data.predictions",
        label_table="cat.data.labels",
        result_available_at_column="available",
        execution_engine="spark",
        reference_namespace="cat.monitoring",
        performance_policy=policy() if outcome != "disabled" else {"mode": "off"},
    )
    now = datetime(2026, 10, 5, 12, tzinfo=UTC)
    saved = SimpleNamespace(
        manifest=SimpleNamespace(
            input_columns=["x"], task="regression", classes=[], classification_probabilities=False
        )
    )
    spec = SimpleNamespace(target_column="y")
    loader = Mock(return_value=(saved, spec, None, {"model_version": "2"}))
    metrics = [{"category": "drift", "status": "measured", "has_issue": initial == "drift"}]
    builder = Mock(return_value={"status": initial, "metrics": metrics})
    monkeypatch.setattr(spark_monitoring_reference, "load_spark_monitoring_reference", loader)
    monkeypatch.setattr(spark_monitoring_metrics, "build_spark_monitoring_report", builder)
    readers = (Mock(return_value=(None, None, {}, now)), Mock(return_value=(None, {})), ("id",))
    monkeypatch.setattr(monitoring, "observation_readers", Mock(return_value=readers))
    monkeypatch.setattr(monitoring, "_log_observation", Mock(return_value=None))
    read = Mock(return_value={"status": "unavailable", "reason": "awaiting_labels"})
    if outcome == "error":
        read.side_effect = PermissionError("restricted snapshot")
    monkeypatch.setattr(monitoring_performance, "observe_performance", read)
    row = monitoring.observe_model(
        None,
        config,
        as_of=now,
        window_start=now - timedelta(days=1),
        window_end=now,
        tracking_uri=None,
        registry_uri=None,
        experiment_name=None,
        namespace="cat.monitoring",
    )
    report = json.loads(row["report_json"])
    assert report["status"] == row["status"] == expected
    assert report["metrics"] == metrics
    assert read.call_count == int(outcome != "disabled")
    if outcome == "error":
        assert report["performance"]["action"] == "none"
        assert report["performance"]["status"] == "unavailable"
    assert monitoring_output._report_result(row)["drift_status"] == (
        "detected" if initial == "drift" else "not_detected"
    )


def test_performance_measurement_joins_mature_labels_and_excludes_unscored_rows():
    """Coverage and error must describe eligible keyed outcomes, not row order."""
    now = datetime(2026, 10, 5, tzinfo=UTC)
    predictions = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "prediction": [2.0, 5.0, 9.0, None],
            "scoring_status": ["predicted", "predicted", "predicted", "excluded"],
        }
    )
    labels = pd.DataFrame(
        {
            "id": [2, 1, 3, 4],
            "y": [3.0, 1.0, 0.0, 20.0],
            "available": [now, now, now + timedelta(days=1), now],
        }
    )
    result = monitoring_metrics.build_performance_report(
        predictions,
        labels,
        record_key_columns=("id",),
        target_column="y",
        result_available_at_column="available",
        as_of=now,
        task="regression",
    )
    assert result["labeled_rows"] == 2
    assert result["label_coverage"] == pytest.approx(2 / 3)
    assert result["values"]["mae"] == 1.5


def test_performance_measurement_missing_labels_has_no_values():
    """A successful scoring run cannot imply measured model performance."""
    result = monitoring_metrics.build_performance_report(
        pd.DataFrame({"id": [1, 2], "prediction": [0, 1]}),
        None,
        record_key_columns=("id",),
        target_column="y",
        result_available_at_column="available",
        as_of=datetime(2026, 10, 5, tzinfo=UTC),
        task="classification",
        classes=(0, 1),
    )
    assert result["labeled_rows"] == 0
    assert result["label_coverage"] == 0
    assert result["values"]["accuracy"] is None


def test_policy_observes_completed_window_with_current_label_cutoff(monkeypatch):
    """Late labels must be evaluated after maturity against the original saved predictions."""
    from types import SimpleNamespace

    from skyulf.integrations.databricks.observability.monitoring import (
        monitoring_performance as performance,
    )
    from skyulf.integrations.databricks.observability.monitoring.monitoring_config import (
        MonitorConfig,
    )

    now = datetime(2026, 10, 5, 12, tzinfo=UTC)
    config = MonitorConfig(
        environment="test",
        project="demo",
        model_name="cat.models.model",
        model_version="2",
        source_table="cat.data.source",
        prediction_table="cat.data.predictions",
        label_table="cat.data.labels",
        result_available_at_column="available",
        execution_engine="spark",
        reference_namespace="cat.monitor",
        performance_policy=policy(),
    )
    artifact = SimpleNamespace(
        manifest=SimpleNamespace(
            task="regression",
            classes=(),
            classification_probabilities=False,
            input_columns=("x",),
            pipeline_sha256="a" * 64,
        ),
        pipeline=SimpleNamespace(config={}),
    )
    spec = SimpleNamespace(record_key_columns=("id",), target_column="y")
    predictions = pd.DataFrame({"id": [1, 2], "prediction": [2.0, 5.0]})
    labels = pd.DataFrame({"id": [2, 1], "y": [3.0, 1.0], "available": [now, now]})
    calls = []

    def read(spark, cfg, version, keys, features, **kwargs):
        """Capture the real boundary contract while replacing external snapshot reads."""
        calls.append(kwargs)
        return (
            pd.DataFrame(),
            predictions,
            {
                "prediction_version": 7,
                "source_table_id": "source",
                "prediction_table_id": "predictions",
            },
            now,
        )

    from skyulf.integrations.databricks.observability.monitoring.spark import (
        spark_monitoring_metrics,
        spark_monitoring_sources,
    )

    monkeypatch.setattr(
        spark_monitoring_metrics,
        "build_spark_performance_report",
        monitoring_metrics.build_performance_report,
    )
    monkeypatch.setattr(spark_monitoring_sources, "read_spark_observation", read)
    monkeypatch.setattr(
        spark_monitoring_sources,
        "read_spark_labels",
        lambda *args: (labels, {"label_version": 8, "label_table_id": "labels"}),
    )
    monkeypatch.setattr(performance, "load_performance_history", lambda *args: [])
    contract = performance.performance_contract(artifact, spec, config)
    baseline = {
        "model_version": "2",
        "metric": "mae",
        "contract_digest": contract,
        "value": 0.25,
        "labeled_rows": 10,
        "label_coverage": 1.0,
    }
    result = performance.observe_performance(
        None,
        "cat.monitoring",
        config,
        artifact,
        spec,
        {"model_version": "2", "performance_baseline": baseline},
        now,
    )
    assert calls[0]["start"] == datetime(2026, 10, 3, tzinfo=UTC)
    assert calls[0]["end"] == datetime(2026, 10, 4, tzinfo=UTC)
    assert calls[0]["as_of"] == now
    assert result["status"] == "degraded"
    assert result["current_value"] == 1.5
    assert result["action"] == "request_eligible"
    assert result["measurement"]["evidence"]["label_version"] == 8
    assert result["required_windows"] == policy()["consecutive_windows"]


def test_performance_retrain_mode_does_not_enable_drift():
    """Independent performance opt-in must reach shared guards without enabling drift."""
    import json

    from skyulf.integrations.databricks.jobs.lifecycle.retraining_task import retraining_policy

    result = retraining_policy(
        {"monitoring_performance_policies": json.dumps({"cat.models.model": policy()})}
    )
    assert result["mode"] == "retrain"
    assert result["drift_enabled"] is False


@pytest.mark.parametrize(
    "drift_enabled,performance_ready,expected",
    [
        (False, True, ["performance"]),
        (True, True, ["performance"]),
        (True, False, []),
        (False, False, []),
        (True, None, []),
        (False, None, []),
    ],
)
@pytest.mark.parametrize("drift_present", [False, True])
def test_performance_only_failure_reaches_training_data_gate(
    monkeypatch, drift_enabled, performance_ready, expected, drift_present
):
    """A healthy feature distribution must not mask measured performance degradation."""
    import json

    from skyulf.integrations.databricks.data.training import retraining_data
    from skyulf.integrations.databricks.jobs.lifecycle import retraining_task
    from skyulf.integrations.databricks.observability.monitoring.monitoring_config import (
        MonitorConfig,
        json_digest,
    )

    now = datetime(2026, 10, 5, 12, tzinfo=UTC)
    config = MonitorConfig(
        environment="test",
        project="demo",
        model_name="cat.models.model",
        model_version="2",
        source_table="cat.data.source",
        prediction_table="cat.data.predictions",
        label_table="cat.data.labels",
        result_available_at_column="available",
        execution_engine="spark",
        reference_namespace="cat.monitor",
        performance_policy=policy(),
    )
    from skyulf.integrations.databricks.observability.monitoring.performance.performance_policy import (
        evaluate_performance,
    )

    current = {
        "model_version": "2",
        "metric": "mae",
        "contract_digest": "a" * 64,
        "value": 5.0 if performance_ready else 0.2,
        "labeled_rows": 0 if performance_ready is None else 5,
        "label_coverage": 0 if performance_ready is None else 1,
        "as_of": now.isoformat(),
        "window_start": "2026-10-03T00:00:00+00:00",
        "window_end": "2026-10-04T00:00:00+00:00",
    }
    baseline = {**current, "value": 0.25}
    verdict = evaluate_performance(policy(), current, baseline, [], now=now)
    from test_retraining_task import observation

    row = {
        "report_id": "b" * 64,
        "monitor_id": config.monitor_id,
        "config_digest": json_digest(config.payload()),
        "model_version": "2",
        "status": "drift" if drift_present else "healthy",
        "observed_at": now,
        "report_json": json.dumps(
            {
                "metrics": json.loads(observation(config, now)["report_json"])["metrics"]
                if drift_present
                else [],
                "performance": verdict,
            }
        ),
    }
    calls = []

    def assess(*args):
        """Record the actual training guard boundary independently of trigger evaluation."""
        calls.append(args)
        return {"changed_rows": 0}

    monkeypatch.setattr(retraining_data, "assess_training_data", assess)
    result = retraining_task._candidate(None, row, config, {}, now, 1, drift_enabled=drift_enabled)
    expected = (["drift"] if drift_enabled and drift_present else []) + expected
    assert result["triggers"] == expected
    assert result["drift_reason"] == (
        "disabled" if not drift_enabled else "ready" if drift_present else "no_drift"
    )
    assert len(calls) == bool(expected)
    if expected:
        assert result["status"] == "no_new_training_data"


def test_noop_without_new_commit_still_measures_mature_performance(monkeypatch):
    """A no-op must revisit delayed labels even without a new scoring manifest."""
    from unittest.mock import Mock

    from skyulf.integrations.databricks.jobs.monitoring import monitoring_tasks as tasks
    from skyulf.integrations.databricks.observability.monitoring.monitoring_config import (
        MonitorConfig,
    )

    config = MonitorConfig(
        environment="test",
        project="demo",
        model_name="cat.models.model",
        model_version="2",
        source_table="cat.data.source",
        prediction_table="cat.data.predictions",
        label_table="cat.data.labels",
        result_available_at_column="available",
        execution_engine="spark",
        reference_namespace="cat.monitor",
        performance_policy=policy(),
    )
    dbutils = Mock()
    dbutils.widgets.getAll.return_value = {
        "monitoring_catalog": "cat",
        "monitoring_schema": "monitor",
        "monitoring_enabled": "true",
    }
    monkeypatch.setattr(tasks, "read_notebook_config", lambda _: {"model_name": config.model_name})
    monkeypatch.setattr(
        tasks,
        "_scoring_request",
        lambda *args: {
            "namespace": "cat.monitor",
            "configs": [config.payload()],
            "noop": True,
            "has_saved_batch": False,
        },
    )
    from skyulf.integrations.databricks.jobs.monitoring import spark_monitoring_job

    run = Mock(return_value={"status": "queued"})
    monkeypatch.setattr(spark_monitoring_job, "dispatch_monitoring_job", run)
    result = tasks.run_scoring_monitor_notebook(None, dbutils)
    assert result == {"status": "queued"}
    assert run.call_args.args[0]["noop"] is True
    assert run.call_args.args[0]["has_saved_batch"] is False
    assert dbutils.jobs.taskValues.set.call_args.kwargs["value"] == result


def test_population_identity_changes_when_label_table_is_replaced():
    """A same-name label replacement must not inherit a production baseline or failure streak."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_performance import (
        population_contract,
    )

    original = {
        "source_table_id": "source",
        "prediction_table_id": "predictions",
        "label_table_id": "labels",
    }
    assert population_contract("a" * 64, original) != population_contract(
        "a" * 64, original | {"label_table_id": "replacement"}
    )


def test_failed_observation_retains_unavailable_policy_window(monkeypatch):
    """Registry failures must break the streak and appear unavailable rather than disabled."""
    import json
    from unittest.mock import Mock

    from skyulf.integrations.databricks.observability.monitoring import monitoring as monitoring
    from skyulf.integrations.databricks.observability.monitoring.monitoring_config import (
        MonitorConfig,
    )
    from skyulf.integrations.databricks.observability.monitoring.monitoring_output import (
        render_drift_output,
    )

    config = MonitorConfig(
        environment="test",
        project="demo",
        model_name="cat.models.model",
        model_version="2",
        source_table="cat.data.source",
        prediction_table="cat.data.predictions",
        label_table="cat.data.labels",
        result_available_at_column="available",
        performance_policy=policy() | {"consecutive_windows": 3},
    )
    monkeypatch.setattr(
        monitoring, "observe_model", Mock(side_effect=ValueError("missing registry"))
    )
    now = datetime(2026, 10, 5, 12, tzinfo=UTC)
    row = monitoring._observe_or_failure(
        None, config, as_of=now, window_start=now - timedelta(days=1), window_end=now
    )
    saved = json.loads(row["report_json"])["performance"]
    assert saved["status"] == "unavailable"
    assert saved["window_end"] == "2026-10-04T00:00:00+00:00"
    assert saved["consecutive_failures"] == 0
    assert saved["required_windows"] == 3
    assert "0 / 3" in render_drift_output(row)


@pytest.mark.parametrize("namespace", [None, "cat.monitoring"])
@pytest.mark.parametrize("historical", [False, True])
def test_failed_performance_read_retains_required_windows(
    monkeypatch, namespace, historical, caplog
):
    """Missing setup and external read failures must retain the policy's actual window count."""
    from unittest.mock import Mock

    from skyulf.integrations.databricks.observability.monitoring import monitoring_performance
    from skyulf.integrations.databricks.observability.monitoring.monitoring_config import (
        MonitorConfig,
    )

    config = MonitorConfig(
        environment="test",
        project="demo",
        model_name="cat.models.model",
        model_version="2",
        source_table="cat.data.source",
        prediction_table="cat.data.predictions",
        label_table="cat.data.labels",
        result_available_at_column="available",
        performance_policy=policy() | {"consecutive_windows": 3},
    )
    now = datetime(2026, 10, 5, 12, tzinfo=UTC)
    window_end = datetime(2026, 10, 3, tzinfo=UTC) if historical else None
    read = Mock(side_effect=ValueError("unreadable snapshot"))
    monkeypatch.setattr(monitoring_performance, "observe_performance", read)
    result = monitoring_performance.observe_performance_safely(
        None, namespace, config, None, None, {"model_version": "2"}, now, window_end=window_end
    )
    assert result["status"] == "unavailable" and result["action"] == "none"
    assert result["required_windows"] == 3 and result["consecutive_failures"] == 0
    assert result["window_end"] == (window_end or datetime(2026, 10, 4, tzinfo=UTC)).isoformat()
    assert read.call_count == int(namespace is not None)
    logs = [record for record in caplog.records if record.name == monitoring_performance.__name__]
    if historical:
        assert not logs
    else:
        [warning] = logs
        assert warning.levelname == "WARNING"
        assert config.monitor_id in warning.message
        assert result["window_end"] in warning.message and "ValueError" in warning.message
    assert "unreadable snapshot" not in caplog.text
