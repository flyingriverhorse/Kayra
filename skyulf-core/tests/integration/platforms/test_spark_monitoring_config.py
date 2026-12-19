"""Distributed monitoring selection preserves legacy identities and local safeguards."""

import pytest

from skyulf.integrations.databricks.observability.monitoring.monitoring_config import MonitorConfig


def fields():
    """Supply the stable legacy identity used by existing producer receipts."""
    return {
        "environment": "test",
        "project": "spark",
        "model_name": "a.b.model",
        "model_version": "1",
        "source_table": "a.b.source",
        "prediction_table": "a.b.predictions",
    }


def test_default_payload_does_not_change_legacy_identity():
    """An engine upgrade must not invalidate old local observation and request digests."""
    config = MonitorConfig(**fields())
    assert config.execution_engine == "local"
    assert "execution_engine" not in config.payload()
    assert "reference_namespace" not in config.payload()


def test_legacy_config_requires_migration_before_enrollment(monkeypatch):
    """A stored local identity must not silently become Spark or cause a partial write."""
    from unittest.mock import Mock

    from skyulf.integrations.databricks.observability.monitoring import monitoring

    legacy = MonitorConfig(**fields())
    spark = MonitorConfig(
        **(fields() | {"project": "current"}),
        execution_engine="spark",
        reference_namespace="a.monitoring",
    )
    enroll = Mock()
    monkeypatch.setattr(monitoring, "enroll_monitor", enroll)
    with pytest.raises(ValueError, match="re-enroll.*Spark"):
        monitoring.run_monitoring(Mock(), "a.monitoring", [spark.payload(), legacy.payload()])
    enroll.assert_not_called()
    assert "execution_engine" not in legacy.payload()


def test_legacy_inventory_requires_migration_without_changing_identity(monkeypatch):
    """Old inventory must be visible to operators and never publish a healthy Spark result."""
    from dataclasses import replace
    from unittest.mock import Mock

    from skyulf.integrations.databricks.jobs.monitoring import spark_monitoring_job
    from skyulf.integrations.databricks.observability.monitoring import monitoring, monitoring_store
    from skyulf.integrations.databricks.observability.monitoring.monitoring_config import (
        json_digest,
    )

    legacy = MonitorConfig(**fields())
    spark = Mock()
    with pytest.raises(ValueError, match="re-enroll.*Spark"):
        monitoring_store.enroll_monitor(spark, "a.monitoring", legacy)
    assert spark.mock_calls == []

    project = {"monitoring_environment": legacy.environment, "monitoring_project": legacy.project}
    inventory = [legacy]
    monkeypatch.setattr(spark_monitoring_job, "load_project_monitors", lambda *args: inventory)
    with pytest.raises(ValueError, match="re-enroll.*Spark"):
        spark_monitoring_job.project_configs(spark, "a.monitoring", project)
    monkeypatch.setattr(monitoring, "load_enrolled_configs", lambda *args: inventory)
    saved = Mock()
    monkeypatch.setattr(monitoring, "persist_report", saved)
    result = monitoring.run_monitoring(spark, "a.monitoring")
    assert result["failed"] == 1
    row = saved.call_args.args[2]
    assert row["monitor_id"] == legacy.monitor_id
    assert row["config_digest"] == json_digest(legacy.payload())
    assert "re-enroll with Spark" in row["error_message"]

    inventory[0] = replace(legacy, enabled=False)
    assert spark_monitoring_job.project_configs(spark, "a.monitoring", project) == []


def test_default_producer_enrollment_is_spark():
    """New batch enrollments must never create a driver-side monitor."""
    from test_monitoring_registration import settings, workflow

    from skyulf.integrations.databricks.observability.monitoring.monitoring_registration import (
        build_monitor_enrollment_config,
    )

    config = build_monitor_enrollment_config(workflow(), settings(), "1")
    assert config.execution_engine == "spark"
    assert config.reference_namespace == "ops.monitoring"
    with pytest.raises(ValueError, match="re-enroll.*Spark"):
        build_monitor_enrollment_config(
            workflow(), settings(monitoring_execution_engine="local"), "1"
        )


def test_spark_requires_explicit_reference_store_and_valid_engine():
    """Missing durable reference configuration must fail before distributed observation."""
    with pytest.raises(ValueError, match="reference_namespace"):
        MonitorConfig(**fields(), execution_engine="spark")
    with pytest.raises(ValueError, match="execution_engine"):
        MonitorConfig(**fields(), execution_engine="unknown")
    config = MonitorConfig(**fields(), execution_engine="spark", reference_namespace="a.monitoring")
    assert config.payload()["execution_engine"] == "spark"
    assert config.payload()["reference_namespace"] == "a.monitoring"


def test_spark_enrollment_budget_is_independent_of_training_and_scoring():
    """Large scoring allowances cannot become monitoring driver-transfer allowances."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_registration import (
        build_monitor_enrollment_config,
    )

    config = build_monitor_enrollment_config(
        {
            "model_name": "a.b.model",
            "score_source_table": "a.b.source",
            "prediction_table": "a.b.predictions",
            "max_rows": 9_000_000,
            "max_input_mb": 4096,
        },
        {
            "monitoring_execution_engine": "spark",
            "monitoring_catalog": "a",
            "monitoring_schema": "monitoring",
            "monitoring_environment": "test",
            "monitoring_project": "spark",
        },
        "1",
    )
    assert config.execution_engine == "spark"
    assert config.reference_namespace == "a.monitoring"
    assert (config.max_rows, config.max_bytes) == (10000, 64 * 1024**2)
