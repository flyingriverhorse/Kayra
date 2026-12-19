"""Validate the monitoring execution boundary before reading any training data."""

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from skyulf.integrations.databricks.data.training import retraining_data
from skyulf.integrations.databricks.observability.monitoring.monitoring_config import MonitorConfig


def test_legacy_monitor_requires_migration_before_retraining():
    """A local monitor must not accidentally compare a different Spark population."""
    spark = Mock()
    monitor = MonitorConfig(
        environment="test",
        project="demo",
        model_name="workspace.demo.model",
        model_version="1",
        source_table="workspace.demo.score",
        prediction_table="workspace.demo.predictions",
    )
    with pytest.raises(ValueError, match="re-enroll.*Spark"):
        retraining_data.assess_training_data(spark, monitor, {}, datetime.now(UTC))
    assert not spark.mock_calls
