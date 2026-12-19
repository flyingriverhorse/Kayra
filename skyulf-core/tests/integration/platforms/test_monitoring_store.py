"""Shared monitoring persistence binds snapshots and preserves unobserved models."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from skyulf.integrations.databricks.observability.monitoring.monitoring_config import MonitorConfig

COUNT_COLUMNS = ("reference_rows", "current_rows", "scored_rows", "labeled_rows", "drifted_columns")


def config():
    """Provide a concrete model outside the shared monitoring catalog."""
    return MonitorConfig(
        environment="test",
        project="risk",
        model_name="models.risk.score",
        model_version="2",
        source_table="features.risk.inputs",
        prediction_table="outputs.risk.predictions",
    )


def test_one_policy_snapshot_per_row(monkeypatch):
    """Row identity and the policy digest must share a single copy of the enrollment."""
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store
    from skyulf.integrations.databricks.observability.monitoring.monitoring_config import (
        json_digest,
    )

    policy = config()
    payload = Mock(wraps=policy.payload)
    monkeypatch.setattr(MonitorConfig, "payload", payload)
    now = datetime(2026, 10, 1, tzinfo=UTC)
    inventory = store.inventory_row(policy, now)
    payload.assert_called_once_with()
    payload.reset_mock()
    result = store.result_row(policy, "2", now, now, now, {"status": "healthy"}, {})
    payload.assert_called_once_with()
    digest = json_digest(json.loads(inventory["config_json"]))
    assert inventory["config_digest"] == result["config_digest"] == digest


def test_result_identity_retries_and_late_labels():
    """Retrying exact evidence deduplicates, while a new label snapshot retains new history."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_store import result_row

    now = datetime(2026, 10, 1, tzinfo=UTC)
    report = {"status": "healthy", "current_rows": 4, "metrics": [], "notes": []}
    evidence = {"prediction_version": 2, "label_version": 3}
    first = result_row(config(), "2", now, now, now, report, evidence)
    retry = result_row(config(), "2", now, now, now, report, evidence)
    changed = result_row(config(), "2", now, now, now, report, evidence | {"label_version": 4})
    assert first["report_id"] == retry["report_id"]
    assert first["report_id"] != changed["report_id"]
    assert first["model_name"] == "models.risk.score"


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({}, dict.fromkeys(COUNT_COLUMNS)),
        (dict.fromkeys(COUNT_COLUMNS), dict.fromkeys(COUNT_COLUMNS)),
        (dict.fromkeys(COUNT_COLUMNS, 0), dict.fromkeys(COUNT_COLUMNS, 0)),
        (
            {"reference_rows": "12", "current_rows": 0, "scored_rows": 7},
            {
                "reference_rows": 12,
                "current_rows": 0,
                "scored_rows": 7,
                "labeled_rows": None,
                "drifted_columns": None,
            },
        ),
    ],
    ids=["absent", "null", "zero", "partial"],
)
def test_result_counts_distinguish_unmeasured_from_zero(counts, expected):
    """Incomplete reports must not fabricate measured zeros or discard available counts."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_store import result_row

    now = datetime(2026, 10, 1, tzinfo=UTC)
    report = {"status": "failed", **counts}
    row = result_row(config(), "2", now, now, now, report, {})
    assert {key: row[key] for key in COUNT_COLUMNS} == expected
    assert json.loads(row["report_json"]) == report


def test_optional_metadata_refresh_preserves_observation_identity():
    """Registry metadata refreshes must not duplicate the same measured observation."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_store import result_row

    now = datetime(2026, 10, 1, tzinfo=UTC)
    report = {"status": "healthy", "current_rows": 4, "metrics": []}
    evidence = {"model_digest": "verified", "training_run_id": "training"}
    first = result_row(config(), "2", now, now, now, report, evidence)
    refresh = result_row(
        config(),
        "2",
        now,
        now,
        now,
        report,
        evidence
        | {
            "model_metadata": {
                "captured_at": "later",
                "aliases": ["champion"],
                "training": {"format_version": 1, "parameters": {"status": "recorded", "rows": []}},
            }
        },
    )
    assert first["report_id"] == refresh["report_id"]


def test_inventory_keeps_namespace_and_selection():
    """The dashboard must distinguish same-named models in different catalogs."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_store import (
        inventory_row,
    )

    row = inventory_row(config(), datetime(2026, 10, 1, tzinfo=UTC))
    assert row["model_catalog"] == "models"
    assert row["model_schema"] == "risk"
    assert row["selection"] == "version:2"


def test_current_health_exposes_pinned_inventory_version_before_observation():
    """A newly enrolled model must remain selectable before its first report arrives."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_store import (
        monitoring_views,
    )

    query = monitoring_views("ops.monitoring")["current_health"]
    assert "COALESCE(r.model_version, get_json_object(i.config_json, '$.model_version'))" in query
    assert "'$.model_set_name'" in query
    assert "'$.model_set_version'" in query


def test_current_health_does_not_rank_policy_only_windows_as_feature_observations():
    """Late-label policy windows must not hide a completed scoring report or its health."""
    import json

    from skyulf.integrations.databricks.observability.monitoring.monitoring_store import (
        monitoring_views,
        result_row,
    )

    now = datetime(2026, 10, 5, tzinfo=UTC)
    row = result_row(
        config(),
        "2",
        now,
        now,
        now,
        {"status": "no_data", "metrics": [], "performance": {"status": "unavailable"}},
        {},
    )
    assert row["current_rows"] is None
    assert "current_rows" not in json.loads(row["report_json"])
    query = monitoring_views("ops.monitoring")["complete_observations"]
    assert "WHERE NOT (status = 'no_data'" in query
    assert "get_json_object(report_json, '$.current_rows') IS NULL" in query
    assert "get_json_object(report_json, '$.performance') IS NOT NULL" in query


def test_persistence_rejects_nonfinite_report_values():
    """Invalid JSON cannot become a misleading dashboard metric."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_store import result_row

    now = datetime(2026, 10, 1, tzinfo=UTC)
    with pytest.raises(ValueError):
        result_row(config(), "2", now, now, now, {"status": "healthy", "x": float("nan")}, {})


def test_existing_foreign_table_is_not_adopted():
    """Central setup cannot overwrite a table just because its name matches."""
    from unittest.mock import Mock

    from skyulf.integrations.databricks.observability.monitoring.monitoring_store import (
        ensure_owned_object,
    )

    spark = Mock()
    spark.catalog.tableExists.return_value = True
    spark.sql.return_value.first.return_value = {"value": "foreign"}
    with pytest.raises(ValueError, match="ownership"):
        ensure_owned_object(spark, "ops.monitoring.model_inventory")
    assert spark.sql.call_count == 1


def test_owned_incompatible_schema_requires_explicit_migration():
    """A stale central table must fail before views are replaced or reports are written."""
    from unittest.mock import Mock

    from skyulf.integrations.databricks.observability.monitoring.monitoring_store import (
        OWNER,
        initialize_monitoring_store,
    )

    spark = Mock()
    spark.catalog.tableExists.return_value = True
    spark.sql.return_value.first.return_value = {"value": OWNER}
    spark.table.return_value.schema.simpleString.return_value = "struct<old:string>"
    spark.createDataFrame.return_value.schema.simpleString.return_value = "struct<new:string>"
    with pytest.raises(ValueError, match="schema differs"):
        initialize_monitoring_store(spark, "ops", "monitoring")
    assert all(call.args[0].startswith("SHOW TBLPROPERTIES") for call in spark.sql.call_args_list)


@pytest.mark.parametrize("view", ["monitoring_issues", "model_version_details"])
def test_new_investigation_view_ownership_is_checked_before_any_mutation(view):
    """An existing foreign investigation view must block the whole initializer."""
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    spark = Mock()
    spark.catalog.tableExists.side_effect = lambda name: name.endswith(view)
    spark.sql.return_value.first.return_value = {"value": "foreign"}
    with pytest.raises(ValueError, match="ownership"):
        store.initialize_monitoring_store(spark, "ops", "monitoring")
    assert all(call.args[0].startswith("SHOW TBLPROPERTIES") for call in spark.sql.call_args_list)


def test_inventory_reads_other_repositories_without_file_input(monkeypatch):
    """The central runner discovers all registered projects from one bounded Delta snapshot."""
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    first = config()
    second = MonitorConfig.from_dict(
        first.payload() | {"project": "sales", "model_name": "other.sales.model", "enabled": False}
    )
    spark = Mock()
    rows = [store.inventory_row(item, datetime.now(UTC)) for item in (first, second)]
    spark.table.return_value.select.return_value.limit.return_value.collect.return_value = rows
    monkeypatch.setattr(store, "ensure_owned_object", lambda *args: True)
    encode = Mock(wraps=store._json)
    monkeypatch.setattr(store, "_json", encode)
    loaded = store.load_enrolled_models(spark, "ops.monitoring", max_models=2)
    encode.assert_not_called()
    assert [item["model_name"] for item in loaded] == [first.model_name, second.model_name]
    assert loaded[1]["enabled"] is False


def test_inventory_read_is_bounded_and_rejects_tampered_config(monkeypatch):
    """An oversized or inconsistent inventory must fail instead of silently dropping monitors."""
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    monkeypatch.setattr(store, "ensure_owned_object", lambda *args: True)
    row = store.inventory_row(config(), datetime.now(UTC))
    spark = Mock()
    collect = spark.table.return_value.select.return_value.limit.return_value.collect
    collect.return_value = [row, row]
    with pytest.raises(ValueError, match="limit"):
        store.load_enrolled_models(spark, "ops.monitoring", max_models=1)
    collect.return_value = [row | {"config_digest": "wrong"}]
    with pytest.raises(ValueError, match="integrity"):
        store.load_enrolled_models(spark, "ops.monitoring")
    collect.return_value = [row | {"enabled": False}]
    with pytest.raises(ValueError, match="integrity"):
        store.load_enrolled_models(spark, "ops.monitoring")


@pytest.fixture
def shared_inventory():
    """Keep the real ownership, selection and consistency checks over one synthetic snapshot."""
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    spark = Mock()
    spark.catalog.tableExists.return_value = True
    spark.sql.return_value.first.return_value = {"value": store.OWNER}
    base = config().payload() | {
        "execution_engine": "spark",
        "reference_namespace": "ops.monitoring",
    }
    own = MonitorConfig.from_dict(base)
    other = MonitorConfig.from_dict(base | {"project": "sales", "enabled": False})
    rows = [store.inventory_row(item, datetime.now(UTC)) for item in (own, other)]
    spark.table.return_value.select.return_value.limit.return_value.collect.return_value = rows
    return spark, rows, own


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "defect",
    [{"config_digest": "secret-value"}, {"enabled": True}, {"expected_interval_hours": 1.0}],
)
def test_foreign_inventory_mismatch_is_reported_only_in_scoped_jobs(
    shared_inventory, caplog, reverse, defect
):
    """A broken foreign control cannot stop local work or be trusted by the central runner."""
    from skyulf.integrations.databricks.jobs import serving_enrollment
    from skyulf.integrations.databricks.jobs.lifecycle import retraining_task
    from skyulf.integrations.databricks.jobs.monitoring import spark_monitoring_job as job
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    spark, rows, own = shared_inventory
    rows[1].update(defect)
    if reverse:
        rows.reverse()
    values = {"monitoring_project": "risk", "monitoring_environment": "test"}
    assert job.project_configs(spark, "ops.monitoring", values) == [own]
    assert retraining_task._current_configs(spark, "ops.monitoring", values) == {
        own.monitor_id: own
    }
    assert serving_enrollment._retire_previous(spark, "ops.monitoring", [own]) == []
    assert caplog.text.count("inconsistent foreign monitoring") == 3
    assert "secret-value" not in caplog.text and "sales" not in caplog.text
    with pytest.raises(ValueError, match="integrity"):
        store.load_enrolled_models(spark, "ops.monitoring")


@pytest.mark.parametrize(
    "defect",
    [
        "own",
        "project",
        "environment",
        "model_name",
        "model_catalog",
        "model_schema",
        "selection",
        "monitor_id",
        "json",
        "duplicate_key",
        "duplicate_id",
    ],
)
def test_project_inventory_fails_closed_for_ambiguous_or_local_rows(shared_inventory, defect):
    """A corrupt owner, duplicate identity or local control must still stop the entire read."""
    from skyulf.integrations.databricks.jobs.monitoring import spark_monitoring_job as job

    spark, rows, own = shared_inventory
    if defect == "own":
        rows[0]["config_digest"] = "invalid"
    elif defect == "duplicate_id":
        rows[1]["config_digest"] = "invalid"
        rows.append(rows[1].copy())
    elif defect == "json":
        rows[1]["config_json"] = "{"
    elif defect == "duplicate_key":
        rows[1]["config_json"] = '{"project":"risk",' + rows[1]["config_json"][1:]
    else:
        rows[1][defect] = "incorrect"
    values = {"monitoring_project": own.project, "monitoring_environment": own.environment}
    with pytest.raises(ValueError):
        job.project_configs(spark, "ops.monitoring", values)


def test_project_scope_preserves_snapshot_guards(shared_inventory):
    """No route may bypass inventory ownership or the global reader budget."""
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    spark, _, own = shared_inventory
    with pytest.raises(ValueError, match="identifiers"):
        store.load_project_monitors(spark, "ops.monitoring", own.environment, "")
    spark.table.assert_not_called()
    with pytest.raises(ValueError, match="limit"):
        store.load_project_monitors(
            spark, "ops.monitoring", own.environment, own.project, max_models=1
        )
    spark.sql.return_value.first.return_value = {"value": "foreign"}
    with pytest.raises(ValueError, match="ownership"):
        store.load_project_monitors(spark, "ops.monitoring", own.environment, own.project)


def test_project_monitoring_selects_only_its_enabled_environment(shared_inventory):
    """Sharing the physical store must not make one project's job observe another project's rows."""
    from skyulf.integrations.databricks.jobs.monitoring import spark_monitoring_job as job
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    spark, rows, own = shared_inventory
    for changes in ({"environment": "prod"}, {"model_name": "models.risk.other", "enabled": False}):
        rows.append(
            store.inventory_row(MonitorConfig.from_dict(own.payload() | changes), datetime.now(UTC))
        )
    selected = job.project_configs(
        spark,
        "ops.monitoring",
        {"monitoring_project": "risk", "monitoring_environment": "test"},
    )
    assert selected == [own]


@pytest.fixture
def native_store_namespace(delta_spark):
    """Isolate real store initialization and clean only this test's owned objects."""
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store
    from skyulf.integrations.databricks.shared._contracts import table_name

    catalog = os.environ.get("SKYULF_TEST_CATALOG", "spark_catalog")
    schema = f"skyulf_store_test_{uuid4().hex}"
    namespace = store.store_namespace(catalog, schema)
    assert not delta_spark.catalog.databaseExists(namespace)
    try:
        yield catalog, schema
    finally:
        if delta_spark.catalog.databaseExists(namespace):
            allowed = {
                "model_inventory",
                "monitoring_results",
                "performance_actions",
                "retraining_requests",
                *store.monitoring_views(namespace),
            }
            for item in delta_spark.catalog.listTables(namespace):
                if not item.isTemporary:
                    assert item.name in allowed
                    assert store.ensure_owned_object(delta_spark, f"{namespace}.{item.name}")
            delta_spark.sql(f"DROP SCHEMA {table_name(namespace)} CASCADE").collect()
            assert not delta_spark.catalog.databaseExists(namespace)


def test_native_two_projects_share_first_bootstrap_and_keep_distinct_inventory(
    delta_spark, native_store_namespace
):
    """Two fresh projects must create twelve shared objects and retain isolated enrollment identities."""
    from skyulf.integrations.databricks.jobs.monitoring.spark_monitoring_job import project_configs
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    namespace = store.ensure_monitoring_store(delta_spark, *native_store_namespace)
    entries = [
        MonitorConfig.from_dict(
            config().payload()
            | {"project": project, "execution_engine": "spark", "reference_namespace": namespace}
        )
        for project in ("risk", "sales")
    ]
    for entry in entries:
        assert store.ensure_monitoring_store(delta_spark, *native_store_namespace) == namespace
        store.enroll_monitor(delta_spark, namespace, entry)
    assert len(delta_spark.catalog.listTables(namespace)) == 12
    assert len(store.load_enrolled_models(delta_spark, namespace)) == 2
    for entry in entries:
        selected = project_configs(
            delta_spark,
            namespace,
            {"monitoring_project": entry.project, "monitoring_environment": entry.environment},
        )
        assert [item.monitor_id for item in selected] == [entry.monitor_id]


def test_native_concurrent_first_bootstrap_reuses_owned_objects(
    delta_spark, native_store_namespace
):
    """Simultaneous first use must retain one compatible store without replacing a winning creator's objects."""
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    start = Barrier(2)

    def concurrent_sql(statement):
        """Force both creators to reach each conditional DDL before either executes it."""
        if statement.startswith("CREATE "):
            start.wait(timeout=30)
        return delta_spark.sql(statement)

    concurrent = SimpleNamespace(
        sql=concurrent_sql,
        catalog=delta_spark.catalog,
        table=delta_spark.table,
        createDataFrame=delta_spark.createDataFrame,
    )

    def bootstrap():
        """Release both first-time callers against the same empty namespace."""
        return store.ensure_monitoring_store(concurrent, *native_store_namespace)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(bootstrap) for _ in range(2)]
        namespaces = [future.result() for future in as_completed(futures, timeout=180)]
    assert namespaces[0] == namespaces[1]
    objects = delta_spark.catalog.listTables(namespaces[0])
    assert len(objects) == 12
    assert all(
        store.ensure_owned_object(delta_spark, f"{namespaces[0]}.{item.name}") for item in objects
    )


def test_native_nullable_counts_preserve_zero_health_and_legacy_replays(
    delta_spark, native_store_namespace
):
    """Real Delta and health views must distinguish unknown counts without rewriting history."""
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    spark = delta_spark
    namespace = store.ensure_monitoring_store(spark, *native_store_namespace)
    now = datetime(2026, 10, 1, tzinfo=UTC)
    enrolled = MonitorConfig.from_dict(
        config().payload() | {"execution_engine": "spark", "reference_namespace": namespace}
    )
    zero_config = MonitorConfig.from_dict(enrolled.payload() | {"model_name": "models.risk.zero"})
    for entry in (enrolled, zero_config):
        store.enroll_monitor(spark, namespace, entry)
    legacy = store.result_row(enrolled, "2", now, now, now, {"status": "failed"}, {})
    legacy.update(dict.fromkeys(COUNT_COLUMNS, 0))
    store.persist_report(spark, namespace, legacy)
    retry = store.result_row(enrolled, "2", now, now, now, {"status": "failed"}, {})
    assert retry["report_id"] == legacy["report_id"]
    store.persist_report(spark, namespace, retry)
    later = now + timedelta(days=1)
    failed = store.result_row(enrolled, "2", later, now, later, {"status": "failed"}, {})
    zero = store.result_row(
        zero_config,
        "2",
        later,
        now,
        later,
        {"status": "no_data", **dict.fromkeys(COUNT_COLUMNS, 0)},
        {},
    )
    store.persist_report(spark, namespace, failed)
    store.persist_report(spark, namespace, zero)
    rows = {
        row.report_id: row.asDict()
        for row in spark.table(f"{namespace}.monitoring_results").collect()
    }
    assert len(rows) == 3
    assert all(rows[legacy["report_id"]][key] == 0 for key in COUNT_COLUMNS)
    assert all(rows[failed["report_id"]][key] is None for key in COUNT_COLUMNS)
    assert all(rows[zero["report_id"]][key] == 0 for key in COUNT_COLUMNS)
    assert json.loads(rows[failed["report_id"]]["report_json"]) == {"status": "failed"}
    summary = spark.sql(
        f"SELECT count(current_rows) AS measured, avg(current_rows) AS average "
        f"FROM {namespace}.monitoring_results WHERE report_id <> '{legacy['report_id']}'"
    ).first()
    assert summary.measured == 1 and summary.average == 0
    health = {
        row.model_name: row.asDict() for row in spark.table(f"{namespace}.current_health").collect()
    }
    assert health[enrolled.model_name]["health_status"] == "failed"
    assert health[enrolled.model_name]["current_rows"] is None
    assert health[zero_config.model_name]["health_status"] == "no_data"
    assert health[zero_config.model_name]["current_rows"] == 0
    latest = later + timedelta(days=1)
    policy_only = store.result_row(
        enrolled,
        "2",
        latest,
        later,
        latest,
        {"status": "no_data", "performance": {"status": "unavailable"}},
        {},
    )
    store.persist_report(spark, namespace, policy_only)
    selected = (
        spark.table(f"{namespace}.current_health")
        .where(f"model_name = '{enrolled.model_name}'")
        .first()
    )
    assert selected.report_id == failed["report_id"] and selected.current_rows is None


@pytest.mark.parametrize("operation", ["ensure_monitoring_store", "initialize_monitoring_store"])
def test_native_preprovisioned_store_accepts_requests_without_ddl(
    delta_spark, native_store_namespace, operation
):
    """Both setup paths must prepare real Delta requests that runtime can use without DDL."""
    from skyulf.integrations.databricks.lifecycle.retraining_requests import _RequestStore
    from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store

    catalog, schema = native_store_namespace
    namespace = getattr(store, operation)(delta_spark, catalog, schema)
    statements = []

    def runtime_sql(statement):
        """Reject setup SQL while executing metadata reads and writes on real Delta."""
        statements.append(statement)
        assert not statement.lstrip().upper().startswith(("CREATE", "ALTER", "DROP"))
        return delta_spark.sql(statement)

    runtime = SimpleNamespace(
        sql=runtime_sql,
        catalog=delta_spark.catalog,
        table=delta_spark.table,
        createDataFrame=delta_spark.createDataFrame,
    )
    assert store.ensure_monitoring_store(runtime, catalog, schema) == namespace
    requests = _RequestStore(runtime, namespace)
    row = {
        "row_id": "request:17:" + "a" * 64,
        "job_id": 17,
        "request_id": "a" * 64,
        "status": "intent",
        "evidence_json": '{"model_version":"2"}',
        "created_at_ms": 1000,
        "submitted_at_ms": None,
        "run_id": None,
    }
    requests.record(row)
    requests.record(row | {"evidence_json": '{"later":true}'})
    assert requests.read(row["row_id"]) == row
    assert sum(statement.startswith("MERGE") for statement in statements) == 2
