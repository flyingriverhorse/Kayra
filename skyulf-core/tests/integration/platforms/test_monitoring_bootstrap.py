"""Producer projects provision one shared store and reuse it without owner-only DDL."""

import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_monitoring_model_set import component
from test_monitoring_registration import settings, workflow

from skyulf.integrations.databricks.lifecycle.retraining_requests import REQUEST_SCHEMA
from skyulf.integrations.databricks.observability.monitoring import monitoring_store as store
from skyulf.integrations.databricks.observability.monitoring.performance.performance_actions import (
    ACTION_SCHEMA,
)


class StoreSpark:
    """Model object creation, metadata reads and enrollment writes without a cluster."""

    def __init__(self):
        """Start with no shared namespace objects."""
        self.objects = {}
        self.statements = []
        self.catalog = SimpleNamespace(
            tableExists=lambda name: name in self.objects, dropTempView=lambda name: None
        )
        self.race_owner = None
        self.control = None

    def createDataFrame(self, rows, schema):
        """Keep schema comparisons exact and support the real typed merge path."""
        return SimpleNamespace(
            schema=SimpleNamespace(simpleString=lambda: schema),
            createOrReplaceTempView=lambda name: None,
        )

    def table(self, name):
        """Provide an empty inventory after the first scheduled bootstrap."""
        frame = Mock()
        frame.schema.simpleString.return_value = self.objects[name]["schema"]
        frame.select.return_value.limit.return_value.collect.return_value = []
        frame.where.return_value.limit.return_value.collect.side_effect = lambda: (
            [] if self.control is None else [dict(self.control)]
        )
        return frame

    def sql(self, statement, args=None):
        """Record DDL and simulate another creator winning CREATE IF NOT EXISTS."""
        self.statements.append(statement)
        result = Mock()
        result.collect.return_value = []
        if statement.startswith("DESCRIBE DETAIL"):
            result.first.return_value = {"format": "delta", "id": "control-table-id"}
        elif args is not None and "retraining_requests" in statement:
            self._control_statement(statement, args)
        elif statement.startswith("SHOW TBLPROPERTIES"):
            match = re.search(r"SHOW TBLPROPERTIES ([^ ]+)", statement)
            assert match is not None, "Property inspection must identify a concrete object"
            name = match[1].replace("`", "")
            key = "owner" if store.PROPERTY in statement else "isolation"
            result.first.return_value = {"value": self.objects[name].get(key)}
        elif statement.startswith(("CREATE TABLE", "CREATE VIEW")):
            match = re.search(r"IF NOT EXISTS ([^ ]+)", statement)
            assert match is not None, "Bootstrap must use conditional object creation"
            name = match[1].replace("`", "")
            schema = (
                statement.split(" (", 1)[1].split(") USING", 1)[0] if " (" in statement else "view"
            )
            self.objects.setdefault(
                name,
                {
                    "schema": schema,
                    "owner": self.race_owner or store.OWNER,
                    "isolation": "Serializable",
                },
            )
        return result

    def _control_statement(self, statement, args):
        """Model the guard's conditional control row without replacing production admission."""
        if statement.startswith("MERGE"):
            assert self.control is None or self.control["status"] == "free"
            self.control = {
                "row_id": "control:reference_mutation",
                "job_id": None,
                "request_id": args["owner"],
                "status": "held",
                "evidence_json": args["evidence"],
                "created_at_ms": args["created_at"],
                "submitted_at_ms": None,
                "run_id": None,
            }
        else:
            assert self.control is not None and self.control["request_id"] == args["owner"]
            self.control.update(status="free", request_id=None)


def ensure(spark):
    """Exercise the production bootstrap API once it is installed."""
    operation = getattr(store, "ensure_monitoring_store", None)
    assert callable(operation), "Producer bootstrap API is missing"
    return operation(spark, "ops", "monitoring")


def existing_store():
    """Represent a compatible shared store owned by another project principal."""
    spark = StoreSpark()
    schemas = {
        "model_inventory": store.INVENTORY_SCHEMA,
        "monitoring_results": store.RESULT_SCHEMA,
        "performance_actions": ACTION_SCHEMA,
        "retraining_requests": REQUEST_SCHEMA,
        **dict.fromkeys(store.monitoring_views("ops.monitoring"), "view"),
    }
    spark.objects = {
        f"ops.monitoring.{name}": {"schema": ddl, "owner": store.OWNER, "isolation": "Serializable"}
        for name, ddl in schemas.items()
    }
    return spark


def mutations(spark):
    """Exclude read-only metadata inspection from the side-effect assertions."""
    return [sql for sql in spark.statements if not sql.startswith(("SHOW", "DESCRIBE"))]


def test_fresh_store_is_created_once_and_second_producer_needs_no_ddl():
    """Two model projects must share twelve objects without replacing each other's views."""
    spark = StoreSpark()
    assert ensure(spark) == "ops.monitoring"
    assert len(spark.objects) == 12
    assert not any("REPLACE" in sql or "ALTER" in sql for sql in mutations(spark))
    spark.statements.clear()
    assert ensure(spark) == "ops.monitoring"
    assert mutations(spark) == []


def test_bootstrap_prepares_retraining_requests_before_runtime_use():
    """The first automatic request must reuse owner-provisioned storage without CREATE access."""
    from skyulf.integrations.databricks.lifecycle.retraining_requests import (
        REQUEST_SCHEMA,
        _RequestStore,
    )

    spark = StoreSpark()
    ensure(spark)
    name = "ops.monitoring.retraining_requests"
    assert name in spark.objects
    assert spark.objects[name]["schema"] == REQUEST_SCHEMA
    assert spark.objects[name]["isolation"] == "Serializable"
    spark.statements.clear()
    requests = _RequestStore(spark, "ops.monitoring")
    assert requests.name == name
    assert mutations(spark) == []


def test_partial_store_creates_only_missing_objects():
    """An additive bootstrap cannot require ownership of already compatible shared views."""
    spark = existing_store()
    del spark.objects["ops.monitoring.metric_history"]
    ensure(spark)
    ddl = mutations(spark)
    assert len([sql for sql in ddl if sql.startswith("CREATE VIEW")]) == 1
    assert all("REPLACE" not in sql and "CREATE TABLE" not in sql for sql in ddl)


@pytest.mark.parametrize("operation", ["ensure_monitoring_store", "initialize_monitoring_store"])
@pytest.mark.parametrize("defect", ["owner", "schema"])
def test_retraining_table_preflight_refuses_incompatible_storage(operation, defect):
    """An unrelated or incompatible request table must block setup before sibling DDL."""
    spark = existing_store()
    spark.objects["ops.monitoring.retraining_requests"][defect] = "incompatible"
    with pytest.raises(ValueError, match="ownership|schema differs"):
        getattr(store, operation)(spark, "ops", "monitoring")
    assert mutations(spark) == []


def test_existing_retraining_table_requires_serializable_isolation():
    """Runtime bootstrap must refuse a weak gate instead of changing owner-managed storage."""
    spark = existing_store()
    spark.objects["ops.monitoring.retraining_requests"]["isolation"] = "WriteSerializable"
    with pytest.raises(ValueError, match="Retraining requests require Serializable"):
        ensure(spark)
    assert mutations(spark) == []


def test_old_store_adds_only_retraining_requests():
    """An owner can add the request gate without replacing any existing monitoring data."""
    spark = existing_store()
    del spark.objects["ops.monitoring.retraining_requests"]
    ensure(spark)
    ddl = mutations(spark)
    tables = [sql for sql in ddl if sql.startswith("CREATE TABLE")]
    assert len(tables) == 1 and "retraining_requests" in tables[0]
    assert "'delta.isolationLevel' = 'Serializable'" in tables[0]
    assert not any("CREATE VIEW" in sql or "ALTER" in sql or "REPLACE" in sql for sql in ddl)


def test_old_store_adds_only_investigation_views():
    """Old stores upgrade additively while preserving original tables and views."""
    spark = existing_store()
    for name in ("monitoring_issues", "model_version_details"):
        del spark.objects[f"ops.monitoring.{name}"]
    ensure(spark)
    ddl = mutations(spark)
    assert len([sql for sql in ddl if sql.startswith("CREATE VIEW")]) == 2
    assert all("REPLACE" not in sql and "CREATE TABLE" not in sql for sql in ddl)


@pytest.mark.parametrize("defect", ["foreign", "schema", "actions_schema", "isolation"])
def test_incompatible_existing_store_fails_before_any_ddl(defect):
    """Missing sibling objects must not permit writes before all compatibility checks pass."""
    spark = existing_store()
    del spark.objects["ops.monitoring.metric_history"]
    name = "performance_actions" if defect == "actions_schema" else "model_inventory"
    key = {
        "foreign": "owner",
        "schema": "schema",
        "actions_schema": "schema",
        "isolation": "isolation",
    }[defect]
    spark.objects[f"ops.monitoring.{name}"][key] = "incompatible"
    with pytest.raises(ValueError):
        ensure(spark)
    assert mutations(spark) == []


def _create_race(monkeypatch, error, *, name="model_inventory", defect=None):
    """Raise a DDL error after a concurrent creator wins or fails to register a table."""
    spark = existing_store()
    full_name = f"ops.monitoring.{name}"
    del spark.objects[full_name]
    execute = spark.sql

    def race(statement):
        """Keep normal schema creation and metadata inspection on the real bootstrap path."""
        result = execute(statement)
        if statement.startswith(("CREATE TABLE", "CREATE VIEW")):
            if defect == "absent":
                del spark.objects[full_name]
            elif defect:
                spark.objects[full_name][defect] = "incorrect"
            raise error
        return result

    monkeypatch.setattr(spark, "sql", race)
    return spark


@pytest.mark.parametrize("kind", ["getCondition", "getErrorClass", "java", "connect", "spark4"])
def test_concurrent_protocol_change_reuses_verified_table(monkeypatch, kind):
    """A competing first Delta commit can raise despite IF NOT EXISTS."""
    error = RuntimeError()
    if kind == "java":
        java = Mock()
        java.getClass.return_value.getName.return_value = (
            "io.delta.exceptions.ProtocolChangedException"
        )
        monkeypatch.setattr(error, "java_exception", java, raising=False)
    elif kind in {"connect", "spark4"}:
        error = type(
            "ProtocolChangedException", (Exception,), {"__module__": "delta.connect.exceptions"}
        )()
        if kind == "spark4":
            # The deprecated fallback raises if FutureWarning is treated as an error.
            legacy = Mock(side_effect=FutureWarning("Use getCondition"))
            monkeypatch.setattr(error, "getCondition", lambda: None, raising=False)
            monkeypatch.setattr(error, "getErrorClass", legacy, raising=False)
    else:
        setattr(error, kind, lambda: "DELTA_PROTOCOL_CHANGED")
    spark = _create_race(monkeypatch, error)
    assert ensure(spark) == "ops.monitoring"
    assert len(mutations(spark)) == 2  # One schema and one table, no DDL retry.


@pytest.mark.parametrize("defect", ["absent", "owner", "schema", "isolation"])
@pytest.mark.parametrize(
    "condition", ["DELTA_PROTOCOL_CHANGED", "DELTA_CREATE_TABLE_WITH_NON_EMPTY_LOCATION"]
)
def test_create_conflict_requires_a_compatible_winner(monkeypatch, defect, condition):
    """A failed first commit never excuses missing, foreign, or incompatible storage."""
    error = RuntimeError()
    monkeypatch.setattr(error, "getCondition", lambda: condition, raising=False)
    spark = _create_race(monkeypatch, error, defect=defect)
    sleep = Mock()
    monkeypatch.setattr(store, "time", SimpleNamespace(sleep=sleep))
    with pytest.raises(RuntimeError if defect == "absent" else ValueError) as caught:
        ensure(spark)
    if defect == "absent":
        assert caught.value is error
        assert sleep.call_count == 3
    else:
        sleep.assert_not_called()
    assert len(mutations(spark)) == 2


@pytest.mark.parametrize(
    "condition", ["DELTA_PROTOCOL_CHANGED", "DELTA_CREATE_TABLE_WITH_NON_EMPTY_LOCATION"]
)
def test_create_conflict_waits_for_winner_to_appear_in_catalog(monkeypatch, condition):
    """The first Delta commit can precede catalog visibility without requiring another DDL."""
    error = RuntimeError()
    monkeypatch.setattr(error, "getCondition", lambda: condition, raising=False)
    spark = _create_race(monkeypatch, error, defect="absent")
    name = "ops.monitoring.model_inventory"
    winner = existing_store().objects[name]
    sleep = Mock(side_effect=lambda delay: spark.objects.update({name: winner}))
    monkeypatch.setattr(store, "time", SimpleNamespace(sleep=sleep))
    assert ensure(spark) == "ops.monitoring"
    sleep.assert_called_once()
    assert len(mutations(spark)) == 2


@pytest.mark.parametrize(
    ("name", "condition"),
    [
        ("metric_history", "DELTA_PROTOCOL_CHANGED"),
        ("metric_history", "DELTA_CREATE_TABLE_WITH_NON_EMPTY_LOCATION"),
        ("model_inventory", "DELTA_CREATE_TABLE_WITH_NON_EMPTY_LOCATION.OTHER"),
        ("model_inventory", "DELTA_PROTOCOL_CHANGED.OTHER"),
        ("model_inventory", None),
    ],
)
def test_create_race_preserves_unrelated_errors_and_views(monkeypatch, name, condition):
    """An error message containing the Delta code cannot authorize adoption."""
    error = RuntimeError("[DELTA_PROTOCOL_CHANGED]")
    monkeypatch.setattr(error, "getCondition", lambda: condition, raising=False)
    spark = _create_race(monkeypatch, error, name=name)
    with pytest.raises(RuntimeError) as caught:
        ensure(spark)
    assert caught.value is error


def test_concurrent_foreign_creation_is_rejected_before_enrollment():
    """A CREATE IF NOT EXISTS race must not relabel or populate an unrelated table."""
    spark = StoreSpark()
    spark.race_owner = "another.owner"
    with pytest.raises(ValueError, match="ownership"):
        ensure(spark)
    assert not any(sql.startswith(("ALTER", "MERGE")) for sql in mutations(spark))


@pytest.mark.parametrize("layout", ["single_model", "model_competition"])
def test_scoring_producer_bootstraps_before_first_inventory_merge(layout):
    """Both producer layouts must work without a separate monitoring deployment."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_registration import (
        register_scoring_monitor,
    )

    spark = StoreSpark()
    payload = {
        "result": {"selected_model_name": "models.risk.model", "selected_model_version": "2"}
    }
    result = register_scoring_monitor(spark, workflow(training_layout=layout), settings(), payload)
    assert result is not None
    assert result["inventory_table"] == "ops.monitoring.model_inventory"
    assert len(spark.objects) == 12
    assert any(sql.startswith("MERGE") and "model_inventory" in sql for sql in mutations(spark))
    assert spark.control is not None
    assert spark.control["status"] == "free"


def test_existing_shared_store_accepts_producer_without_creation_or_replacement():
    """A second project needs enrollment write access without becoming the view owner."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_registration import (
        register_scoring_monitor,
    )

    spark = existing_store()
    payload = {
        "result": {"selected_model_name": "models.risk.model", "selected_model_version": "2"}
    }
    register_scoring_monitor(spark, workflow(), settings(), payload)
    assert len(mutations(spark)) == 3
    assert mutations(spark)[1].startswith("MERGE")
    assert "model_inventory" in mutations(spark)[1]
    assert spark.control is not None
    assert spark.control["status"] == "free"


@pytest.mark.parametrize("changes", [{"monitoring_deployment_mode": "development"}, {}])
def test_unconfigured_or_development_producer_never_provisions(changes):
    """An inactive producer must not acquire accidental central storage dependencies."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_registration import (
        register_scoring_monitor,
    )

    spark = StoreSpark()
    assert register_scoring_monitor(spark, {}, changes, {}) is None
    assert spark.statements == []


def test_activation_bootstraps_before_first_inventory_merge(monkeypatch):
    """The activated version must appear before its first scoring run."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_registration import (
        register_deployed_monitor,
    )
    from skyulf.integrations.databricks.observability.monitoring.spark import (
        spark_monitoring_reference,
    )

    prepare = Mock()
    monkeypatch.setattr(spark_monitoring_reference, "prepare_spark_monitoring_reference", prepare)
    spark = StoreSpark()
    payload = {
        "action": "approve",
        "result": {"kind": "promotion", "model_name": "models.risk.model", "new_version": "2"},
    }
    result = register_deployed_monitor(
        spark, workflow(), settings(), payload, activation_started_ms=123
    )
    assert prepare.call_count == 1
    assert result is not None
    assert result["inventory_table"] == "ops.monitoring.model_inventory"
    assert len(spark.objects) == 12


@pytest.mark.parametrize("invalid", ["activation", "version", "settings", "receipt"])
def test_invalid_activation_never_bootstraps(invalid):
    """All lifecycle validation must precede provisioning a new central namespace."""
    from skyulf.integrations.databricks.observability.monitoring.monitoring_registration import (
        register_deployed_monitor,
    )

    spark = StoreSpark()
    values = (
        settings(monitoring_drift_thresholds='{"psi": 0}') if invalid == "settings" else settings()
    )
    receipt = {"kind": "promotion", "model_name": "models.risk.model", "new_version": "2"}
    if invalid == "version":
        receipt["new_version"] = "bad"
    if invalid == "receipt":
        receipt["model_name"] = "other.risk.model"
    with pytest.raises(ValueError):
        register_deployed_monitor(
            spark,
            workflow(),
            values,
            {"action": "approve", "result": receipt},
            activation_started_ms=0 if invalid == "activation" else 123,
        )
    assert mutations(spark) == []


@pytest.mark.parametrize("invalid_second", [False, True])
def test_model_set_validates_all_components_before_shared_bootstrap(invalid_second):
    """A malformed later component cannot leave behind a partially enrolled model set."""
    from skyulf.integrations.databricks.model_sets.monitoring_model_set import register_set_monitors

    spark = StoreSpark()
    parent = {"model_name": "models.risk.set", "prediction_table": "outputs.risk.set_scores"}
    resolved = SimpleNamespace(name=parent["model_name"], version="9")
    artifact = SimpleNamespace(
        manifest=SimpleNamespace(
            components=[
                component("revenue", "2"),
                component("cost", "bad" if invalid_second else "4"),
            ]
        )
    )
    if invalid_second:
        with pytest.raises(ValueError):
            register_set_monitors(spark, workflow(), settings(), parent, resolved, artifact)
        assert mutations(spark) == []
    else:
        result = register_set_monitors(spark, workflow(), settings(), parent, resolved, artifact)
        assert result is not None
        assert len(result["configs"]) == 2
        assert (
            len(
                [
                    sql
                    for sql in mutations(spark)
                    if sql.startswith("MERGE") and "model_inventory" in sql
                ]
            )
            == 2
        )
        assert spark.control is not None
        assert spark.control["status"] == "free"


def test_fresh_scheduled_project_creates_empty_store_without_models():
    """An enabled schedule must succeed before the first producer activation."""
    from skyulf.integrations.databricks.jobs.monitoring.spark_monitoring_job import (
        run_project_monitoring_notebook,
    )

    spark = StoreSpark()
    dbutils = Mock()
    dbutils.widgets.getAll.return_value = settings()
    assert run_project_monitoring_notebook(spark, dbutils) == {"status": "no_active_models"}
    assert len(spark.objects) == 12


@pytest.mark.parametrize(
    "changes",
    [
        {"monitoring_deployment_mode": "development", "monitoring_enabled": "false"},
        {"monitoring_enabled": "false"},
    ],
)
def test_inactive_schedule_does_not_bootstrap(changes):
    """A paused schedule or development target must never create shared infrastructure."""
    from skyulf.integrations.databricks.jobs.monitoring.spark_monitoring_job import (
        run_project_monitoring_notebook,
    )

    spark = StoreSpark()
    dbutils = Mock()
    dbutils.widgets.getAll.return_value = settings(**changes)
    assert run_project_monitoring_notebook(spark, dbutils) == {"status": "disabled"}
    assert spark.statements == []


@pytest.mark.parametrize(
    "changes",
    [
        {"monitoring_environment": ""},
        {"monitoring_project": "invalid project"},
        {"as_of": "not-a-time"},
        {"as_of": "2026-10-05T00:00:00"},
        {"monitoring_revisit_windows": "0"},
        {"monitoring_revisit_windows": "101"},
        {"monitoring_action": "invalid"},
        {"monitoring_request": "invalid-json"},
        {"monitoring_request": '{"namespace": "other.store"}'},
    ],
)
def test_invalid_schedule_or_request_never_bootstraps(changes):
    """Bad schedule settings and foreign scoring receipts cannot provision shared objects."""
    from skyulf.integrations.databricks.jobs.monitoring.spark_monitoring_job import (
        run_project_monitoring_notebook,
    )

    spark = StoreSpark()
    dbutils = Mock()
    dbutils.widgets.getAll.return_value = settings(**changes)
    with pytest.raises(ValueError):
        run_project_monitoring_notebook(spark, dbutils)
    assert mutations(spark) == []


@pytest.mark.parametrize("raw", ["null", "[]", '"receipt"', "123", "true"])
def test_non_object_request_cannot_be_treated_as_scheduled_observation(raw):
    """Only an absent receipt authorizes the scheduled bootstrap path."""
    from skyulf.integrations.databricks.jobs.monitoring.spark_monitoring_job import (
        run_project_monitoring_notebook,
    )

    spark = StoreSpark()
    dbutils = Mock()
    dbutils.widgets.getAll.return_value = settings(monitoring_request=raw)
    with pytest.raises(ValueError, match="object"):
        run_project_monitoring_notebook(spark, dbutils)
    assert mutations(spark) == []
