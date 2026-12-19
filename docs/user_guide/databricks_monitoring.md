# Monitor deployed models

## When you need it

Monitoring checks models after they score. It compares production inputs with
the training population (drift and data quality), matches delayed outcomes to
saved predictions (performance), and can request guarded retraining. Results are
saved in one shared Delta store and shown on one shared dashboard. It works the
same for single-model, competition and model-set projects.

To train and score without monitoring, choose `monitoring: "false"` at setup.
With monitoring on, a blank schema selects `skyulf_monitoring`. See
[the setup questions](databricks_project_setup.md#monitoring-destination) and
[how the destination and enable flag interact](databricks_monitoring_setup.md#if-no-destination-is-set).

## How monitoring runs

```mermaid
flowchart LR
    A["score"] --> B["prepare_monitoring"]
    B --> C["monitor_model: Run Job"]
    C --> D["monitoring job: monitor_model"]
    D --> E["monitoring_report"]
    E --> F["evaluate_retraining"]
    F --> G["refresh_monitoring_dashboard (optional)"]
```

A successful score hands its receipt to the separate monitoring job. That job
measures and saves the evidence, shows it in `monitoring_report`, and applies
any retraining policy you enabled. The dashboard refresh task exists only after
you configure it. The monitoring job also has its own schedule, which starts
paused, to revisit delayed outcomes without a new score. Monitoring runs only in
shared production-mode targets; personal development targets skip it unless they
opt in to their own separate store.

## What monitoring reads and writes

![Monitoring inputs, checks and retraining](../assets/diagrams/databricks/monitoring_loop.svg)

[Editable draw.io source](../assets/diagrams/databricks/monitoring_loop.drawio)

Monitoring compares production inputs with the training rows saved in the model's MLflow run,
and measures performance once delayed labels arrive. Every result goes to the shared monitoring
store that the dashboard reads; the Bundle does not create a SQL alert. Retraining is requested
only for drift with `on_drift=retrain` or a performance policy in `retrain` mode, and only when
the cooldown and new-data guards pass.

## Read in this order

1. [Set up the monitoring store](databricks_monitoring_setup.md): destination,
   owned tables and views, permissions.
2. [Enroll models and run monitoring](databricks_monitoring_enrollment.md):
   automatic enrollment, training references, the schedule.
3. [Match delayed labels](databricks_monitoring_labels.md): the label table
   needed for performance.
4. [Drift and data quality](databricks_drift.md): thresholds, statuses, charts.
5. [Performance loss](databricks_performance.md): policies, windows, baselines.
6. [Guarded retraining](databricks_retraining.md): drift and performance
   triggers and their shared guards.
7. [Shared dashboard](databricks_monitoring_dashboard.md): connect, own and
   read the dashboard.
8. [Serving monitoring](databricks_serving_monitoring.md): enroll endpoints and
   read the Online serving page.

## Common errors and fixes

| Symptom | Fix |
| --- | --- |
| Train or score fails with `Set both monitoring_catalog and monitoring_schema.` | Set both names, or turn monitoring off; see [store setup](databricks_monitoring_setup.md#if-no-destination-is-set). |
| Scoring succeeds but nothing is monitored | Check `monitoring_enabled` for the target and that it is a shared production-mode target. |
| The dashboard shows old results | Run monitoring first; a dashboard refresh only rereads saved evidence. |
