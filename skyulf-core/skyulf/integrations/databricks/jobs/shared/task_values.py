"""Validate a notebook's complete handoff before publishing its first value."""

import json
from typing import Any


def publish_task_values(dbutils: Any, values: dict[str, Any]) -> None:
    """Validate each JSON envelope separately, then write in caller-specified order."""
    for key, value in values.items():
        # JSON strings are quoted and escaped again by the task service.
        if len(json.dumps(value, allow_nan=False).encode()) > 48 * 1024:
            raise ValueError(f"{key} exceeds the 48 KiB task-value limit.")
    for key, value in values.items():
        dbutils.jobs.taskValues.set(key=key, value=value)
