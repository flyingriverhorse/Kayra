"""Stable finite JSON identities shared by Databricks evidence contracts."""

import hashlib
import json
import math
from typing import Any, TypeGuard


def is_finite_json_number(value: Any) -> TypeGuard[int | float]:
    """Accept finite ordinary JSON numbers while rejecting booleans and overflow."""
    if type(value) not in {int, float}:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def finite_json_digest(value: Any) -> str:
    """Hash sorted compact ASCII-escaped JSON while rejecting nonfinite numbers."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
