"""Bounded local artifact reads and portable bundle storage."""

import json
import os
from pathlib import Path
from typing import Any

from ..core.execution import ExecutionOptions
from ..core.portable_state import _bad_constant, _unique_object
from ._manifest import BundleManifest


def write_payloads(path: str | Path, metadata: bytes, payloads: dict[str, bytes]) -> None:
    """Write a manifest and the format's fixed payloads without replacing an artifact."""
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=False)
    for name, content in (("manifest.json", metadata), *payloads.items()):
        with (destination / name).open("xb") as stream:
            stream.write(content)


def parse_manifest(metadata: str | bytes, kind: str) -> dict[str, Any]:
    """Reject duplicate keys, nonstandard JSON constants and non-integer versions."""
    document = json.loads(metadata, object_pairs_hook=_unique_object, parse_constant=_bad_constant)
    if type(document) is not dict or type(document.get("format_version")) is not int:
        raise ValueError(f"Invalid {kind} format_version.")
    return document


def read_bounded(path: Path, limit: int, bundle_budget: str | None = None) -> bytes:
    """Bound allocation by the open file's size and reject growth during the read."""
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size <= limit:
            payload = stream.read(size + 1)
            if len(payload) != size:
                raise ValueError(f"Artifact {path.name} changed size during read.")
            return payload
    if bundle_budget is not None:
        raise ValueError(f"Bundle {path.name} exceeds {bundle_budget}.")
    raise ValueError(f"Local artifact {path.name} exceeds the size limit.")


def read_payloads(
    path: str | Path, options: ExecutionOptions
) -> tuple[BundleManifest, bytes, bytes]:
    """Validate metadata before reading model bytes or invoking the trusted pickle loader."""
    source = Path(path)
    metadata = read_bounded(source / "manifest.json", options.state_max_bytes, "state_max_bytes")
    parse_manifest(metadata.decode("utf-8"), "bundle manifest")
    manifest = BundleManifest.model_validate_json(metadata)
    state_limit = options.state_max_bytes - len(metadata)
    if state_limit <= 0:
        raise ValueError("Bundle metadata leaves no state_max_bytes budget for FE.")
    features = read_bounded(source / "features.json", state_limit, "state_max_bytes")
    model = read_bounded(source / "model.pkl", options.model_max_bytes, "model_max_bytes")
    return manifest, features, model
