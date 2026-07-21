"""Semantic, but not owner-frozen, ET focal-plane registry identity.

The identity intentionally binds only inputs that can change coordinate
semantics: the required registry CSV payload, ``ETCoordConfig``, and the
coordinate-transform implementation.  It deliberately excludes repository
documentation and the absolute registry path from the digest.

``candidate_pending_owner_freeze`` is a hard-coded status.  Consumers may use
the manifest for provenance and reproducibility checks, but must not treat it
as an owner-approved science baseline.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .config import ETCoordConfig
from .registry import _required_csv_files, _resolve_data_dir


SEMANTIC_REGISTRY_IDENTITY_SCHEMA_ID = "et_coord.semantic_registry_identity.v1"
SEMANTIC_REGISTRY_IDENTITY_SCHEMA_VERSION = 1
SEMANTIC_REGISTRY_FREEZE_STATUS = "candidate_pending_owner_freeze"
REGISTRY_SEMANTIC_ALGORITHM_REVISION = "et_coord.transform_algorithm.v1"

# These modules implement the loaded registry and all focal/field/pixel/sky
# transforms.  Hashing their source makes a code change visible even when the
# input CSV bytes and ETCoordConfig stay unchanged.
_SEMANTIC_ALGORITHM_SOURCE_FILES = (
    "config.py",
    "focal_field.py",
    "focal_pixel.py",
    "geometry.py",
    "models.py",
    "registry.py",
    "sky_patch.py",
    "transform.py",
    "validators.py",
)


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size_bytes = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size_bytes += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size_bytes


def _canonical_value(value: Any) -> Any:
    """Return a JSON-safe canonical representation for semantic hashing."""

    if isinstance(value, Mapping):
        return {
            str(key): _canonical_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("registry semantic configuration must be finite")
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported semantic configuration value: {type(value)!r}")


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        _canonical_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _algorithm_manifest() -> dict[str, Any]:
    package_dir = Path(__file__).resolve().parent
    source_files: list[dict[str, Any]] = []
    for relative_path in _SEMANTIC_ALGORITHM_SOURCE_FILES:
        path = package_dir / relative_path
        sha256, size_bytes = _sha256_file(path)
        source_files.append(
            {
                "path": relative_path,
                "sha256": sha256,
                "size_bytes": size_bytes,
            }
        )

    payload = {
        "revision": REGISTRY_SEMANTIC_ALGORITHM_REVISION,
        "source_files": source_files,
    }
    return {
        "schema_id": "et_coord.registry_algorithm_identity.v1",
        **payload,
        "sha256": hashlib.sha256(_canonical_json_bytes(payload)).hexdigest(),
    }


def _required_csv_manifest(
    data_dir: Path,
    config: ETCoordConfig,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for role, relative_path in sorted(_required_csv_files(config).items()):
        path = data_dir / relative_path
        sha256, size_bytes = _sha256_file(path)
        entries.append(
            {
                "role": role,
                "path": Path(relative_path).as_posix(),
                "sha256": sha256,
                "size_bytes": size_bytes,
            }
        )
    return entries


def semantic_registry_manifest(
    data_dir: str | Path,
    config: ETCoordConfig | None = None,
) -> dict[str, Any]:
    """Build the candidate semantic identity for an ET coordinate registry.

    The result is JSON serializable.  Its ``sha256`` is deliberately independent
    of README files and the local absolute path, while binding the required CSV
    bytes, every ``ETCoordConfig`` field, and the coordinate algorithm source
    identity.  The returned manifest always remains
    ``candidate_pending_owner_freeze``.
    """

    effective_config = config or ETCoordConfig()
    resolved_data_dir = _resolve_data_dir(data_dir, effective_config)
    required_csv_files = _required_csv_manifest(resolved_data_dir, effective_config)
    config_manifest = _canonical_value(asdict(effective_config))
    algorithm = _algorithm_manifest()

    semantic_payload = {
        "schema_id": SEMANTIC_REGISTRY_IDENTITY_SCHEMA_ID,
        "schema_version": SEMANTIC_REGISTRY_IDENTITY_SCHEMA_VERSION,
        "freeze_status": SEMANTIC_REGISTRY_FREEZE_STATUS,
        "required_csv_files": required_csv_files,
        "config": config_manifest,
        "algorithm": algorithm,
    }
    return {
        **semantic_payload,
        "owner_approval_required": True,
        "registry_data_dir": str(resolved_data_dir),
        "sha256": hashlib.sha256(_canonical_json_bytes(semantic_payload)).hexdigest(),
    }


def semantic_registry_identity(
    data_dir: str | Path,
    config: ETCoordConfig | None = None,
) -> dict[str, Any]:
    """Return :func:`semantic_registry_manifest` for provenance consumers."""

    return semantic_registry_manifest(data_dir, config)


__all__ = [
    "REGISTRY_SEMANTIC_ALGORITHM_REVISION",
    "SEMANTIC_REGISTRY_FREEZE_STATUS",
    "SEMANTIC_REGISTRY_IDENTITY_SCHEMA_ID",
    "SEMANTIC_REGISTRY_IDENTITY_SCHEMA_VERSION",
    "semantic_registry_identity",
    "semantic_registry_manifest",
]
