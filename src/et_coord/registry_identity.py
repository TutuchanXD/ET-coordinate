"""Runtime-verifiable ET focal-plane semantic identity and owner attestation.

The stable semantic-content digest binds only inputs that can change coordinate
semantics: the required registry CSV payload, ``ETCoordConfig``, and the
coordinate-transform implementation.  Governance fields, repository
documentation, and the absolute registry path are deliberately excluded.

The bundled owner attestation approves exactly one semantic-content digest.  It
is a declarative project decision record, not a cryptographic signature.  At
runtime, verification recomputes the semantic-content digest and the historical
candidate identity, checks the attestation record digest, and requires the
record to match the one bundled with this trusted package distribution.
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
SEMANTIC_REGISTRY_CANDIDATE_FREEZE_STATUS = "candidate_pending_owner_freeze"
SEMANTIC_REGISTRY_OWNER_FROZEN_STATUS = "owner_frozen"
# Compatibility name for callers that describe the approved default registry.
SEMANTIC_REGISTRY_FREEZE_STATUS = SEMANTIC_REGISTRY_OWNER_FROZEN_STATUS
REGISTRY_SEMANTIC_ALGORITHM_REVISION = "et_coord.transform_algorithm.v1"

SEMANTIC_REGISTRY_OWNER_ATTESTATION_SCHEMA_ID = (
    "et_coord.semantic_registry_owner_attestation.v1"
)
SEMANTIC_REGISTRY_OWNER_ATTESTATION_SCHEMA_VERSION = 1
SEMANTIC_REGISTRY_OWNER_ATTESTATION_VERIFICATION_SCHEMA_ID = (
    "et_coord.semantic_registry_owner_attestation_verification.v1"
)
SEMANTIC_REGISTRY_OWNER_ATTESTATION_VERIFICATION_SCHEMA_VERSION = 1
SEMANTIC_REGISTRY_OWNER_ROLE = "ET science/project owner"
SEMANTIC_REGISTRY_OWNER_DECISION_DATE = "2026-07-22"
SEMANTIC_REGISTRY_APPROVED_CONTENT_SHA256 = (
    "649fc99bbdc960d036d3da5865b045048d272de36bd20008d21660af01ce2fa4"
)
SEMANTIC_REGISTRY_PREVIOUS_CANDIDATE_SHA256 = (
    "19b3312a6528fcec2b481aea11ecdb5df9b2aa8408db7372897a3fb990545782"
)
SEMANTIC_REGISTRY_ATTESTATION_VERIFICATION_METHOD = (
    "runtime_semantic_content_sha256_equality"
)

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


def _semantic_content(
    data_dir: str | Path,
    config: ETCoordConfig | None = None,
) -> tuple[dict[str, Any], Path]:
    effective_config = config or ETCoordConfig()
    resolved_data_dir = _resolve_data_dir(data_dir, effective_config)
    payload = {
        "schema_id": SEMANTIC_REGISTRY_IDENTITY_SCHEMA_ID,
        "schema_version": SEMANTIC_REGISTRY_IDENTITY_SCHEMA_VERSION,
        "required_csv_files": _required_csv_manifest(
            resolved_data_dir,
            effective_config,
        ),
        "config": _canonical_value(asdict(effective_config)),
        "algorithm": _algorithm_manifest(),
    }
    return payload, resolved_data_dir


def _semantic_content_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _candidate_identity_sha256(payload: Mapping[str, Any]) -> str:
    candidate_payload = {
        **payload,
        "freeze_status": SEMANTIC_REGISTRY_CANDIDATE_FREEZE_STATUS,
    }
    return hashlib.sha256(_canonical_json_bytes(candidate_payload)).hexdigest()


def _owner_attestation_payload() -> dict[str, Any]:
    return {
        "schema_id": SEMANTIC_REGISTRY_OWNER_ATTESTATION_SCHEMA_ID,
        "schema_version": SEMANTIC_REGISTRY_OWNER_ATTESTATION_SCHEMA_VERSION,
        "decision": "approve_owner_freeze",
        "decision_date": SEMANTIC_REGISTRY_OWNER_DECISION_DATE,
        "owner_role": SEMANTIC_REGISTRY_OWNER_ROLE,
        "semantic_content_sha256": SEMANTIC_REGISTRY_APPROVED_CONTENT_SHA256,
        "previous_candidate_identity_sha256": (
            SEMANTIC_REGISTRY_PREVIOUS_CANDIDATE_SHA256
        ),
        "verification_method": SEMANTIC_REGISTRY_ATTESTATION_VERIFICATION_METHOD,
        "cryptographic_signature": False,
        "trust_boundary": (
            "declarative decision record bundled with a trusted package "
            "distribution; it does not authenticate a person or signing key"
        ),
    }


def semantic_registry_content_manifest(
    data_dir: str | Path,
    config: ETCoordConfig | None = None,
) -> dict[str, Any]:
    """Return stable coordinate-semantic content and its governance-free digest.

    ``semantic_content_sha256`` excludes freeze status, owner metadata,
    attestation fields, the local absolute path, and this identity module.  A
    governance-only release therefore cannot change the approved content
    digest.  Changes to required CSV bytes, configuration, or coordinate
    algorithms do change it.
    """

    payload, resolved_data_dir = _semantic_content(data_dir, config)
    return {
        **payload,
        "semantic_content_sha256": _semantic_content_sha256(payload),
        "registry_data_dir": str(resolved_data_dir),
    }


def semantic_registry_owner_attestation() -> dict[str, Any]:
    """Return a copy of the bundled, explicitly non-cryptographic attestation."""

    payload = _owner_attestation_payload()
    return {
        **payload,
        "attestation_record_sha256": hashlib.sha256(
            _canonical_json_bytes(payload)
        ).hexdigest(),
    }


def _verify_owner_attestation_for_content(
    content_payload: Mapping[str, Any],
    attestation: Mapping[str, Any] | None,
) -> dict[str, Any]:
    actual_content_sha256 = _semantic_content_sha256(content_payload)
    actual_candidate_sha256 = _candidate_identity_sha256(content_payload)
    bundled = semantic_registry_owner_attestation()
    supplied = dict(attestation) if attestation is not None else bundled

    supplied_record_sha256 = supplied.get("attestation_record_sha256")
    supplied_payload = {
        key: value
        for key, value in supplied.items()
        if key != "attestation_record_sha256"
    }
    try:
        calculated_record_sha256 = hashlib.sha256(
            _canonical_json_bytes(supplied_payload)
        ).hexdigest()
    except (TypeError, ValueError):
        calculated_record_sha256 = None

    content_matches = (
        supplied.get("semantic_content_sha256") == actual_content_sha256
    )
    candidate_matches = (
        supplied.get("previous_candidate_identity_sha256")
        == actual_candidate_sha256
    )
    record_sha256_matches = (
        calculated_record_sha256 is not None
        and supplied_record_sha256 == calculated_record_sha256
    )
    try:
        bundled_matches = _canonical_json_bytes(supplied) == _canonical_json_bytes(
            bundled
        )
    except (TypeError, ValueError):
        bundled_matches = False
    declared_non_cryptographic = supplied.get("cryptographic_signature") is False

    errors: list[str] = []
    if not bundled_matches:
        errors.append("attestation_not_bundled")
    if not record_sha256_matches:
        errors.append("attestation_record_sha256_mismatch")
    if not content_matches:
        errors.append("semantic_content_sha256_mismatch")
    if not candidate_matches:
        errors.append("previous_candidate_identity_sha256_mismatch")
    if not declared_non_cryptographic:
        errors.append("cryptographic_signature_claim_not_allowed")

    return {
        "schema_id": SEMANTIC_REGISTRY_OWNER_ATTESTATION_VERIFICATION_SCHEMA_ID,
        "schema_version": (
            SEMANTIC_REGISTRY_OWNER_ATTESTATION_VERIFICATION_SCHEMA_VERSION
        ),
        "verified": not errors,
        "verification_method": SEMANTIC_REGISTRY_ATTESTATION_VERIFICATION_METHOD,
        "actual_semantic_content_sha256": actual_content_sha256,
        "attested_semantic_content_sha256": supplied.get(
            "semantic_content_sha256"
        ),
        "semantic_content_sha256_matches": content_matches,
        "actual_previous_candidate_identity_sha256": actual_candidate_sha256,
        "attested_previous_candidate_identity_sha256": supplied.get(
            "previous_candidate_identity_sha256"
        ),
        "previous_candidate_identity_sha256_matches": candidate_matches,
        "calculated_attestation_record_sha256": calculated_record_sha256,
        "attestation_record_sha256_matches": record_sha256_matches,
        "bundled_attestation_matches": bundled_matches,
        "cryptographic_signature_verified": False,
        "errors": errors,
    }


def verify_semantic_registry_owner_attestation(
    data_dir: str | Path,
    config: ETCoordConfig | None = None,
    *,
    attestation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify the bundled owner decision against runtime semantic content.

    Passing ``attestation`` is useful when validating a serialized manifest.
    The supplied record must exactly match the record bundled with this package;
    a caller cannot create a new owner approval merely by constructing a record
    with a matching content hash.

    This check provides deterministic binding and tamper detection within the
    trusted-package boundary.  ``cryptographic_signature_verified`` is always
    false because no person/key authentication is claimed.
    """

    content_payload, _ = _semantic_content(data_dir, config)
    return _verify_owner_attestation_for_content(content_payload, attestation)


def semantic_registry_manifest(
    data_dir: str | Path,
    config: ETCoordConfig | None = None,
) -> dict[str, Any]:
    """Build a frozen or candidate ET coordinate semantic identity.

    The approved default transit registry becomes ``owner_frozen`` only when
    runtime verification succeeds.  Any changed CSV, configuration, or
    coordinate algorithm remains ``candidate_pending_owner_freeze``.  Candidate
    ``sha256`` values retain the original v1 construction, while frozen
    manifests embed both the stable content digest and the historical candidate
    identity for traceability.
    """

    content_payload, resolved_data_dir = _semantic_content(data_dir, config)
    content_sha256 = _semantic_content_sha256(content_payload)
    verification = _verify_owner_attestation_for_content(content_payload, None)

    if verification["verified"]:
        previous_candidate_identity = {
            "schema_id": SEMANTIC_REGISTRY_IDENTITY_SCHEMA_ID,
            "schema_version": SEMANTIC_REGISTRY_IDENTITY_SCHEMA_VERSION,
            "freeze_status": SEMANTIC_REGISTRY_CANDIDATE_FREEZE_STATUS,
            "sha256": _candidate_identity_sha256(content_payload),
        }
        frozen_payload = {
            **content_payload,
            "freeze_status": SEMANTIC_REGISTRY_OWNER_FROZEN_STATUS,
            "semantic_content_sha256": content_sha256,
            "owner_attestation": semantic_registry_owner_attestation(),
            "previous_candidate_identity": previous_candidate_identity,
            "owner_approval_required": False,
        }
        return {
            **frozen_payload,
            "registry_data_dir": str(resolved_data_dir),
            "sha256": hashlib.sha256(
                _canonical_json_bytes(frozen_payload)
            ).hexdigest(),
        }

    candidate_payload = {
        **content_payload,
        "freeze_status": SEMANTIC_REGISTRY_CANDIDATE_FREEZE_STATUS,
    }
    return {
        **candidate_payload,
        "semantic_content_sha256": content_sha256,
        "owner_approval_required": True,
        "registry_data_dir": str(resolved_data_dir),
        "sha256": hashlib.sha256(
            _canonical_json_bytes(candidate_payload)
        ).hexdigest(),
    }


def semantic_registry_identity(
    data_dir: str | Path,
    config: ETCoordConfig | None = None,
) -> dict[str, Any]:
    """Return :func:`semantic_registry_manifest` for provenance consumers."""

    return semantic_registry_manifest(data_dir, config)


__all__ = [
    "REGISTRY_SEMANTIC_ALGORITHM_REVISION",
    "SEMANTIC_REGISTRY_APPROVED_CONTENT_SHA256",
    "SEMANTIC_REGISTRY_ATTESTATION_VERIFICATION_METHOD",
    "SEMANTIC_REGISTRY_CANDIDATE_FREEZE_STATUS",
    "SEMANTIC_REGISTRY_FREEZE_STATUS",
    "SEMANTIC_REGISTRY_IDENTITY_SCHEMA_ID",
    "SEMANTIC_REGISTRY_IDENTITY_SCHEMA_VERSION",
    "SEMANTIC_REGISTRY_OWNER_ATTESTATION_SCHEMA_ID",
    "SEMANTIC_REGISTRY_OWNER_ATTESTATION_SCHEMA_VERSION",
    "SEMANTIC_REGISTRY_OWNER_DECISION_DATE",
    "SEMANTIC_REGISTRY_OWNER_FROZEN_STATUS",
    "SEMANTIC_REGISTRY_OWNER_ROLE",
    "SEMANTIC_REGISTRY_PREVIOUS_CANDIDATE_SHA256",
    "semantic_registry_content_manifest",
    "semantic_registry_identity",
    "semantic_registry_manifest",
    "semantic_registry_owner_attestation",
    "verify_semantic_registry_owner_attestation",
]
