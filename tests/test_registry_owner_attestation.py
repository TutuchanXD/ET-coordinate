from __future__ import annotations

import copy
import hashlib
import json
import shutil


APPROVED_SEMANTIC_CONTENT_SHA256 = (
    "649fc99bbdc960d036d3da5865b045048d272de36bd20008d21660af01ce2fa4"
)


def _canonical_sha256(payload):
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _copy_transit_registry(source, destination):
    for filename in (
        "fov.csv",
        "all_projected_points.csv",
        "guiding_cmos_edge.csv",
    ):
        shutil.copy2(source / filename, destination / filename)


def test_semantic_content_identity_excludes_governance_and_matches_approval(data_dir):
    from et_coord import semantic_registry_content_manifest

    content = semantic_registry_content_manifest(data_dir)

    assert content["schema_id"] == "et_coord.semantic_registry_identity.v1"
    assert content["schema_version"] == 1
    assert content["semantic_content_sha256"] == APPROVED_SEMANTIC_CONTENT_SHA256
    assert "freeze_status" not in content
    assert "owner_attestation" not in content
    assert "owner_approval_required" not in content


def test_bundled_owner_attestation_is_explicitly_non_cryptographic(data_dir):
    from et_coord import (
        semantic_registry_owner_attestation,
        verify_semantic_registry_owner_attestation,
    )

    attestation = semantic_registry_owner_attestation()
    verification = verify_semantic_registry_owner_attestation(data_dir)

    assert attestation["schema_id"] == (
        "et_coord.semantic_registry_owner_attestation.v1"
    )
    assert attestation["owner_role"] == "ET science/project owner"
    assert attestation["decision"] == "approve_owner_freeze"
    assert attestation["decision_date"] == "2026-07-22"
    assert attestation["semantic_content_sha256"] == APPROVED_SEMANTIC_CONTENT_SHA256
    assert attestation["cryptographic_signature"] is False
    assert attestation["verification_method"] == (
        "runtime_semantic_content_sha256_equality"
    )
    assert verification["verified"] is True
    assert verification["semantic_content_sha256_matches"] is True
    assert verification["previous_candidate_identity_sha256_matches"] is True
    assert verification["attestation_record_sha256_matches"] is True
    assert verification["bundled_attestation_matches"] is True
    assert verification["cryptographic_signature_verified"] is False
    assert verification["errors"] == []


def test_runtime_verification_rejects_changed_semantic_content(
    data_dir, tmp_path
):
    from et_coord import (
        semantic_registry_manifest,
        verify_semantic_registry_owner_attestation,
    )

    _copy_transit_registry(data_dir, tmp_path)
    (tmp_path / "fov.csv").write_bytes((tmp_path / "fov.csv").read_bytes() + b"\n")

    verification = verify_semantic_registry_owner_attestation(tmp_path)
    manifest = semantic_registry_manifest(tmp_path)

    assert verification["verified"] is False
    assert verification["semantic_content_sha256_matches"] is False
    assert "semantic_content_sha256_mismatch" in verification["errors"]
    assert manifest["freeze_status"] == "candidate_pending_owner_freeze"
    assert manifest["owner_approval_required"] is True
    assert "owner_attestation" not in manifest
    assert "previous_candidate_identity" not in manifest

    # A caller cannot promote changed content by editing status metadata.
    manifest["freeze_status"] = "owner_frozen"
    assert verify_semantic_registry_owner_attestation(tmp_path)["verified"] is False


def test_runtime_verification_rejects_tampered_attestation(data_dir):
    from et_coord import (
        semantic_registry_owner_attestation,
        verify_semantic_registry_owner_attestation,
    )

    tampered = copy.deepcopy(semantic_registry_owner_attestation())
    tampered["decision_date"] = "2026-07-23"

    verification = verify_semantic_registry_owner_attestation(
        data_dir,
        attestation=tampered,
    )

    assert verification["verified"] is False
    assert verification["bundled_attestation_matches"] is False
    assert verification["attestation_record_sha256_matches"] is False
    assert "attestation_not_bundled" in verification["errors"]
    assert "attestation_record_sha256_mismatch" in verification["errors"]


def test_runtime_verification_rejects_self_consistent_spoofed_owner_record(data_dir):
    from et_coord import (
        semantic_registry_owner_attestation,
        verify_semantic_registry_owner_attestation,
    )

    spoofed = copy.deepcopy(semantic_registry_owner_attestation())
    spoofed["owner_role"] = "unapproved alternate owner"
    spoofed_payload = {
        key: value
        for key, value in spoofed.items()
        if key != "attestation_record_sha256"
    }
    spoofed["attestation_record_sha256"] = _canonical_sha256(spoofed_payload)

    verification = verify_semantic_registry_owner_attestation(
        data_dir,
        attestation=spoofed,
    )

    assert verification["attestation_record_sha256_matches"] is True
    assert verification["bundled_attestation_matches"] is False
    assert verification["verified"] is False
    assert verification["errors"] == ["attestation_not_bundled"]


def test_runtime_verification_rejects_alternate_config(data_dir):
    from et_coord import ETCoordConfig, verify_semantic_registry_owner_attestation

    alternate = ETCoordConfig(
        pixel_sizes_mm={"main": 0.0101, "guide": 0.0065},
    )

    verification = verify_semantic_registry_owner_attestation(
        data_dir,
        alternate,
    )

    assert verification["verified"] is False
    assert verification["semantic_content_sha256_matches"] is False
    assert "semantic_content_sha256_mismatch" in verification["errors"]


def test_owner_frozen_manifest_embeds_verified_attestation(data_dir):
    from et_coord import (
        semantic_registry_manifest,
        verify_semantic_registry_owner_attestation,
    )

    manifest = semantic_registry_manifest(data_dir)
    verification = verify_semantic_registry_owner_attestation(
        data_dir,
        attestation=manifest["owner_attestation"],
    )

    assert manifest["freeze_status"] == "owner_frozen"
    assert manifest["semantic_content_sha256"] == APPROVED_SEMANTIC_CONTENT_SHA256
    assert manifest["owner_attestation"]["semantic_content_sha256"] == (
        manifest["semantic_content_sha256"]
    )
    assert verification["verified"] is True


def test_frozen_envelope_digest_covers_governance_and_attestation(data_dir):
    from et_coord import semantic_registry_manifest

    manifest = semantic_registry_manifest(data_dir)
    envelope = {
        key: value
        for key, value in manifest.items()
        if key not in {"registry_data_dir", "sha256"}
    }

    assert manifest["sha256"] == _canonical_sha256(envelope)

    changed_status = copy.deepcopy(envelope)
    changed_status["freeze_status"] = "candidate_pending_owner_freeze"
    assert _canonical_sha256(changed_status) != manifest["sha256"]

    changed_attestation = copy.deepcopy(envelope)
    changed_attestation["owner_attestation"]["decision_date"] = "2026-07-23"
    assert _canonical_sha256(changed_attestation) != manifest["sha256"]


def test_absolute_path_does_not_change_content_or_frozen_envelope(
    data_dir, tmp_path
):
    from et_coord import semantic_registry_manifest

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _copy_transit_registry(data_dir, first)
    _copy_transit_registry(data_dir, second)

    first_manifest = semantic_registry_manifest(first)
    second_manifest = semantic_registry_manifest(second)

    assert first_manifest["registry_data_dir"] != second_manifest["registry_data_dir"]
    assert first_manifest["semantic_content_sha256"] == (
        second_manifest["semantic_content_sha256"]
    )
    assert first_manifest["sha256"] == second_manifest["sha256"]
