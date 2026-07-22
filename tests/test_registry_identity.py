from __future__ import annotations

import shutil


def _copy_transit_registry(source, destination):
    for filename in (
        "fov.csv",
        "all_projected_points.csv",
        "guiding_cmos_edge.csv",
    ):
        shutil.copy2(source / filename, destination / filename)


def test_semantic_registry_manifest_is_owner_frozen_and_ignores_readme(
    data_dir, tmp_path
):
    from et_coord import semantic_registry_manifest

    _copy_transit_registry(data_dir, tmp_path)
    manifest = semantic_registry_manifest(tmp_path)

    assert manifest["schema_id"] == "et_coord.semantic_registry_identity.v1"
    assert manifest["freeze_status"] == "owner_frozen"
    assert manifest["owner_approval_required"] is False
    assert manifest["semantic_content_sha256"] == (
        "649fc99bbdc960d036d3da5865b045048d272de36bd20008d21660af01ce2fa4"
    )
    assert manifest["previous_candidate_identity"] == {
        "schema_id": "et_coord.semantic_registry_identity.v1",
        "schema_version": 1,
        "freeze_status": "candidate_pending_owner_freeze",
        "sha256": "19b3312a6528fcec2b481aea11ecdb5df9b2aa8408db7372897a3fb990545782",
    }
    assert [entry["role"] for entry in manifest["required_csv_files"]] == [
        "fov",
        "guide_edges",
        "main_edges",
    ]
    assert all(entry["path"] != "README.md" for entry in manifest["required_csv_files"])

    (tmp_path / "README.md").write_text("non-semantic documentation change\n")
    regenerated = semantic_registry_manifest(tmp_path)
    assert regenerated["sha256"] == manifest["sha256"]
    assert regenerated["semantic_content_sha256"] == manifest["semantic_content_sha256"]


def test_semantic_registry_manifest_binds_required_csv_config_and_algorithm(
    data_dir, tmp_path, monkeypatch
):
    from et_coord import ETCoordConfig, semantic_registry_manifest
    from et_coord import registry_identity

    _copy_transit_registry(data_dir, tmp_path)
    baseline = semantic_registry_manifest(tmp_path)

    (tmp_path / "fov.csv").write_bytes(
        (tmp_path / "fov.csv").read_bytes() + b"\n"
    )
    modified_csv = semantic_registry_manifest(tmp_path)
    assert modified_csv["semantic_content_sha256"] != baseline["semantic_content_sha256"]
    assert modified_csv["freeze_status"] == "candidate_pending_owner_freeze"
    assert modified_csv["owner_approval_required"] is True
    assert "owner_attestation" not in modified_csv
    assert "previous_candidate_identity" not in modified_csv

    _copy_transit_registry(data_dir, tmp_path)
    changed_config = ETCoordConfig(
        pixel_sizes_mm={"main": 0.0101, "guide": 0.0065},
    )
    assert (
        semantic_registry_manifest(tmp_path, changed_config)["semantic_content_sha256"]
        != baseline["semantic_content_sha256"]
    )

    monkeypatch.setattr(
        registry_identity,
        "REGISTRY_SEMANTIC_ALGORITHM_REVISION",
        "et_coord.transform_algorithm.test-change",
    )
    changed_algorithm = semantic_registry_manifest(tmp_path)
    assert (
        changed_algorithm["semantic_content_sha256"]
        != baseline["semantic_content_sha256"]
    )
    assert changed_algorithm["freeze_status"] == "candidate_pending_owner_freeze"
    assert "owner_attestation" not in changed_algorithm
    assert "previous_candidate_identity" not in changed_algorithm
