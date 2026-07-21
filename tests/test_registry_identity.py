from __future__ import annotations

import shutil


def _copy_transit_registry(source, destination):
    for filename in (
        "fov.csv",
        "all_projected_points.csv",
        "guiding_cmos_edge.csv",
    ):
        shutil.copy2(source / filename, destination / filename)


def test_semantic_registry_manifest_is_pending_owner_freeze_and_ignores_readme(
    data_dir, tmp_path
):
    from et_coord import semantic_registry_manifest

    _copy_transit_registry(data_dir, tmp_path)
    manifest = semantic_registry_manifest(tmp_path)

    assert manifest["schema_id"] == "et_coord.semantic_registry_identity.v1"
    assert manifest["freeze_status"] == "candidate_pending_owner_freeze"
    assert manifest["owner_approval_required"] is True
    assert [entry["role"] for entry in manifest["required_csv_files"]] == [
        "fov",
        "guide_edges",
        "main_edges",
    ]
    assert all(entry["path"] != "README.md" for entry in manifest["required_csv_files"])

    (tmp_path / "README.md").write_text("non-semantic documentation change\n")
    assert semantic_registry_manifest(tmp_path)["sha256"] == manifest["sha256"]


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
    assert semantic_registry_manifest(tmp_path)["sha256"] != baseline["sha256"]

    _copy_transit_registry(data_dir, tmp_path)
    changed_config = ETCoordConfig(
        pixel_sizes_mm={"main": 0.0101, "guide": 0.0065},
    )
    assert (
        semantic_registry_manifest(tmp_path, changed_config)["sha256"]
        != baseline["sha256"]
    )

    monkeypatch.setattr(
        registry_identity,
        "REGISTRY_SEMANTIC_ALGORITHM_REVISION",
        "et_coord.transform_algorithm.test-change",
    )
    assert semantic_registry_manifest(tmp_path)["sha256"] != baseline["sha256"]
