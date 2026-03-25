from __future__ import annotations

from pathlib import Path


def test_load_registry_from_data_dir(registry):
    assert len(registry.detectors) == 8
    assert set(registry.detectors) == {
        "main_lu",
        "main_ru",
        "main_ld",
        "main_rd",
        "guide_top",
        "guide_left",
        "guide_bottom",
        "guide_right",
    }


def test_load_registry_from_project_root(root_dir: Path):
    from et_coord import load_registry

    registry = load_registry(root_dir)
    assert registry.data_dir in {root_dir.resolve(), (root_dir / "data").resolve()}
    assert len(registry.detectors) == 8


def test_detector_pixel_sizes(registry):
    assert registry.detectors["main_lu"].pixel_size_mm == 0.01
    assert registry.detectors["guide_top"].pixel_size_mm == 0.0065
