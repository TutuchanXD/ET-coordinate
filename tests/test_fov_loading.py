from __future__ import annotations

import shutil
from pathlib import Path


def test_load_registry_from_data_dir(registry):
    assert registry.payload == "transit"
    assert registry.detector_subset == "full"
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


def test_transit_config_matches_default_data_dir(data_dir: Path):
    from et_coord import ETCoordConfig, load_registry

    default_registry = load_registry(data_dir)
    transit_registry = load_registry(data_dir, ETCoordConfig.transit())

    assert transit_registry.payload == "transit"
    assert transit_registry.detector_subset == "full"
    assert tuple(transit_registry.detectors) == tuple(default_registry.detectors)


def test_transit_guide_only_config_loads_guide_only_data(data_dir: Path, tmp_path: Path):
    from et_coord import ETCoordConfig, load_registry
    import pandas as pd

    fov = pd.read_csv(data_dir / "fov.csv")
    guide_fov = fov[fov["detector"].str.startswith("guide_")]
    guide_fov.to_csv(tmp_path / "fov.csv", index=False)
    shutil.copyfile(data_dir / "guiding_cmos_edge.csv", tmp_path / "guiding_cmos_edge.csv")

    registry = load_registry(tmp_path, ETCoordConfig.transit_guide_only())

    assert registry.payload == "transit"
    assert registry.detector_subset == "guide_only"
    assert tuple(registry.detectors) == (
        "guide_top",
        "guide_left",
        "guide_bottom",
        "guide_right",
    )


def test_detector_pixel_sizes(registry):
    assert registry.detectors["main_lu"].pixel_size_mm == 0.01
    assert registry.detectors["guide_top"].pixel_size_mm == 0.0065
