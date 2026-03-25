from __future__ import annotations

import numpy as np
import pandas as pd


def test_main_detectors_are_central(registry):
    for detector_id in ("main_lu", "main_ru", "main_ld", "main_rd"):
        detector = registry.detectors[detector_id]
        center = np.mean(detector.focal_corners, axis=0)
        assert abs(center[0]) < 50.0
        assert abs(center[1]) < 50.0


def test_main_detector_names_follow_focal_quadrants(registry):
    centers = {
        detector_id: np.mean(registry.detectors[detector_id].focal_corners, axis=0)
        for detector_id in ("main_lu", "main_ru", "main_ld", "main_rd")
    }
    assert centers["main_lu"][0] > 0.0 and centers["main_lu"][1] > 0.0
    assert centers["main_ru"][0] < 0.0 and centers["main_ru"][1] > 0.0
    assert centers["main_ld"][0] > 0.0 and centers["main_ld"][1] < 0.0
    assert centers["main_rd"][0] < 0.0 and centers["main_rd"][1] < 0.0


def test_raw_fov_csv_names_follow_focal_quadrants(root_dir):
    fov = pd.read_csv(root_dir / "data" / "fov.csv")
    centers = fov.groupby("detector", sort=False)[["x_mm", "y_mm"]].mean()
    assert centers.loc["main_lu", "x_mm"] > 0.0 and centers.loc["main_lu", "y_mm"] > 0.0
    assert centers.loc["main_ru", "x_mm"] < 0.0 and centers.loc["main_ru", "y_mm"] > 0.0
    assert centers.loc["main_ld", "x_mm"] > 0.0 and centers.loc["main_ld", "y_mm"] < 0.0
    assert centers.loc["main_rd", "x_mm"] < 0.0 and centers.loc["main_rd", "y_mm"] < 0.0


def test_guide_detectors_are_outer(registry):
    guide_centers = {
        detector_id: np.mean(registry.detectors[detector_id].focal_corners, axis=0)
        for detector_id in ("guide_top", "guide_left", "guide_bottom", "guide_right")
    }
    assert guide_centers["guide_top"][1] > 100.0
    assert guide_centers["guide_bottom"][1] < -100.0
    assert guide_centers["guide_left"][0] > 100.0
    assert guide_centers["guide_right"][0] < -100.0


def test_all_detectors_have_sky_patches(registry):
    assert all(detector.sky_patch is not None for detector in registry.detectors.values())
