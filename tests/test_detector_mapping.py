from __future__ import annotations

import numpy as np


def test_main_detectors_are_central(registry):
    for detector_id in ("main_lu", "main_ru", "main_ld", "main_rd"):
        detector = registry.detectors[detector_id]
        center = np.mean(detector.focal_corners, axis=0)
        assert abs(center[0]) < 50.0
        assert abs(center[1]) < 50.0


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
