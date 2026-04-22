from __future__ import annotations

import math

import numpy as np


def test_principal_point_constant_defaults_to_focal_origin():
    from et_coord import PRINCIPAL_POINT_FOCAL_MM

    assert PRINCIPAL_POINT_FOCAL_MM == (0.0, 0.0)


def test_main_detector_principal_point_coordinates(registry):
    from et_coord import detector_principal_point

    result = detector_principal_point(registry, "main_ru")

    assert result.detector_id == "main_ru"
    assert result.inside_detector is False
    assert math.isclose(result.u, -0.019188596491228067, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(result.v, -0.02044943820224719, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(result.xpix, -175.0, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(result.ypix, -182.0, rel_tol=0.0, abs_tol=1e-9)


def test_guide_detector_principal_point_coordinates_are_unclipped(registry):
    from et_coord import detector_principal_point

    detector = registry.detectors["guide_top"]
    result = detector_principal_point(registry, "guide_top")

    assert result.detector_id == "guide_top"
    assert result.inside_detector is False
    assert result.u < -1.0
    assert result.v < -1.0
    assert math.isclose(
        result.xpix,
        detector.focal_x_max / detector.pixel_size_mm,
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        result.ypix,
        -detector.focal_y_min / detector.pixel_size_mm,
        rel_tol=0.0,
        abs_tol=1e-9,
    )


def test_all_detector_principal_points_covers_registry(registry):
    from et_coord import all_detector_principal_points

    results = all_detector_principal_points(registry)

    assert set(results) == set(registry.detectors)


def test_detector_principal_point_accepts_custom_focal_coordinate(registry):
    from et_coord import detector_principal_point

    detector = registry.detectors["guide_top"]
    center = tuple(np.mean(detector.focal_corners, axis=0))
    result = detector_principal_point(registry, "guide_top", focal_point_mm=center)

    assert result.inside_detector is True
    assert math.isclose(result.u, 0.5, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(result.v, 0.5, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(result.xpix, detector.pixel_width / 2.0, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(result.ypix, detector.pixel_height / 2.0, rel_tol=0.0, abs_tol=1e-9)
