from __future__ import annotations

import itertools

import numpy as np


def test_focal_field_corner_roundtrip(transformer, registry):
    for detector_id, detector in registry.detectors.items():
        for x_mm, y_mm in detector.focal_corners:
            result = transformer.focal_to_field(detector_id, float(x_mm), float(y_mm))
            back = transformer.field_to_focal(
                detector_id,
                result.field_x_deg,
                result.field_y_deg,
            )
            assert abs(back.x_mm - x_mm) < 1e-8
            assert abs(back.y_mm - y_mm) < 1e-8


def test_focal_field_internal_roundtrip(transformer, registry):
    samples = (0.2, 0.5, 0.8)
    for detector_id, detector in registry.detectors.items():
        for u, v in itertools.product(samples, repeat=2):
            focal = transformer.pixel_to_focal(
                detector_id,
                detector.pixel_width * u,
                detector.pixel_height * v,
            )
            field = transformer.focal_to_field(detector_id, focal.x_mm, focal.y_mm)
            back = transformer.field_to_focal(detector_id, field.field_x_deg, field.field_y_deg)
            assert abs(back.x_mm - focal.x_mm) < 1e-8
            assert abs(back.y_mm - focal.y_mm) < 1e-8
