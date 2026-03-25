from __future__ import annotations

import itertools


def test_sky_roundtrip(transformer, registry):
    samples = (0.2, 0.5, 0.8)
    for detector_id, detector in registry.detectors.items():
        for u, v in itertools.product(samples, repeat=2):
            focal = transformer.pixel_to_focal(
                detector_id,
                detector.pixel_width * u,
                detector.pixel_height * v,
            )
            sky = transformer.focal_to_sky(detector_id, focal.x_mm, focal.y_mm, frame="galactic")
            back = transformer.sky_to_focal(l=sky.l_deg, b=sky.b_deg)
            assert back.status == "ok"
            assert back.detector_id == detector_id
            assert abs(back.x_mm - focal.x_mm) < 1e-3
            assert abs(back.y_mm - focal.y_mm) < 1e-3
            assert back.residual_arcsec < 5.0


def test_out_of_fov(transformer):
    result = transformer.sky_to_focal(l=180.0, b=80.0)
    assert result.status == "out_of_fov"
    assert result.detector_id is None
