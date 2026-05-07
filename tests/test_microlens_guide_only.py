from __future__ import annotations

import itertools

from et_coord.geometry import vector_to_lonlat


MICROLENS_GUIDE_CENTER_RA_DEC = {
    "guide_top": (269.01656438, -28.10591742),
    "guide_left": (267.69779134, -29.49432539),
    "guide_bottom": (269.30368911, -30.64837328),
    "guide_right": (270.61529136, -29.24424234),
}


def test_microlens_guide_only_registry_loads_without_main_edges(root_dir):
    from et_coord import ETCoordConfig, load_registry

    registry = load_registry(root_dir / "data_microlens", ETCoordConfig.microlens_guide_only())

    assert registry.payload == "microlens"
    assert registry.detector_subset == "guide_only"
    assert tuple(registry.detectors) == (
        "guide_top",
        "guide_left",
        "guide_bottom",
        "guide_right",
    )
    assert all(detector.detector_type == "guide" for detector in registry.detectors.values())
    assert all(abs(detector.pixel_width - 2048.0) < 1e-9 for detector in registry.detectors.values())
    assert all(abs(detector.pixel_height - 2048.0) < 1e-9 for detector in registry.detectors.values())


def test_microlens_guide_only_detector_names_match_orientation_report(root_dir):
    from et_coord import ETCoordConfig, load_registry

    registry = load_registry(root_dir / "data_microlens", ETCoordConfig.microlens_guide_only())

    for detector_id, (expected_ra_deg, expected_dec_deg) in MICROLENS_GUIDE_CENTER_RA_DEC.items():
        detector = registry.detectors[detector_id]
        ra_deg, dec_deg = vector_to_lonlat(detector.sky_patch.center_vector)
        assert abs(ra_deg - expected_ra_deg) < 0.01
        assert abs(dec_deg - expected_dec_deg) < 0.01


def test_microlens_guide_only_sky_roundtrip(root_dir):
    from et_coord import ETCoordConfig, Transformer, load_registry

    registry = load_registry(root_dir / "data_microlens", ETCoordConfig.microlens_guide_only())
    transformer = Transformer(registry)

    for detector_id, detector in registry.detectors.items():
        for u, v in itertools.product((0.2, 0.5, 0.8), repeat=2):
            focal = transformer.pixel_to_focal(
                detector_id,
                detector.pixel_width * u,
                detector.pixel_height * v,
            )
            sky = transformer.focal_to_sky(
                detector_id,
                float(focal.x_mm),
                float(focal.y_mm),
                frame="galactic",
            )
            back = transformer.sky_to_focal(l=sky.l_deg, b=sky.b_deg)

            assert back.status == "ok"
            assert back.detector_id == detector_id
            assert abs(float(back.x_mm) - float(focal.x_mm)) < 0.01
            assert abs(float(back.y_mm) - float(focal.y_mm)) < 0.01
            assert float(back.residual_arcsec) < 1.0
