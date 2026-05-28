from __future__ import annotations

import json

import numpy as np


def test_webapp_bootstrap_is_lightweight(registry):
    from et_coord.webapp import CoordinateExplorerApp

    app = CoordinateExplorerApp(registry)
    payload = app.bootstrap_payload()
    assert payload["default_selection"]["status"] == "ok"
    assert payload["default_selection"]["detector_id"] == "main_ru"
    assert len(json.dumps(payload)) < 200_000


def test_webapp_bootstrap_supports_microlens_guide_only(root_dir):
    from et_coord import ETCoordConfig, load_registry
    from et_coord.webapp import CoordinateExplorerApp

    registry = load_registry(root_dir / "data_microlens", ETCoordConfig.microlens_guide_only())
    app = CoordinateExplorerApp(registry)
    payload = app.bootstrap_payload()

    assert payload["default_selection"]["status"] == "ok"
    assert payload["default_selection"]["detector_id"] == "guide_top"
    assert set(payload["detector_order"]) == {
        "guide_top",
        "guide_left",
        "guide_bottom",
        "guide_right",
    }
    assert set(payload["detector_colors"]) == set(payload["detector_order"])


def test_webapp_bootstrap_exposes_special_points_and_snap_thresholds(registry):
    from et_coord.webapp import CoordinateExplorerApp

    app = CoordinateExplorerApp(registry)
    payload = app.bootstrap_payload()
    assert set(payload["snap_thresholds"]) == {"sky", "field", "focal"}
    assert "main_ru" in payload["special_points"]
    assert len(payload["special_points"]["main_ru"]) == 5
    labels = {point["special_label"] for point in payload["special_points"]["main_ru"]}
    assert "center" in labels
    assert "upper-left corner" in labels


def test_webapp_html_uses_local_plotly_asset(registry):
    from et_coord.webapp import CoordinateExplorerApp

    app = CoordinateExplorerApp(registry)
    html = app.html_page()
    assert "/plotly.min.js" in html
    assert "cdn.plot.ly" not in html
    assert "Coordinate spaces, linked together." in html
    assert 'id="apply-sky"' in html
    assert 'id="clear-history"' in html
    assert len(html) < 250_000


def test_webapp_resolves_exact_sky_click(transformer, registry):
    from et_coord.webapp import CoordinateExplorerApp

    app = CoordinateExplorerApp(registry)
    center = np.mean(registry.detectors["main_lu"].focal_corners, axis=0)
    truth = transformer.focal_to_sky("main_lu", float(center[0]), float(center[1]), frame="galactic")
    resolved = app.resolve_interaction(
        panel="sky",
        x=float(truth.l_deg),
        y=float(truth.b_deg),
        sky_frame="galactic",
        detector_id="main_ru",
    )
    assert resolved["status"] == "ok"
    assert resolved["detector_id"] == "main_lu"
    assert abs(resolved["x_mm"] - float(truth.x_mm)) < 1e-3
    assert abs(resolved["y_mm"] - float(truth.y_mm)) < 1e-3


def test_webapp_resolves_local_click(registry):
    from et_coord.webapp import CoordinateExplorerApp

    app = CoordinateExplorerApp(registry)
    detector = registry.detectors["guide_top"]
    result = app.resolve_interaction(
        panel="local",
        x=detector.pixel_width / 2.0,
        y=detector.pixel_height / 2.0,
        sky_frame="equatorial",
        detector_id="guide_top",
    )
    assert result["status"] == "ok"
    assert result["detector_id"] == "guide_top"


def test_webapp_accepts_field_point_outside_detector_within_global_limit(registry):
    from et_coord.webapp import CoordinateExplorerApp

    app = CoordinateExplorerApp(registry)
    result = app.resolve_interaction(
        panel="field",
        x=0.0,
        y=14.0,
        sky_frame="galactic",
        detector_id="main_ru",
    )
    assert result["status"] == "ok"
    assert result["inside_detector"] is False
    assert result["detector_id"] is not None
    assert result["field_radius_deg"] < 17.0


def test_webapp_rejects_field_point_outside_global_limit(registry):
    from et_coord.webapp import CoordinateExplorerApp

    app = CoordinateExplorerApp(registry)
    result = app.resolve_interaction(
        panel="field",
        x=0.0,
        y=18.5,
        sky_frame="galactic",
        detector_id="main_ru",
    )
    assert result["status"] == "out_of_fov"


def test_webapp_approximates_sky_input_outside_detector_patch(registry):
    from et_coord.webapp import CoordinateExplorerApp

    app = CoordinateExplorerApp(registry)
    field_result = app.resolve_interaction(
        panel="field",
        x=0.0,
        y=14.0,
        sky_frame="galactic",
        detector_id="main_ru",
    )
    assert field_result["status"] == "ok"
    sky_result = app.resolve_interaction(
        panel="sky",
        x=float(field_result["l_deg"]),
        y=float(field_result["b_deg"]),
        sky_frame="galactic",
        detector_id=field_result["detector_id"],
    )
    assert sky_result["status"] == "ok"
    assert sky_result["is_approximate"] is True
    assert sky_result["approximate_reason"] == "sky_extrapolation"
    assert abs(float(sky_result["field_x_deg"]) - float(field_result["field_x_deg"])) < 0.05
    assert abs(float(sky_result["field_y_deg"]) - float(field_result["field_y_deg"])) < 0.05


def test_webapp_maps_zoom_region_between_panels(registry):
    from et_coord.webapp import CoordinateExplorerApp

    app = CoordinateExplorerApp(registry)
    selection = app.bootstrap_payload()["default_selection"]
    payload = app.map_region(
        panel="focal",
        x0=selection["x_mm"] - 10.0,
        x1=selection["x_mm"] + 10.0,
        y0=selection["y_mm"] - 10.0,
        y1=selection["y_mm"] + 10.0,
        sky_frame="galactic",
        detector_id=selection["detector_id"],
    )
    assert payload["status"] == "ok"
    assert "sky" in payload["ranges"]
    assert "field" in payload["ranges"]
    assert "focal" in payload["ranges"]
    assert "local" in payload["ranges"]


def test_webapp_server_start_returns_local_url(data_dir):
    from et_coord.webapp import start_coordinate_explorer_server

    server, url = start_coordinate_explorer_server(data_dir)
    try:
        assert url.startswith("http://127.0.0.1:")
    finally:
        server.server_close()
