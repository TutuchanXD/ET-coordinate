from __future__ import annotations


def test_visualization_html_generation(tmp_path, data_dir):
    from et_coord.visualization import write_visualization_page

    output_path = write_visualization_page(
        data_dir,
        tmp_path / "explorer.html",
        sample_resolution=9,
        auto_open=False,
    )
    html = output_path.read_text(encoding="utf-8")
    assert output_path.exists()
    assert "ET Coordinate Explorer" in html
    assert "plotly_click" in html
    assert "main_ru" in html
    assert "picker" in html
    assert "bootExplorer" in html
    assert "function initializeExplorer() {" in html
    assert "{{" not in html


def test_visualization_html_generation_supports_microlens_guide_only(root_dir):
    from et_coord import ETCoordConfig, load_registry
    from et_coord.visualization import build_visualization_bundle, render_visualization_html

    registry = load_registry(root_dir / "data_microlens", ETCoordConfig.microlens_guide_only())
    bundle = build_visualization_bundle(registry, sample_resolution=9)
    initial = bundle["samples"][bundle["default_index"]]
    html = render_visualization_html(registry, sample_resolution=9)

    assert initial["detector_id"] == "guide_top"
    assert initial["kind"] == "center"
    assert "ET Coordinate Explorer" in html
    assert "guide_top" in html
