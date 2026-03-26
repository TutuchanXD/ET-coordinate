from __future__ import annotations

import math

from et_coord.geometry import bilinear_forward, equatorial_to_galactic_vector, vector_to_lonlat


def test_query_detector_sources_returns_filtered_rows_with_coordinates(registry, mock_gaia_catalog_dir):
    from et_coord import GaiaCatalog, GaiaSourceFilter, query_detector_sources

    catalog = GaiaCatalog(mock_gaia_catalog_dir)
    result = query_detector_sources(
        registry,
        catalog,
        "guide_top",
        filters=GaiaSourceFilter(g_mean_mag_max=12.0),
        include_coords=("pixel", "focal", "field"),
    )

    assert result["source_id"].tolist() == [1, 3]
    detector = registry.detectors["guide_top"]
    bright = result.loc[result["source_id"] == 1].iloc[0]
    expected_focal = bilinear_forward(detector.focal_corners, 0.25, 0.50)
    expected_field = bilinear_forward(detector.field_corners, 0.25, 0.50)

    assert bright["detector_id"] == "guide_top"
    assert bool(bright["inside_detector"]) is True
    assert abs(bright["xpix"] - detector.pixel_width * 0.25) < 1.0
    assert abs(bright["ypix"] - detector.pixel_height * 0.50) < 1.0
    assert abs(bright["focal_x_mm"] - float(expected_focal[0])) < 1e-2
    assert abs(bright["focal_y_mm"] - float(expected_focal[1])) < 1e-2
    assert abs(bright["field_x_deg"] - float(expected_field[0])) < 1e-3
    assert abs(bright["field_y_deg"] - float(expected_field[1])) < 1e-3


def test_query_detector_sources_applies_target_epoch(registry, mock_gaia_catalog_dir):
    from et_coord import GaiaCatalog, GaiaSourceFilter, query_detector_sources

    catalog = GaiaCatalog(mock_gaia_catalog_dir)
    result_2016 = query_detector_sources(
        registry,
        catalog,
        "guide_top",
        filters=GaiaSourceFilter(g_mean_mag_min=10.5, g_mean_mag_max=11.5),
        include_coords=("pixel",),
        target_epoch=2016.0,
    )
    result_2000 = query_detector_sources(
        registry,
        catalog,
        "guide_top",
        filters=GaiaSourceFilter(g_mean_mag_min=10.5, g_mean_mag_max=11.5),
        include_coords=("pixel",),
        target_epoch=2000.0,
    )

    row_2016 = result_2016.iloc[0]
    row_2000 = result_2000.iloc[0]
    vector = registry.detectors["guide_top"].sky_patch.vector_at(0.45, 0.30)
    _, dec_deg = vector_to_lonlat(vector)
    expected_delta_ra = (-16.0 * 3600.0) / (1000.0 * 3600.0 * math.cos(math.radians(dec_deg)))
    expected_delta_dec = (-16.0 * -1800.0) / (1000.0 * 3600.0)

    assert abs((row_2000["ra_deg"] - row_2016["ra_deg"]) - expected_delta_ra) < 1e-8
    assert abs((row_2000["dec_deg"] - row_2016["dec_deg"]) - expected_delta_dec) < 1e-8


def test_query_region_sources_returns_overlap_subset(registry, mock_gaia_catalog_dir):
    from et_coord import GaiaCatalog, GaiaSourceFilter, SkyCircleRegion, query_region_sources

    catalog = GaiaCatalog(mock_gaia_catalog_dir)
    vector = registry.detectors["guide_top"].sky_patch.center_vector
    ra_deg, dec_deg = vector_to_lonlat(vector)
    region = SkyCircleRegion(lon_deg=ra_deg, lat_deg=dec_deg, radius_deg=0.7, frame="equatorial")
    result = query_region_sources(
        registry,
        catalog,
        region,
        filters=GaiaSourceFilter(g_mean_mag_max=12.0),
        include_coords=("pixel",),
    )

    assert result["source_id"].tolist() == [1, 3]
    assert set(result["detector_id"]) == {"guide_top"}


def test_query_region_sources_accepts_galactic_regions(registry, mock_gaia_catalog_dir):
    from et_coord import GaiaCatalog, GaiaSourceFilter, SkyCircleRegion, query_region_sources

    catalog = GaiaCatalog(mock_gaia_catalog_dir)
    vector = registry.detectors["guide_top"].sky_patch.center_vector
    l_deg, b_deg = vector_to_lonlat(equatorial_to_galactic_vector(vector))
    region = SkyCircleRegion(lon_deg=l_deg, lat_deg=b_deg, radius_deg=0.7, frame="galactic")
    result = query_region_sources(
        registry,
        catalog,
        region,
        filters=GaiaSourceFilter(g_mean_mag_max=12.0),
        include_coords=("pixel",),
    )

    assert result["source_id"].tolist() == [1, 3]
    assert set(result["detector_id"]) == {"guide_top"}


def test_query_region_sources_accepts_polygon_regions(registry, mock_gaia_catalog_dir):
    from et_coord import GaiaCatalog, GaiaSourceFilter, SkyPolygonRegion, query_region_sources

    catalog = GaiaCatalog(mock_gaia_catalog_dir)
    vector = registry.detectors["guide_top"].sky_patch.center_vector
    ra_deg, dec_deg = vector_to_lonlat(vector)
    region = SkyPolygonRegion(
        vertices_deg=(
            (ra_deg - 0.8, dec_deg - 0.8),
            (ra_deg + 0.8, dec_deg - 0.8),
            (ra_deg + 0.8, dec_deg + 0.8),
            (ra_deg - 0.8, dec_deg + 0.8),
        ),
        frame="equatorial",
    )
    result = query_region_sources(
        registry,
        catalog,
        region,
        filters=GaiaSourceFilter(g_mean_mag_max=12.0),
        include_coords=("pixel",),
    )

    assert result["source_id"].tolist() == [1, 3]
    assert set(result["detector_id"]) == {"guide_top"}
