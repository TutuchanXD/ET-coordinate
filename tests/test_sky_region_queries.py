from __future__ import annotations

from et_coord.geometry import equatorial_to_galactic_vector, mean_unit_vector, vector_to_lonlat


def test_classify_sky_point_inside_detector(registry):
    from et_coord import classify_sky_point

    vector = registry.detectors["guide_top"].sky_patch.center_vector
    ra_deg, dec_deg = vector_to_lonlat(vector)
    result = classify_sky_point(registry, ra_deg, dec_deg, frame="equatorial")

    assert result.status == "inside"
    assert result.detector_ids == ("guide_top",)


def test_classify_sky_point_accepts_galactic_input(registry):
    from et_coord import classify_sky_point

    vector = registry.detectors["guide_top"].sky_patch.center_vector
    l_deg, b_deg = vector_to_lonlat(equatorial_to_galactic_vector(vector))
    result = classify_sky_point(registry, l_deg, b_deg, frame="galactic")

    assert result.status == "inside"
    assert result.detector_ids == ("guide_top",)


def test_classify_small_circle_as_contained(registry):
    from et_coord import SkyCircleRegion, classify_sky_region

    vector = registry.detectors["guide_top"].sky_patch.center_vector
    ra_deg, dec_deg = vector_to_lonlat(vector)
    region = SkyCircleRegion(lon_deg=ra_deg, lat_deg=dec_deg, radius_deg=0.2, frame="equatorial")
    result = classify_sky_region(registry, region)

    assert result.status == "contained"
    assert len(result.matches) == 1
    assert result.matches[0].detector_id == "guide_top"
    assert result.matches[0].relation == "contains_region"
    assert result.matches[0].intersection_polygons_deg


def test_classify_small_polygon_as_contained(registry):
    from et_coord import SkyPolygonRegion, classify_sky_region

    vector = registry.detectors["guide_top"].sky_patch.center_vector
    ra_deg, dec_deg = vector_to_lonlat(vector)
    region = SkyPolygonRegion(
        vertices_deg=(
            (ra_deg - 0.15, dec_deg - 0.15),
            (ra_deg + 0.15, dec_deg - 0.15),
            (ra_deg + 0.15, dec_deg + 0.15),
            (ra_deg - 0.15, dec_deg + 0.15),
        ),
        frame="equatorial",
    )
    result = classify_sky_region(registry, region)

    assert result.status == "contained"
    assert len(result.matches) == 1
    assert result.matches[0].detector_id == "guide_top"


def test_classify_circle_as_intersecting_multiple_main_detectors(registry):
    from et_coord import SkyCircleRegion, classify_sky_region

    center = mean_unit_vector(
        [
            registry.detectors["main_lu"].sky_patch.center_vector,
            registry.detectors["main_ru"].sky_patch.center_vector,
        ]
    )
    ra_deg, dec_deg = vector_to_lonlat(center)
    region = SkyCircleRegion(lon_deg=ra_deg, lat_deg=dec_deg, radius_deg=4.0, frame="equatorial")
    result = classify_sky_region(registry, region)

    assert result.status == "intersects"
    detector_ids = {match.detector_id for match in result.matches}
    assert {"main_lu", "main_ru"} <= detector_ids
    assert all(match.intersection_polygons_deg for match in result.matches)


def test_classify_circle_as_outside_all_detectors(registry):
    from et_coord import SkyCircleRegion, classify_sky_region

    region = SkyCircleRegion(lon_deg=0.0, lat_deg=0.0, radius_deg=2.0, frame="galactic")
    result = classify_sky_region(registry, region)

    assert result.status == "outside"
    assert result.matches == ()
