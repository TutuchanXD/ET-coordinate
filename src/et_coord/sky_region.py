from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

from .geometry import (
    angular_distance_rad,
    build_tangent_basis,
    equatorial_to_galactic_vector,
    galactic_to_equatorial_vector,
    lonlat_to_vector,
    mean_unit_vector,
    normalize_vectors,
    polygon_contains_points,
    project_vectors_to_tangent,
    tangent_xy_to_vector,
    vector_to_lonlat,
    vectors_to_lonlat,
)
from .models import Registry


FloatArray = NDArray[np.float64]
SkyFrame = str
CIRCLE_BOUNDARY_SAMPLES = 180


@dataclass(frozen=True, slots=True)
class SkyCircleRegion:
    lon_deg: float
    lat_deg: float
    radius_deg: float
    frame: SkyFrame = "equatorial"

    def __post_init__(self) -> None:
        if self.radius_deg <= 0.0:
            raise ValueError("radius_deg must be positive.")


@dataclass(frozen=True, slots=True)
class SkyPolygonRegion:
    vertices_deg: tuple[tuple[float, float], ...]
    frame: SkyFrame = "equatorial"

    def __post_init__(self) -> None:
        if len(self.vertices_deg) < 3:
            raise ValueError("A sky polygon region needs at least three vertices.")


SkyRegion = SkyCircleRegion | SkyPolygonRegion


@dataclass(frozen=True, slots=True)
class DetectorRegionMatch:
    detector_id: str
    relation: str
    intersection_polygons_deg: tuple[tuple[tuple[float, float], ...], ...]


@dataclass(frozen=True, slots=True)
class SkyRegionMatchResult:
    status: str
    frame: SkyFrame
    matches: tuple[DetectorRegionMatch, ...]


@dataclass(frozen=True, slots=True)
class SkyPointMatchResult:
    status: str
    frame: SkyFrame
    lon_deg: float
    lat_deg: float
    ra_deg: float
    dec_deg: float
    l_deg: float
    b_deg: float
    detector_ids: tuple[str, ...]


def classify_sky_point(
    registry: Registry,
    lon_deg: float,
    lat_deg: float,
    *,
    frame: SkyFrame = "equatorial",
) -> SkyPointMatchResult:
    normalized_frame = _normalize_frame(frame)
    vector_eq = _lonlat_to_equatorial_vector(lon_deg, lat_deg, normalized_frame)
    ra_deg, dec_deg = vector_to_lonlat(vector_eq)
    l_deg, b_deg = vector_to_lonlat(equatorial_to_galactic_vector(vector_eq))

    detector_ids = tuple(
        detector_id
        for detector_id in registry.detectors
        if registry.detectors[detector_id].sky_patch is not None
        and registry.detectors[detector_id].sky_patch.contains_vector(vector_eq)
    )
    return SkyPointMatchResult(
        status="inside" if detector_ids else "outside",
        frame=normalized_frame,
        lon_deg=float(lon_deg),
        lat_deg=float(lat_deg),
        ra_deg=float(ra_deg),
        dec_deg=float(dec_deg),
        l_deg=float(l_deg),
        b_deg=float(b_deg),
        detector_ids=detector_ids,
    )


def classify_sky_region(registry: Registry, region: SkyRegion) -> SkyRegionMatchResult:
    frame = _normalize_frame(region.frame)
    boundary_eq = sky_region_boundary_vectors_equatorial(region)
    center_eq, region_radius_rad = sky_region_bounding_cap_equatorial(region)

    matches: list[DetectorRegionMatch] = []
    for detector_id, detector in registry.detectors.items():
        if detector.sky_patch is None:
            continue
        center_distance = angular_distance_rad(detector.sky_patch.center_vector, center_eq)
        if center_distance > detector.sky_patch.max_center_angle_rad + region_radius_rad + math.radians(1.0):
            continue

        relation, polygons = _detector_region_relation(detector, boundary_eq, frame)
        if relation is None:
            continue
        matches.append(
            DetectorRegionMatch(
                detector_id=detector_id,
                relation=relation,
                intersection_polygons_deg=polygons,
            )
        )

    if not matches:
        status = "outside"
    elif any(match.relation == "contains_region" for match in matches):
        status = "contained"
    else:
        status = "intersects"

    return SkyRegionMatchResult(status=status, frame=frame, matches=tuple(matches))


def sky_region_boundary_vectors_equatorial(region: SkyRegion) -> FloatArray:
    frame = _normalize_frame(region.frame)
    if isinstance(region, SkyCircleRegion):
        center_eq = _lonlat_to_equatorial_vector(region.lon_deg, region.lat_deg, frame)
        basis_x, basis_y = build_tangent_basis(center_eq)
        theta = np.linspace(0.0, 2.0 * math.pi, CIRCLE_BOUNDARY_SAMPLES, endpoint=False)
        radius_rad = math.radians(region.radius_deg)
        boundary = (
            math.cos(radius_rad) * center_eq[np.newaxis, :]
            + math.sin(radius_rad)
            * (
                np.cos(theta)[:, np.newaxis] * basis_x[np.newaxis, :]
                + np.sin(theta)[:, np.newaxis] * basis_y[np.newaxis, :]
            )
        )
        return normalize_vectors(boundary)

    vertices = np.asarray(region.vertices_deg, dtype=float)
    return _lonlat_to_equatorial_vectors(vertices[:, 0], vertices[:, 1], frame)


def sky_region_bounding_cap_equatorial(region: SkyRegion) -> tuple[FloatArray, float]:
    frame = _normalize_frame(region.frame)
    if isinstance(region, SkyCircleRegion):
        center_eq = _lonlat_to_equatorial_vector(region.lon_deg, region.lat_deg, frame)
        return center_eq, math.radians(region.radius_deg)

    boundary_eq = sky_region_boundary_vectors_equatorial(region)
    center_eq = mean_unit_vector(boundary_eq)
    radius_rad = max(angular_distance_rad(center_eq, vector) for vector in boundary_eq)
    return center_eq, float(radius_rad)


def sky_region_contains_equatorial_vectors(region: SkyRegion, vectors_eq: FloatArray) -> NDArray[np.bool_]:
    vectors = normalize_vectors(np.asarray(vectors_eq, dtype=float))
    if vectors.ndim == 1:
        vectors = vectors[np.newaxis, :]

    if isinstance(region, SkyCircleRegion):
        center_eq, radius_rad = sky_region_bounding_cap_equatorial(region)
        dots = np.clip(vectors @ center_eq, -1.0, 1.0)
        return np.arccos(dots) <= radius_rad

    boundary_eq = sky_region_boundary_vectors_equatorial(region)
    region_center = mean_unit_vector(boundary_eq)
    basis_x, basis_y = build_tangent_basis(region_center)
    polygon_xy = project_vectors_to_tangent(boundary_eq, region_center, basis_x, basis_y)
    points_xy = project_vectors_to_tangent(vectors, region_center, basis_x, basis_y)
    return polygon_contains_points(points_xy, polygon_xy)


def _detector_region_relation(
    detector,
    boundary_eq: FloatArray,
    frame: SkyFrame,
) -> tuple[str | None, tuple[tuple[tuple[float, float], ...], ...]]:
    patch = detector.sky_patch
    if patch is None:
        return None, ()

    detector_polygon = _polygon_from_xy(patch.boundary_polygon_xy)
    region_xy = project_vectors_to_tangent(
        boundary_eq,
        patch.center_vector,
        patch.tangent_basis_x,
        patch.tangent_basis_y,
    )
    region_polygon = _polygon_from_xy(region_xy)
    if detector_polygon.is_empty or region_polygon.is_empty:
        return None, ()

    intersection = make_valid(region_polygon.intersection(detector_polygon))
    if intersection.is_empty:
        return None, ()

    if detector_polygon.covers(region_polygon):
        relation = "contains_region"
    elif region_polygon.covers(detector_polygon):
        relation = "contains_detector"
    else:
        relation = "intersects"

    polygons = _geometry_to_frame_polygons(
        intersection,
        patch.center_vector,
        patch.tangent_basis_x,
        patch.tangent_basis_y,
        frame,
    )
    return relation, polygons


def _geometry_to_frame_polygons(
    geometry,
    center_vector: FloatArray,
    basis_x: FloatArray,
    basis_y: FloatArray,
    frame: SkyFrame,
) -> tuple[tuple[tuple[float, float], ...], ...]:
    polygons = _extract_polygons(geometry)
    serialized: list[tuple[tuple[float, float], ...]] = []
    for polygon in polygons:
        coords = np.asarray(polygon.exterior.coords[:-1], dtype=float)
        if len(coords) < 3:
            continue
        vectors_eq = tangent_xy_to_vector(coords, center_vector, basis_x, basis_y)
        lon_deg, lat_deg = _equatorial_vectors_to_frame_lonlat(vectors_eq, frame)
        serialized.append(
            tuple((float(lon), float(lat)) for lon, lat in zip(lon_deg.tolist(), lat_deg.tolist(), strict=True))
        )
    return tuple(serialized)


def _extract_polygons(geometry) -> list[Polygon]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    if isinstance(geometry, GeometryCollection):
        polygons: list[Polygon] = []
        for geom in geometry.geoms:
            polygons.extend(_extract_polygons(geom))
        return polygons
    return []


def _polygon_from_xy(xy: FloatArray) -> Polygon:
    polygon = Polygon(np.asarray(xy, dtype=float))
    if polygon.is_empty:
        return polygon
    if not polygon.is_valid:
        polygon = make_valid(polygon)
        if isinstance(polygon, (MultiPolygon, GeometryCollection)):
            polygons = _extract_polygons(polygon)
            return max(polygons, key=lambda item: item.area) if polygons else Polygon()
    return polygon


def _normalize_frame(frame: SkyFrame) -> SkyFrame:
    normalized = frame.lower().strip()
    aliases = {
        "equatorial": "equatorial",
        "eq": "equatorial",
        "icrs": "equatorial",
        "ra_dec": "equatorial",
        "radec": "equatorial",
        "galactic": "galactic",
        "gal": "galactic",
        "lb": "galactic",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported sky frame {frame!r}.") from exc


def _lonlat_to_equatorial_vector(lon_deg: float, lat_deg: float, frame: SkyFrame) -> FloatArray:
    vector = lonlat_to_vector(lon_deg, lat_deg)
    if frame == "equatorial":
        return vector
    return galactic_to_equatorial_vector(vector)


def _lonlat_to_equatorial_vectors(lon_deg: FloatArray, lat_deg: FloatArray, frame: SkyFrame) -> FloatArray:
    vectors = lonlat_to_vector(lon_deg, lat_deg)
    if frame == "equatorial":
        return vectors
    return galactic_to_equatorial_vector(vectors)


def _equatorial_vectors_to_frame_lonlat(vectors_eq: FloatArray, frame: SkyFrame) -> tuple[FloatArray, FloatArray]:
    if frame == "equatorial":
        return vectors_to_lonlat(vectors_eq)
    return vectors_to_lonlat(equatorial_to_galactic_vector(vectors_eq))
