from __future__ import annotations

import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from astropy import units as u
from astropy_healpix import HEALPix
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from .geometry import (
    bilinear_forward_many,
    equatorial_to_galactic_vector,
    lonlat_to_vector,
    polygon_contains_points,
    project_vectors_to_tangent,
    vector_to_lonlat,
    vectors_to_lonlat,
)
from .principal_point import PRINCIPAL_POINT_FOCAL_MM
from .sky_region import (
    SkyRegion,
    classify_sky_region,
    sky_region_bounding_cap_equatorial,
    sky_region_contains_equatorial_vectors,
)


DEFAULT_GAIA_TARGET_EPOCH = 2000.0
GAIA_FILENAME_PATTERN = re.compile(r"healpix_n05_nested_(\d{5})\.csv$")
GAIA_HEALPIX_NSIDE = 32
GAIA_HEALPIX_ORDER = "nested"
GAIA_HEALPIX_MARGIN_DEG = 2.0
DETECTOR_INVERSE_GRID_SIZE = 65


@dataclass(frozen=True, slots=True)
class GaiaSourceFilter:
    g_mean_mag_min: float | None = None
    g_mean_mag_max: float | None = None
    bp_mean_mag_min: float | None = None
    bp_mean_mag_max: float | None = None
    rp_mean_mag_min: float | None = None
    rp_mean_mag_max: float | None = None
    parallax_min: float | None = None
    parallax_max: float | None = None
    pmra_min: float | None = None
    pmra_max: float | None = None
    pmdec_min: float | None = None
    pmdec_max: float | None = None

    def apply(self, frame: pd.DataFrame) -> pd.Series:
        mask = pd.Series(True, index=frame.index, dtype=bool)
        for column, lower, upper in (
            ("g_mean_mag", self.g_mean_mag_min, self.g_mean_mag_max),
            ("bp_mean_mag", self.bp_mean_mag_min, self.bp_mean_mag_max),
            ("rp_mean_mag", self.rp_mean_mag_min, self.rp_mean_mag_max),
            ("parallax", self.parallax_min, self.parallax_max),
            ("pmra", self.pmra_min, self.pmra_max),
            ("pmdec", self.pmdec_min, self.pmdec_max),
        ):
            if lower is not None:
                mask &= frame[column] >= lower
            if upper is not None:
                mask &= frame[column] <= upper
        return mask


@dataclass(slots=True)
class GaiaCatalog:
    catalog_dir: Path
    cache_size: int = 8
    healpix: HEALPix = field(init=False, repr=False)
    _pixel_margin_rad: float = field(init=False, repr=False)
    _catalog_files: dict[int, Path] = field(init=False, repr=False)
    _frame_cache: OrderedDict[int, pd.DataFrame] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.catalog_dir = Path(self.catalog_dir).expanduser().resolve()
        if not self.catalog_dir.exists():
            raise FileNotFoundError(f"Gaia catalog directory does not exist: {self.catalog_dir}")

        self.healpix = HEALPix(nside=GAIA_HEALPIX_NSIDE, order=GAIA_HEALPIX_ORDER)
        self._pixel_margin_rad = math.radians(GAIA_HEALPIX_MARGIN_DEG)
        self._catalog_files = self._discover_catalog_files()
        self._frame_cache: OrderedDict[int, pd.DataFrame] = OrderedDict()

    def available_pixels(self) -> tuple[int, ...]:
        return tuple(sorted(self._catalog_files))

    def candidate_pixels_for_cone(self, center_vector_eq: np.ndarray, radius_rad: float) -> list[int]:
        lon_deg, lat_deg = vector_to_lonlat(center_vector_eq)
        pixels = self.healpix.cone_search_lonlat(
            lon_deg * u.deg,
            lat_deg * u.deg,
            (radius_rad + self._pixel_margin_rad) * u.rad,
        )
        available = set(self._catalog_files)
        return [int(pixel) for pixel in np.unique(np.asarray(pixels, dtype=int)) if int(pixel) in available]

    def load_pixels(self, pixels: Iterable[int]) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for pixel in pixels:
            frame = self._load_single_pixel(int(pixel))
            if not frame.empty:
                frames.append(frame)
        if not frames:
            return pd.DataFrame(columns=_raw_catalog_columns())
        return pd.concat(frames, ignore_index=True)

    def _discover_catalog_files(self) -> dict[int, Path]:
        catalog_files: dict[int, Path] = {}
        for path in self.catalog_dir.glob("healpix_n05_nested_*.csv"):
            match = GAIA_FILENAME_PATTERN.match(path.name)
            if match is None:
                continue
            catalog_files[int(match.group(1))] = path
        return catalog_files

    def _load_single_pixel(self, pixel: int) -> pd.DataFrame:
        path = self._catalog_files.get(pixel)
        if path is None:
            return pd.DataFrame(columns=_raw_catalog_columns())

        cached = self._frame_cache.get(pixel)
        if cached is not None:
            self._frame_cache.move_to_end(pixel)
            return cached

        frame = pd.read_csv(path, dtype=_raw_catalog_dtypes())
        self._frame_cache[pixel] = frame
        while len(self._frame_cache) > self.cache_size:
            self._frame_cache.popitem(last=False)
        return frame


@dataclass(slots=True)
class _DetectorInverseInterpolator:
    detector_id: str
    center_vector: np.ndarray
    basis_x: np.ndarray
    basis_y: np.ndarray
    linear_u: LinearNDInterpolator
    linear_v: LinearNDInterpolator
    nearest_u: NearestNDInterpolator
    nearest_v: NearestNDInterpolator

    @classmethod
    def build(cls, detector, *, grid_size: int = DETECTOR_INVERSE_GRID_SIZE) -> "_DetectorInverseInterpolator":
        patch = detector.sky_patch
        if patch is None:
            raise ValueError(f"{detector.detector_id} does not have a sky patch attached.")

        samples = np.linspace(0.0, 1.0, grid_size)
        xy_points: list[np.ndarray] = []
        u_values: list[float] = []
        v_values: list[float] = []
        for u_value in samples:
            for v_value in samples:
                vector = patch.vector_at(float(u_value), float(v_value))
                xy = project_vectors_to_tangent(
                    vector,
                    patch.center_vector,
                    patch.tangent_basis_x,
                    patch.tangent_basis_y,
                )
                xy_points.append(np.asarray(xy, dtype=float))
                u_values.append(float(u_value))
                v_values.append(float(v_value))

        xy_array = np.asarray(xy_points, dtype=float)
        u_array = np.asarray(u_values, dtype=float)
        v_array = np.asarray(v_values, dtype=float)
        return cls(
            detector_id=detector.detector_id,
            center_vector=patch.center_vector,
            basis_x=patch.tangent_basis_x,
            basis_y=patch.tangent_basis_y,
            linear_u=LinearNDInterpolator(xy_array, u_array, fill_value=np.nan),
            linear_v=LinearNDInterpolator(xy_array, v_array, fill_value=np.nan),
            nearest_u=NearestNDInterpolator(xy_array, u_array),
            nearest_v=NearestNDInterpolator(xy_array, v_array),
        )

    def invert_vectors(self, vectors_eq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xy = project_vectors_to_tangent(vectors_eq, self.center_vector, self.basis_x, self.basis_y)
        u_values = np.asarray(self.linear_u(xy), dtype=float)
        v_values = np.asarray(self.linear_v(xy), dtype=float)
        missing = np.isnan(u_values) | np.isnan(v_values)
        if np.any(missing):
            u_values[missing] = np.asarray(self.nearest_u(xy[missing]), dtype=float)
            v_values[missing] = np.asarray(self.nearest_v(xy[missing]), dtype=float)
        return xy, u_values, v_values


_DETECTOR_INTERPOLATOR_CACHE: dict[tuple[object, ...], _DetectorInverseInterpolator] = {}


def query_detector_sources(
    registry,
    catalog: GaiaCatalog | str | Path,
    detector_id: str,
    *,
    filters: GaiaSourceFilter | None = None,
    include_coords: Iterable[str] = ("sky",),
    target_epoch: float = DEFAULT_GAIA_TARGET_EPOCH,
) -> pd.DataFrame:
    detector = registry.get_detector(detector_id)
    if detector.sky_patch is None:
        raise ValueError(f"{detector_id} does not have a sky patch attached.")

    catalog_obj = _coerce_catalog(catalog)
    pixels = catalog_obj.candidate_pixels_for_cone(
        detector.sky_patch.center_vector,
        detector.sky_patch.max_center_angle_rad,
    )
    frame = catalog_obj.load_pixels(pixels)
    prepared = _prepare_catalog_frame(frame, filters=filters, target_epoch=target_epoch)
    if prepared.empty:
        return _empty_source_frame(include_coords)

    vectors_eq = lonlat_to_vector(
        prepared["ra_deg"].to_numpy(dtype=float),
        prepared["dec_deg"].to_numpy(dtype=float),
    )
    points_xy = project_vectors_to_tangent(
        vectors_eq,
        detector.sky_patch.center_vector,
        detector.sky_patch.tangent_basis_x,
        detector.sky_patch.tangent_basis_y,
    )
    inside = polygon_contains_points(points_xy, detector.sky_patch.boundary_polygon_xy)
    selected = prepared.loc[inside].copy()
    if selected.empty:
        return _empty_source_frame(include_coords)

    selected["detector_id"] = detector_id
    _append_detector_coordinates(
        selected,
        detector,
        vectors_eq[inside],
        include_coords=include_coords,
    )
    return _finalize_source_frame(selected, include_coords)


def query_region_sources(
    registry,
    catalog: GaiaCatalog | str | Path,
    region: SkyRegion,
    *,
    filters: GaiaSourceFilter | None = None,
    include_coords: Iterable[str] = ("sky",),
    target_epoch: float = DEFAULT_GAIA_TARGET_EPOCH,
) -> pd.DataFrame:
    match = classify_sky_region(registry, region)
    if match.status == "outside":
        return _empty_source_frame(include_coords)

    catalog_obj = _coerce_catalog(catalog)
    center_eq, radius_rad = sky_region_bounding_cap_equatorial(region)
    pixels = catalog_obj.candidate_pixels_for_cone(center_eq, radius_rad)
    frame = catalog_obj.load_pixels(pixels)
    prepared = _prepare_catalog_frame(frame, filters=filters, target_epoch=target_epoch)
    if prepared.empty:
        return _empty_source_frame(include_coords)

    vectors_eq = lonlat_to_vector(
        prepared["ra_deg"].to_numpy(dtype=float),
        prepared["dec_deg"].to_numpy(dtype=float),
    )
    inside_region = sky_region_contains_equatorial_vectors(region, vectors_eq)
    region_sources = prepared.loc[inside_region].copy()
    if region_sources.empty:
        return _empty_source_frame(include_coords)

    region_vectors_eq = vectors_eq[inside_region]
    frames: list[pd.DataFrame] = []
    for detector_match in match.matches:
        detector = registry.get_detector(detector_match.detector_id)
        if detector.sky_patch is None:
            continue
        points_xy = project_vectors_to_tangent(
            region_vectors_eq,
            detector.sky_patch.center_vector,
            detector.sky_patch.tangent_basis_x,
            detector.sky_patch.tangent_basis_y,
        )
        inside_detector = polygon_contains_points(points_xy, detector.sky_patch.boundary_polygon_xy)
        if not np.any(inside_detector):
            continue

        detector_frame = region_sources.loc[inside_detector].copy()
        detector_frame["detector_id"] = detector.detector_id
        _append_detector_coordinates(
            detector_frame,
            detector,
            region_vectors_eq[inside_detector],
            include_coords=include_coords,
        )
        frames.append(detector_frame)

    if not frames:
        return _empty_source_frame(include_coords)

    combined = pd.concat(frames, ignore_index=True)
    return _finalize_source_frame(combined, include_coords)


def _prepare_catalog_frame(
    frame: pd.DataFrame,
    *,
    filters: GaiaSourceFilter | None,
    target_epoch: float,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=_prepared_catalog_columns())

    filtered = frame.copy()
    if filters is not None:
        filtered = filtered.loc[filters.apply(filtered)].copy()
    if filtered.empty:
        return pd.DataFrame(columns=_prepared_catalog_columns())

    ra_deg, dec_deg = _propagate_catalog_positions(filtered, target_epoch)
    vectors_eq = lonlat_to_vector(ra_deg, dec_deg)
    l_deg, b_deg = vectors_to_lonlat(equatorial_to_galactic_vector(vectors_eq))
    filtered["ra_deg"] = ra_deg
    filtered["dec_deg"] = dec_deg
    filtered["l_deg"] = l_deg
    filtered["b_deg"] = b_deg
    filtered["target_epoch"] = float(target_epoch)
    return filtered


def _propagate_catalog_positions(frame: pd.DataFrame, target_epoch: float) -> tuple[np.ndarray, np.ndarray]:
    raw_ra = frame["ra"].to_numpy(dtype=float)
    raw_dec = frame["dec"].to_numpy(dtype=float)
    ref_epoch = frame["ref_epoch"].to_numpy(dtype=float)
    pmra = frame["pmra"].fillna(0.0).to_numpy(dtype=float)
    pmdec = frame["pmdec"].fillna(0.0).to_numpy(dtype=float)

    dt_year = float(target_epoch) - ref_epoch
    cos_dec = np.cos(np.deg2rad(raw_dec))
    safe_cos_dec = np.where(np.abs(cos_dec) < 1e-12, np.nan, cos_dec)
    delta_dec_deg = pmdec * dt_year / (1000.0 * 3600.0)
    delta_ra_deg = np.divide(
        pmra * dt_year,
        1000.0 * 3600.0 * safe_cos_dec,
        out=np.zeros_like(pmra, dtype=float),
        where=np.isfinite(safe_cos_dec),
    )

    ra_deg = (raw_ra + delta_ra_deg) % 360.0
    dec_deg = np.clip(raw_dec + delta_dec_deg, -90.0, 90.0)
    return ra_deg.astype(float), dec_deg.astype(float)


def _append_detector_coordinates(
    frame: pd.DataFrame,
    detector,
    vectors_eq: np.ndarray,
    *,
    include_coords: Iterable[str],
) -> None:
    include = _normalize_include_coords(include_coords)
    if not {"pixel", "focal", "field"} & include:
        return

    interpolator = _detector_inverse_interpolator(detector)
    _, u_values, v_values = interpolator.invert_vectors(vectors_eq)
    frame["u"] = u_values
    frame["v"] = v_values
    frame["inside_detector"] = (u_values >= -1e-8) & (u_values <= 1.0 + 1e-8) & (v_values >= -1e-8) & (v_values <= 1.0 + 1e-8)

    if "pixel" in include:
        frame["xpix"] = u_values * detector.pixel_width
        frame["ypix"] = v_values * detector.pixel_height

    if "focal" in include:
        focal_xy = bilinear_forward_many(detector.focal_corners, u_values, v_values)
        frame["focal_x_mm"] = focal_xy[:, 0]
        frame["focal_y_mm"] = focal_xy[:, 1]

    if "field" in include:
        field_xy = bilinear_forward_many(detector.field_corners, u_values, v_values)
        frame["field_x_deg"] = field_xy[:, 0]
        frame["field_y_deg"] = field_xy[:, 1]


def _finalize_source_frame(frame: pd.DataFrame, include_coords: Iterable[str]) -> pd.DataFrame:
    include = _normalize_include_coords(include_coords)
    ordered_columns = [
        "source_id",
        "detector_id",
        "ra_deg",
        "dec_deg",
        "l_deg",
        "b_deg",
        "target_epoch",
        "g_mean_mag",
        "bp_mean_mag",
        "rp_mean_mag",
        "pmra",
        "pmdec",
        "parallax",
    ]
    if "pixel" in include:
        ordered_columns.extend(["u", "v", "xpix", "ypix", "inside_detector"])
    if "focal" in include:
        ordered_columns.extend(["focal_x_mm", "focal_y_mm"])
    if "field" in include:
        ordered_columns.extend(["field_x_deg", "field_y_deg"])

    available_columns = [column for column in ordered_columns if column in frame.columns]
    return frame.loc[:, available_columns].sort_values(
        by=["detector_id", "g_mean_mag", "source_id"],
        kind="stable",
    ).reset_index(drop=True)


def _empty_source_frame(include_coords: Iterable[str]) -> pd.DataFrame:
    include = _normalize_include_coords(include_coords)
    columns = [
        "source_id",
        "detector_id",
        "ra_deg",
        "dec_deg",
        "l_deg",
        "b_deg",
        "target_epoch",
        "g_mean_mag",
        "bp_mean_mag",
        "rp_mean_mag",
        "pmra",
        "pmdec",
        "parallax",
    ]
    if "pixel" in include:
        columns.extend(["u", "v", "xpix", "ypix", "inside_detector"])
    if "focal" in include:
        columns.extend(["focal_x_mm", "focal_y_mm"])
    if "field" in include:
        columns.extend(["field_x_deg", "field_y_deg"])
    return pd.DataFrame(columns=columns)


def _normalize_include_coords(include_coords: Iterable[str]) -> set[str]:
    normalized = {item.lower().strip() for item in include_coords}
    allowed = {"sky", "pixel", "focal", "field"}
    unknown = normalized - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unsupported coordinate requests: {names}")
    return normalized


def _coerce_catalog(catalog: GaiaCatalog | str | Path) -> GaiaCatalog:
    if isinstance(catalog, GaiaCatalog):
        return catalog
    return GaiaCatalog(Path(catalog))


def _detector_inverse_interpolator(detector) -> _DetectorInverseInterpolator:
    key = (
        detector.detector_id,
        detector.focal_corners.tobytes(),
        detector.field_corners.tobytes(),
        PRINCIPAL_POINT_FOCAL_MM,
    )
    cached = _DETECTOR_INTERPOLATOR_CACHE.get(key)
    if cached is None:
        cached = _DetectorInverseInterpolator.build(detector)
        _DETECTOR_INTERPOLATOR_CACHE[key] = cached
    return cached


def _raw_catalog_columns() -> list[str]:
    return [
        "source_id",
        "ra",
        "dec",
        "g_mean_mag",
        "bp_mean_mag",
        "rp_mean_mag",
        "pmra",
        "pmdec",
        "ref_epoch",
        "parallax",
    ]


def _prepared_catalog_columns() -> list[str]:
    return _raw_catalog_columns() + ["ra_deg", "dec_deg", "l_deg", "b_deg", "target_epoch", "detector_id"]


def _raw_catalog_dtypes() -> dict[str, str]:
    return {
        "source_id": "int64",
        "ra": "float64",
        "dec": "float64",
        "g_mean_mag": "float64",
        "bp_mean_mag": "float64",
        "rp_mean_mag": "float64",
        "pmra": "float64",
        "pmdec": "float64",
        "ref_epoch": "float64",
        "parallax": "float64",
    }
