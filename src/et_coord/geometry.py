from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


EQUATORIAL_TO_GALACTIC = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669],
    ],
    dtype=float,
)
GALACTIC_TO_EQUATORIAL = EQUATORIAL_TO_GALACTIC.T


def normalize_vectors(vectors: FloatArray) -> FloatArray:
    array = np.asarray(vectors, dtype=float)
    if array.ndim == 1:
        norm = np.linalg.norm(array)
        if norm == 0.0:
            raise ValueError("Cannot normalize a zero-length vector.")
        return array / norm

    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Cannot normalize zero-length vectors.")
    return array / norms


def mean_unit_vector(vectors: FloatArray) -> FloatArray:
    return normalize_vectors(np.mean(np.asarray(vectors, dtype=float), axis=0))


def lonlat_to_vector(lon_deg: float | FloatArray, lat_deg: float | FloatArray) -> FloatArray:
    lon_rad = np.deg2rad(lon_deg)
    lat_rad = np.deg2rad(lat_deg)
    cos_lat = np.cos(lat_rad)
    x = cos_lat * np.cos(lon_rad)
    y = cos_lat * np.sin(lon_rad)
    z = np.sin(lat_rad)
    vector = np.stack([x, y, z], axis=-1)
    return normalize_vectors(vector)


def vector_to_lonlat(vector: FloatArray) -> tuple[float, float]:
    unit = normalize_vectors(vector)
    lon = math.degrees(math.atan2(unit[1], unit[0])) % 360.0
    lat = math.degrees(math.asin(float(np.clip(unit[2], -1.0, 1.0))))
    return lon, lat


def vectors_to_lonlat(vectors: FloatArray) -> tuple[FloatArray, FloatArray]:
    array = normalize_vectors(np.asarray(vectors, dtype=float))
    if array.ndim == 1:
        lon, lat = vector_to_lonlat(array)
        return np.array([lon], dtype=float), np.array([lat], dtype=float)

    lon = np.degrees(np.arctan2(array[:, 1], array[:, 0])) % 360.0
    lat = np.degrees(np.arcsin(np.clip(array[:, 2], -1.0, 1.0)))
    return lon.astype(float), lat.astype(float)


def rotate_vectors(matrix: FloatArray, vectors: FloatArray) -> FloatArray:
    array = np.asarray(vectors, dtype=float)
    if array.ndim == 1:
        return normalize_vectors(matrix @ array)
    return normalize_vectors(array @ matrix.T)


def galactic_to_equatorial_vector(galactic_vector: FloatArray) -> FloatArray:
    return rotate_vectors(GALACTIC_TO_EQUATORIAL, galactic_vector)


def equatorial_to_galactic_vector(equatorial_vector: FloatArray) -> FloatArray:
    return rotate_vectors(EQUATORIAL_TO_GALACTIC, equatorial_vector)


def angular_distance_rad(a: FloatArray, b: FloatArray) -> float:
    unit_a = normalize_vectors(a)
    unit_b = normalize_vectors(b)
    dot = float(np.clip(np.dot(unit_a, unit_b), -1.0, 1.0))
    return float(math.acos(dot))


def angular_distance_arcsec(a: FloatArray, b: FloatArray) -> float:
    return math.degrees(angular_distance_rad(a, b)) * 3600.0


def sort_detector_corner_rows(rows) -> tuple[FloatArray, FloatArray]:
    focal = rows[["x_mm", "y_mm"]].to_numpy(dtype=float)
    field = rows[["x_deg", "y_deg"]].to_numpy(dtype=float)
    x_min = float(np.min(focal[:, 0]))
    x_max = float(np.max(focal[:, 0]))
    y_min = float(np.min(focal[:, 1]))
    y_max = float(np.max(focal[:, 1]))
    targets = np.array(
        [
            [x_max, y_min],  # p00: bottom-left in pixel coordinates
            [x_min, y_min],  # p10: bottom-right
            [x_min, y_max],  # p11: top-right
            [x_max, y_max],  # p01: top-left
        ],
        dtype=float,
    )

    remaining = list(range(len(focal)))
    order: list[int] = []
    for target in targets:
        best_index = min(
            remaining,
            key=lambda index: float(np.linalg.norm(focal[index] - target)),
        )
        order.append(best_index)
        remaining.remove(best_index)

    return focal[order], field[order]


def bilinear_forward(corners: FloatArray, u: float, v: float) -> FloatArray:
    p00, p10, p11, p01 = np.asarray(corners, dtype=float)
    return (
        (1.0 - u) * (1.0 - v) * p00
        + u * (1.0 - v) * p10
        + u * v * p11
        + (1.0 - u) * v * p01
    )


def bilinear_inverse(
    corners: FloatArray,
    point: FloatArray,
    *,
    max_iter: int = 25,
    tol: float = 1e-12,
    clip_bounds: tuple[float, float] | None = (-0.25, 1.25),
) -> tuple[float, float]:
    point = np.asarray(point, dtype=float)
    p00, p10, p11, p01 = np.asarray(corners, dtype=float)
    b = p10 - p00
    c = p01 - p00
    d = p11 - p10 - p01 + p00
    matrix = np.column_stack([b, c])
    uv, *_ = np.linalg.lstsq(matrix, point - p00, rcond=None)
    uv = uv.astype(float)
    if clip_bounds is not None:
        clip_min, clip_max = clip_bounds
        uv = np.clip(uv, clip_min, clip_max)

    for _ in range(max_iter):
        u, v = float(uv[0]), float(uv[1])
        residual = bilinear_forward(corners, u, v) - point
        if np.linalg.norm(residual, ord=np.inf) <= tol:
            break

        jacobian = np.column_stack([b + d * v, c + d * u])
        try:
            delta = np.linalg.solve(jacobian, residual)
        except np.linalg.LinAlgError:
            delta, *_ = np.linalg.lstsq(jacobian, residual, rcond=None)

        uv = uv - delta
        if clip_bounds is not None:
            uv = np.clip(uv, clip_min, clip_max)
        if np.linalg.norm(delta, ord=np.inf) <= tol:
            break

    return float(uv[0]), float(uv[1])


def build_tangent_basis(center_vector: FloatArray) -> tuple[FloatArray, FloatArray]:
    center = normalize_vectors(center_vector)
    reference = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(center, reference))) > 0.9:
        reference = np.array([1.0, 0.0, 0.0], dtype=float)

    basis_x = normalize_vectors(np.cross(reference, center))
    basis_y = normalize_vectors(np.cross(center, basis_x))
    return basis_x, basis_y


def project_vectors_to_tangent(
    vectors: FloatArray,
    center_vector: FloatArray,
    basis_x: FloatArray,
    basis_y: FloatArray,
) -> FloatArray:
    array = np.asarray(vectors, dtype=float)
    squeeze = array.ndim == 1
    if squeeze:
        array = array[np.newaxis, :]

    denom = array @ center_vector
    projected = np.column_stack(
        [
            (array @ basis_x) / denom,
            (array @ basis_y) / denom,
        ]
    )
    return projected[0] if squeeze else projected


def tangent_xy_to_vector(
    xy: FloatArray,
    center_vector: FloatArray,
    basis_x: FloatArray,
    basis_y: FloatArray,
) -> FloatArray:
    array = np.asarray(xy, dtype=float)
    squeeze = array.ndim == 1
    if squeeze:
        array = array[np.newaxis, :]

    vectors = (
        center_vector[np.newaxis, :]
        + array[:, [0]] * basis_x[np.newaxis, :]
        + array[:, [1]] * basis_y[np.newaxis, :]
    )
    normalized = normalize_vectors(vectors)
    return normalized[0] if squeeze else normalized


def polygon_contains_point(point_xy: Iterable[float], polygon_xy: FloatArray) -> bool:
    x, y = point_xy
    polygon = np.asarray(polygon_xy, dtype=float)
    inside = False
    for index in range(len(polygon)):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % len(polygon)]
        intersects = ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-15) + x1
        )
        if intersects:
            inside = not inside
    return inside


def polygon_contains_points(points_xy: FloatArray, polygon_xy: FloatArray) -> NDArray[np.bool_]:
    points = np.asarray(points_xy, dtype=float)
    polygon = np.asarray(polygon_xy, dtype=float)
    if points.ndim == 1:
        points = points[np.newaxis, :]

    x = points[:, 0]
    y = points[:, 1]
    x1 = polygon[:, 0]
    y1 = polygon[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)

    intersects = ((y1 > y[:, None]) != (y2 > y[:, None])) & (
        x[:, None] < (x2 - x1) * (y[:, None] - y1) / ((y2 - y1) + 1e-15) + x1
    )
    return np.count_nonzero(intersects, axis=1) % 2 == 1


def bilinear_forward_many(corners: FloatArray, u: FloatArray, v: FloatArray) -> FloatArray:
    uv_u = np.asarray(u, dtype=float)
    uv_v = np.asarray(v, dtype=float)
    p00, p10, p11, p01 = np.asarray(corners, dtype=float)
    return (
        ((1.0 - uv_u) * (1.0 - uv_v))[:, np.newaxis] * p00[np.newaxis, :]
        + (uv_u * (1.0 - uv_v))[:, np.newaxis] * p10[np.newaxis, :]
        + (uv_u * uv_v)[:, np.newaxis] * p11[np.newaxis, :]
        + ((1.0 - uv_u) * uv_v)[:, np.newaxis] * p01[np.newaxis, :]
    )


def interpolate_unit_vectors(
    parameters: FloatArray,
    vectors: FloatArray,
    position: float | FloatArray,
) -> FloatArray:
    sample_positions = np.asarray(position, dtype=float)
    squeeze = sample_positions.ndim == 0
    if squeeze:
        sample_positions = sample_positions[np.newaxis]

    interpolated = np.column_stack(
        [
            np.interp(sample_positions, parameters, vectors[:, axis])
            for axis in range(vectors.shape[1])
        ]
    )
    interpolated = normalize_vectors(interpolated)
    return interpolated[0] if squeeze else interpolated
