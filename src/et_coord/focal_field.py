from __future__ import annotations

import numpy as np

from .geometry import bilinear_forward, bilinear_inverse
from .models import DetectorSpec


def local_to_focal(detector: DetectorSpec, u: float, v: float) -> tuple[float, float]:
    point = bilinear_forward(detector.focal_corners, u, v)
    return float(point[0]), float(point[1])


def focal_to_local(
    detector: DetectorSpec,
    x_mm: float,
    y_mm: float,
    *,
    max_iter: int,
    tol: float,
    clip_bounds: tuple[float, float] | None = (-0.25, 1.25),
) -> tuple[float, float]:
    return bilinear_inverse(
        detector.focal_corners,
        np.array([x_mm, y_mm], dtype=float),
        max_iter=max_iter,
        tol=tol,
        clip_bounds=clip_bounds,
    )


def local_to_field(detector: DetectorSpec, u: float, v: float) -> tuple[float, float]:
    point = bilinear_forward(detector.field_corners, u, v)
    return float(point[0]), float(point[1])


def field_to_local(
    detector: DetectorSpec,
    field_x_deg: float,
    field_y_deg: float,
    *,
    max_iter: int,
    tol: float,
    clip_bounds: tuple[float, float] | None = (-0.25, 1.25),
) -> tuple[float, float]:
    return bilinear_inverse(
        detector.field_corners,
        np.array([field_x_deg, field_y_deg], dtype=float),
        max_iter=max_iter,
        tol=tol,
        clip_bounds=clip_bounds,
    )


def focal_to_field(
    detector: DetectorSpec,
    x_mm: float,
    y_mm: float,
    *,
    max_iter: int,
    tol: float,
    clip_bounds: tuple[float, float] | None = (-0.25, 1.25),
) -> tuple[float, float]:
    u, v = focal_to_local(
        detector,
        x_mm,
        y_mm,
        max_iter=max_iter,
        tol=tol,
        clip_bounds=clip_bounds,
    )
    return local_to_field(detector, u, v)


def field_to_focal(
    detector: DetectorSpec,
    field_x_deg: float,
    field_y_deg: float,
    *,
    max_iter: int,
    tol: float,
    clip_bounds: tuple[float, float] | None = (-0.25, 1.25),
) -> tuple[float, float]:
    u, v = field_to_local(
        detector,
        field_x_deg,
        field_y_deg,
        max_iter=max_iter,
        tol=tol,
        clip_bounds=clip_bounds,
    )
    return local_to_focal(detector, u, v)
