from __future__ import annotations

from collections.abc import Iterable

from .focal_field import focal_to_local
from .focal_pixel import local_to_pixel
from .models import PrincipalPointResult, Registry


PRINCIPAL_POINT_FOCAL_MM = (0.0, 0.0)


def detector_principal_point(
    registry: Registry,
    detector_id: str,
    *,
    focal_point_mm: tuple[float, float] = PRINCIPAL_POINT_FOCAL_MM,
) -> PrincipalPointResult:
    detector = registry.get_detector(detector_id)
    focal_x_mm, focal_y_mm = _normalize_focal_point(focal_point_mm)
    u, v = focal_to_local(
        detector,
        focal_x_mm,
        focal_y_mm,
        max_iter=registry.config.focal_field_newton_max_iter,
        tol=registry.config.focal_field_newton_tol,
        clip_bounds=None,
    )
    xpix, ypix = local_to_pixel(detector, u, v)
    return PrincipalPointResult(
        detector_id=detector_id,
        focal_x_mm=focal_x_mm,
        focal_y_mm=focal_y_mm,
        u=u,
        v=v,
        xpix=xpix,
        ypix=ypix,
        inside_detector=(0.0 <= u <= 1.0) and (0.0 <= v <= 1.0),
    )


def all_detector_principal_points(
    registry: Registry,
    *,
    focal_point_mm: tuple[float, float] = PRINCIPAL_POINT_FOCAL_MM,
    detector_ids: Iterable[str] | None = None,
) -> dict[str, PrincipalPointResult]:
    detector_order = detector_ids if detector_ids is not None else registry.detectors.keys()
    return {
        detector_id: detector_principal_point(
            registry,
            detector_id,
            focal_point_mm=focal_point_mm,
        )
        for detector_id in detector_order
    }


def _normalize_focal_point(focal_point_mm: tuple[float, float]) -> tuple[float, float]:
    focal_x_mm, focal_y_mm = focal_point_mm
    return float(focal_x_mm), float(focal_y_mm)
