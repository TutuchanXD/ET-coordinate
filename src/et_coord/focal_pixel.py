from __future__ import annotations

from .models import DetectorSpec


def local_to_pixel(detector: DetectorSpec, u: float, v: float) -> tuple[float, float]:
    return float(u * detector.pixel_width), float(v * detector.pixel_height)


def pixel_to_local(detector: DetectorSpec, xpix: float, ypix: float) -> tuple[float, float]:
    return float(xpix / detector.pixel_width), float(ypix / detector.pixel_height)


def focal_to_pixel(detector: DetectorSpec, u: float, v: float) -> tuple[float, float]:
    return local_to_pixel(detector, u, v)


def pixel_to_focal(detector: DetectorSpec, xpix: float, ypix: float) -> tuple[float, float]:
    return pixel_to_local(detector, xpix, ypix)
