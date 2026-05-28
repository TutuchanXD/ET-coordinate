from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .config import ETCoordConfig


FloatArray = NDArray[np.float64]


@dataclass(slots=True)
class EdgeCurve:
    detector_id: str
    edge_name: str
    parameters: FloatArray
    vectors: FloatArray

    def sample(self, position: float | FloatArray) -> FloatArray:
        from .geometry import interpolate_unit_vectors

        return interpolate_unit_vectors(self.parameters, self.vectors, position)


@dataclass(slots=True)
class SkyPatch:
    detector_id: str
    edges: dict[str, EdgeCurve]
    corners: FloatArray
    center_vector: FloatArray
    tangent_basis_x: FloatArray
    tangent_basis_y: FloatArray
    boundary_loop_vectors: FloatArray
    boundary_polygon_xy: FloatArray
    max_center_angle_rad: float

    def vector_at(self, u: float, v: float) -> FloatArray:
        from .sky_patch import evaluate_sky_patch

        return evaluate_sky_patch(self, u, v)

    def contains_vector(self, vector: FloatArray) -> bool:
        from .sky_patch import patch_contains_vector

        return patch_contains_vector(self, vector)


@dataclass(slots=True)
class DetectorSpec:
    detector_id: str
    detector_type: str
    focal_corners: FloatArray
    field_corners: FloatArray
    pixel_size_mm: float
    sky_patch: SkyPatch | None = None

    @property
    def focal_x_min(self) -> float:
        return float(np.min(self.focal_corners[:, 0]))

    @property
    def focal_x_max(self) -> float:
        return float(np.max(self.focal_corners[:, 0]))

    @property
    def focal_y_min(self) -> float:
        return float(np.min(self.focal_corners[:, 1]))

    @property
    def focal_y_max(self) -> float:
        return float(np.max(self.focal_corners[:, 1]))

    @property
    def focal_width_mm(self) -> float:
        return self.focal_x_max - self.focal_x_min

    @property
    def focal_height_mm(self) -> float:
        return self.focal_y_max - self.focal_y_min

    @property
    def pixel_width(self) -> float:
        return self.focal_width_mm / self.pixel_size_mm

    @property
    def pixel_height(self) -> float:
        return self.focal_height_mm / self.pixel_size_mm


@dataclass(slots=True)
class Registry:
    data_dir: Path
    config: "ETCoordConfig"
    detectors: dict[str, DetectorSpec]

    @property
    def payload(self) -> str:
        return self.config.payload

    @property
    def detector_subset(self) -> str:
        return self.config.detector_subset

    def get_detector(self, detector_id: str) -> DetectorSpec:
        try:
            return self.detectors[detector_id]
        except KeyError as exc:
            available = ", ".join(sorted(self.detectors))
            raise KeyError(f"Unknown detector_id {detector_id!r}. Available: {available}") from exc

    def default_detector_id(self, *, preferred: str = "main_ru") -> str:
        detector = self.detectors.get(preferred)
        if detector is not None and detector.sky_patch is not None:
            return preferred

        for detector_id, detector in self.detectors.items():
            if detector.sky_patch is not None:
                return detector_id

        raise ValueError("Registry does not contain any detector with an attached sky patch.")


@dataclass(frozen=True, slots=True)
class InverseCandidate:
    detector_id: str
    u: float
    v: float
    residual_arcsec: float


@dataclass(frozen=True, slots=True)
class TransformResult:
    status: str
    detector_id: str | None = None
    frame: str | None = None
    u: float | None = None
    v: float | None = None
    xpix: float | None = None
    ypix: float | None = None
    x_mm: float | None = None
    y_mm: float | None = None
    field_x_deg: float | None = None
    field_y_deg: float | None = None
    l_deg: float | None = None
    b_deg: float | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    vector_xyz: tuple[float, float, float] | None = None
    residual_arcsec: float | None = None
    candidates: tuple[InverseCandidate, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class PrincipalPointResult:
    detector_id: str
    focal_x_mm: float
    focal_y_mm: float
    u: float
    v: float
    xpix: float
    ypix: float
    inside_detector: bool
