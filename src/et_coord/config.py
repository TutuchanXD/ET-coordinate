from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


DEFAULT_CSV_FILES = {
    "fov": "fov.csv",
    "main_edges": "all_projected_points.csv",
    "guide_edges": "guiding_cmos_edge.csv",
}

DEFAULT_DETECTOR_ORDER = (
    "main_lu",
    "main_ru",
    "main_ld",
    "main_rd",
    "guide_top",
    "guide_left",
    "guide_bottom",
    "guide_right",
)

DEFAULT_GUIDE_DETECTOR_ORDER = (
    "guide_top",
    "guide_left",
    "guide_bottom",
    "guide_right",
)

DEFAULT_MAIN_EDGE_MAPPING = {
    1: ("main_rd", "bottom"),
    2: ("main_rd", "right"),
    3: ("main_rd", "top"),
    4: ("main_rd", "left"),
    5: ("main_ld", "bottom"),
    6: ("main_ld", "right"),
    7: ("main_ld", "top"),
    8: ("main_ld", "left"),
    9: ("main_ru", "bottom"),
    10: ("main_ru", "right"),
    11: ("main_ru", "top"),
    12: ("main_ru", "left"),
    13: ("main_lu", "bottom"),
    14: ("main_lu", "right"),
    15: ("main_lu", "top"),
    16: ("main_lu", "left"),
}

DEFAULT_GUIDE_CMOS_MAPPING = {
    1: "guide_top",
    2: "guide_left",
    3: "guide_bottom",
    4: "guide_right",
}

DEFAULT_PIXEL_SIZES_MM = {
    "main": 0.01,
    "guide": 0.0065,
}


@dataclass(slots=True)
class ETCoordConfig:
    csv_files: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_CSV_FILES))
    detector_order: tuple[str, ...] = DEFAULT_DETECTOR_ORDER
    main_edge_mapping: Mapping[int, tuple[str, str]] = field(
        default_factory=lambda: dict(DEFAULT_MAIN_EDGE_MAPPING)
    )
    guide_cmos_mapping: Mapping[int, str] = field(
        default_factory=lambda: dict(DEFAULT_GUIDE_CMOS_MAPPING)
    )
    pixel_sizes_mm: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_PIXEL_SIZES_MM)
    )
    guide_edge_order: tuple[str, ...] = ("bottom", "right", "top", "left")
    guide_corner_detection_window: int = 8
    guide_corner_detection_gap: int = 80
    guide_corner_index_fallback: tuple[int, int, int, int] = (0, 100, 200, 300)
    focal_field_newton_max_iter: int = 25
    focal_field_newton_tol: float = 1e-12
    sky_inverse_initial_guesses: tuple[tuple[float, float], ...] = (
        (0.5, 0.5),
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.0, 0.5),
    )
    sky_inverse_max_residual_arcsec: float = 30.0
    sky_inverse_center_margin_deg: float = 2.0
    sky_inverse_optimizer_maxiter: int = 80
    strict_validation: bool = True
    payload: str = "transit"
    detector_subset: str = "full"

    @classmethod
    def transit(cls) -> "ETCoordConfig":
        return cls(payload="transit", detector_subset="full")

    @classmethod
    def microlens(cls) -> "ETCoordConfig":
        return cls(payload="microlens", detector_subset="full")

    @classmethod
    def transit_guide_only(
        cls,
        *,
        csv_files: Mapping[str, str] | None = None,
        detector_order: tuple[str, ...] = DEFAULT_GUIDE_DETECTOR_ORDER,
        guide_cmos_mapping: Mapping[int, str] | None = None,
    ) -> "ETCoordConfig":
        return cls.guide_only(
            csv_files=csv_files,
            detector_order=detector_order,
            guide_cmos_mapping=guide_cmos_mapping,
            payload="transit",
        )

    @classmethod
    def microlens_guide_only(
        cls,
        *,
        csv_files: Mapping[str, str] | None = None,
        detector_order: tuple[str, ...] = DEFAULT_GUIDE_DETECTOR_ORDER,
        guide_cmos_mapping: Mapping[int, str] | None = None,
    ) -> "ETCoordConfig":
        return cls.guide_only(
            csv_files=csv_files,
            detector_order=detector_order,
            guide_cmos_mapping=guide_cmos_mapping,
            payload="microlens",
        )

    @classmethod
    def guide_only(
        cls,
        *,
        csv_files: Mapping[str, str] | None = None,
        detector_order: tuple[str, ...] = DEFAULT_GUIDE_DETECTOR_ORDER,
        guide_cmos_mapping: Mapping[int, str] | None = None,
        payload: str = "generic",
    ) -> "ETCoordConfig":
        files = dict(DEFAULT_CSV_FILES)
        if csv_files is not None:
            files.update(csv_files)
        return cls(
            csv_files=files,
            detector_order=detector_order,
            main_edge_mapping={},
            guide_cmos_mapping=(
                dict(DEFAULT_GUIDE_CMOS_MAPPING)
                if guide_cmos_mapping is None
                else dict(guide_cmos_mapping)
            ),
            payload=payload,
            detector_subset="guide_only",
        )

    def pixel_size_for(self, detector_id: str) -> float:
        detector_type = "main" if detector_id.startswith("main_") else "guide"
        return float(self.pixel_sizes_mm[detector_type])
