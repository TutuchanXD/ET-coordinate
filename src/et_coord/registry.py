from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ETCoordConfig
from .geometry import lonlat_to_vector, sort_detector_corner_rows
from .models import DetectorSpec, Registry
from .sky_patch import build_sky_patch, split_guiding_boundary_vectors
from .validators import (
    validate_detector_geometry,
    validate_fov_dataframe,
    validate_guide_edges_dataframe,
    validate_main_edges_dataframe,
)


def _has_main_detectors(config: ETCoordConfig) -> bool:
    return any(detector_id.startswith("main_") for detector_id in config.detector_order)


def _has_guide_detectors(config: ETCoordConfig) -> bool:
    return any(detector_id.startswith("guide_") for detector_id in config.detector_order)


def _required_csv_files(config: ETCoordConfig) -> dict[str, str]:
    required_keys = ["fov"]
    if _has_main_detectors(config):
        required_keys.append("main_edges")
    if _has_guide_detectors(config):
        required_keys.append("guide_edges")

    csv_files = dict(config.csv_files)
    missing_keys = [key for key in required_keys if key not in csv_files]
    if missing_keys:
        raise ValueError(f"ETCoordConfig.csv_files is missing required keys: {missing_keys}")
    return {key: csv_files[key] for key in required_keys}


def _resolve_data_dir(data_dir: str | Path, config: ETCoordConfig) -> Path:
    candidate = Path(data_dir).expanduser().resolve()
    csv_files = _required_csv_files(config)
    if all((candidate / filename).exists() for filename in csv_files.values()):
        return candidate

    nested = candidate / "data"
    if all((nested / filename).exists() for filename in csv_files.values()):
        return nested

    required = ", ".join(csv_files.values())
    raise FileNotFoundError(
        "Could not find "
        f"{required} under {candidate} "
        f"for payload={config.payload!r}, detector_subset={config.detector_subset!r}"
    )


def load_registry(data_dir: str | Path, config: ETCoordConfig | None = None) -> Registry:
    config = config or ETCoordConfig()
    resolved_data_dir = _resolve_data_dir(data_dir, config)
    csv_files = config.csv_files

    fov = pd.read_csv(resolved_data_dir / csv_files["fov"])
    main_edges = (
        pd.read_csv(resolved_data_dir / csv_files["main_edges"])
        if _has_main_detectors(config)
        else None
    )
    guide_edges = (
        pd.read_csv(resolved_data_dir / csv_files["guide_edges"])
        if _has_guide_detectors(config)
        else None
    )

    if config.strict_validation:
        validate_fov_dataframe(fov, config)
        if main_edges is not None:
            validate_main_edges_dataframe(main_edges, config)
        if guide_edges is not None:
            validate_guide_edges_dataframe(guide_edges, config)

    detectors: dict[str, DetectorSpec] = {}
    for detector_id in config.detector_order:
        detector_rows = fov.loc[fov["detector"] == detector_id].copy()
        focal_corners, field_corners = sort_detector_corner_rows(detector_rows)
        validate_detector_geometry(detector_id, focal_corners, field_corners)
        detectors[detector_id] = DetectorSpec(
            detector_id=detector_id,
            detector_type="main" if detector_id.startswith("main_") else "guide",
            focal_corners=focal_corners,
            field_corners=field_corners,
            pixel_size_mm=config.pixel_size_for(detector_id),
        )

    main_raw_edges: dict[str, dict[str, object]] = {}
    if main_edges is not None:
        for edge_index, group in main_edges.groupby("edge_index", sort=True):
            detector_id, edge_name = config.main_edge_mapping[int(edge_index)]
            vectors = lonlat_to_vector(
                group["ra"].to_numpy(dtype=float),
                group["dec"].to_numpy(dtype=float),
            )
            main_raw_edges.setdefault(detector_id, {})[edge_name] = vectors

    for detector_id, edge_map in main_raw_edges.items():
        detectors[detector_id].sky_patch = build_sky_patch(detector_id, edge_map)

    if guide_edges is not None:
        for cmos_id, group in guide_edges.groupby("cmos_id", sort=True):
            detector_id = config.guide_cmos_mapping[int(cmos_id)]
            vectors = lonlat_to_vector(
                group["ra_deg"].to_numpy(dtype=float),
                group["dec_deg"].to_numpy(dtype=float),
            )
            raw_edges = split_guiding_boundary_vectors(vectors, config)
            detectors[detector_id].sky_patch = build_sky_patch(detector_id, raw_edges)

    return Registry(data_dir=resolved_data_dir, config=config, detectors=detectors)
