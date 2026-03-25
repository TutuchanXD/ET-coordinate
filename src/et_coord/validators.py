from __future__ import annotations

import numpy as np


def validate_fov_dataframe(fov, config) -> None:
    required_columns = {"detector", "corner", "x_mm", "y_mm", "x_deg", "y_deg"}
    missing = required_columns.difference(fov.columns)
    if missing:
        raise ValueError(f"fov.csv is missing columns: {sorted(missing)}")

    detector_counts = fov["detector"].value_counts().to_dict()
    if set(detector_counts) != set(config.detector_order):
        raise ValueError(
            "fov.csv detector set mismatch. "
            f"Expected {sorted(config.detector_order)}, got {sorted(detector_counts)}"
        )
    if any(count != 4 for count in detector_counts.values()):
        raise ValueError("Each detector in fov.csv must have exactly 4 corners.")

    for detector_id in detector_counts:
        config.pixel_size_for(detector_id)


def validate_main_edges_dataframe(main_edges, config) -> None:
    required_columns = {"edge_index", "l", "b", "ra", "dec"}
    missing = required_columns.difference(main_edges.columns)
    if missing:
        raise ValueError(f"all_projected_points.csv is missing columns: {sorted(missing)}")

    edge_counts = main_edges["edge_index"].value_counts().to_dict()
    if set(edge_counts) != set(config.main_edge_mapping):
        raise ValueError("Main edge_index set does not match configured mapping.")
    if any(count != 100 for count in edge_counts.values()):
        raise ValueError("Each main edge_index must contain exactly 100 points.")


def validate_guide_edges_dataframe(guide_edges, config) -> None:
    required_columns = {"cmos_id", "point_index", "l_deg", "b_deg", "ra_deg", "dec_deg"}
    missing = required_columns.difference(guide_edges.columns)
    if missing:
        raise ValueError(f"guiding_cmos_edge.csv is missing columns: {sorted(missing)}")

    cmos_counts = guide_edges["cmos_id"].value_counts().to_dict()
    if set(cmos_counts) != set(config.guide_cmos_mapping):
        raise ValueError("Guide cmos_id set does not match configured mapping.")
    if any(count != 400 for count in cmos_counts.values()):
        raise ValueError("Each guide cmos_id must contain exactly 400 points.")


def validate_detector_geometry(detector_id: str, focal_corners: np.ndarray, field_corners: np.ndarray) -> None:
    if np.unique(np.round(focal_corners, 12), axis=0).shape[0] != 4:
        raise ValueError(f"{detector_id} focal corners are not unique.")
    if np.unique(np.round(field_corners, 12), axis=0).shape[0] != 4:
        raise ValueError(f"{detector_id} field corners are not unique.")

    polygon = np.vstack([focal_corners, focal_corners[0]])
    area = 0.5 * np.sum(
        polygon[:-1, 0] * polygon[1:, 1] - polygon[1:, 0] * polygon[:-1, 1]
    )
    if abs(area) <= 0.0:
        raise ValueError(f"{detector_id} focal corners are degenerate.")

    edges = np.roll(focal_corners, -1, axis=0) - focal_corners
    for first, second in zip(edges, np.roll(edges, -1, axis=0), strict=True):
        cosine = abs(np.dot(first, second)) / (np.linalg.norm(first) * np.linalg.norm(second))
        if cosine > 0.25:
            raise ValueError(f"{detector_id} focal corners are not rectangle-like enough.")
