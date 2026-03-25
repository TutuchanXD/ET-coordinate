from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ETCoordConfig
from .geometry import (
    angular_distance_rad,
    build_tangent_basis,
    mean_unit_vector,
    normalize_vectors,
    polygon_contains_point,
    project_vectors_to_tangent,
)
from .models import EdgeCurve, SkyPatch


EDGE_NAMES = ("bottom", "right", "top", "left")


@dataclass(slots=True)
class BoundarySegment:
    indices: np.ndarray
    vectors: np.ndarray


def detect_guiding_corner_indices(
    vectors: np.ndarray,
    config: ETCoordConfig,
) -> list[int] | None:
    center = mean_unit_vector(vectors)
    basis_x, basis_y = build_tangent_basis(center)
    xy = project_vectors_to_tangent(vectors, center, basis_x, basis_y)
    point_count = len(xy)
    window = config.guide_corner_detection_window
    scores = np.zeros(point_count, dtype=float)

    for index in range(point_count):
        prev_vec = xy[index] - xy[(index - window) % point_count]
        next_vec = xy[(index + window) % point_count] - xy[index]
        prev_vec /= np.linalg.norm(prev_vec)
        next_vec /= np.linalg.norm(next_vec)
        scores[index] = np.arccos(np.clip(np.dot(prev_vec, next_vec), -1.0, 1.0))

    selected: list[int] = []
    for index in np.argsort(scores)[::-1]:
        distance_ok = all(
            min(abs(index - other), point_count - abs(index - other))
            >= config.guide_corner_detection_gap
            for other in selected
        )
        if distance_ok:
            selected.append(int(index))
        if len(selected) == 4:
            break

    if len(selected) != 4:
        return None

    selected.sort()
    segment_lengths = [
        (selected[(offset + 1) % 4] - selected[offset]) % point_count
        for offset in range(4)
    ]
    if min(segment_lengths) < config.guide_corner_detection_gap:
        return None
    return selected


def _circular_indices(point_count: int, start: int, stop: int) -> np.ndarray:
    if stop >= start:
        return np.arange(start, stop + 1, dtype=int)
    return np.concatenate(
        [
            np.arange(start, point_count, dtype=int),
            np.arange(0, stop + 1, dtype=int),
        ]
    )


def _segments_from_corners(vectors: np.ndarray, corner_indices: list[int]) -> list[BoundarySegment]:
    point_count = len(vectors)
    segments: list[BoundarySegment] = []
    for index, start in enumerate(corner_indices):
        stop = corner_indices[(index + 1) % len(corner_indices)]
        indices = _circular_indices(point_count, start, stop)
        segments.append(BoundarySegment(indices=indices, vectors=vectors[indices]))
    return segments


def split_guiding_boundary_vectors(
    vectors: np.ndarray,
    config: ETCoordConfig,
) -> dict[str, np.ndarray]:
    corners = detect_guiding_corner_indices(vectors, config)
    if corners is None:
        corners = list(config.guide_corner_index_fallback)

    segments = _segments_from_corners(vectors, corners)
    start_index = 0
    for index, segment in enumerate(segments):
        if 0 in set(segment.indices.tolist()):
            start_index = index
            break

    ordered_segments = segments[start_index:] + segments[:start_index]
    return {
        edge_name: segment.vectors
        for edge_name, segment in zip(config.guide_edge_order, ordered_segments, strict=True)
    }


def orient_edges_for_patch(raw_edges: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    best_score: float | None = None
    best_edges: dict[str, np.ndarray] | None = None

    for mask in range(16):
        oriented: dict[str, np.ndarray] = {}
        for bit, edge_name in enumerate(EDGE_NAMES):
            vectors = raw_edges[edge_name]
            oriented[edge_name] = vectors[::-1].copy() if ((mask >> bit) & 1) else vectors.copy()

        score = (
            angular_distance_rad(oriented["bottom"][0], oriented["left"][0])
            + angular_distance_rad(oriented["bottom"][-1], oriented["right"][0])
            + angular_distance_rad(oriented["top"][-1], oriented["right"][-1])
            + angular_distance_rad(oriented["top"][0], oriented["left"][-1])
        )

        if best_score is None or score < best_score:
            best_score = score
            best_edges = oriented

    if best_edges is None:
        raise RuntimeError("Failed to orient sky patch edges.")
    return best_edges


def _corner_vectors_from_edges(edges: dict[str, np.ndarray]) -> np.ndarray:
    p00 = mean_unit_vector(np.vstack([edges["bottom"][0], edges["left"][0]]))
    p10 = mean_unit_vector(np.vstack([edges["bottom"][-1], edges["right"][0]]))
    p11 = mean_unit_vector(np.vstack([edges["top"][-1], edges["right"][-1]]))
    p01 = mean_unit_vector(np.vstack([edges["top"][0], edges["left"][-1]]))
    return np.vstack([p00, p10, p11, p01])


def _edge_curves_with_corner_lock(
    detector_id: str,
    oriented_edges: dict[str, np.ndarray],
    corners: np.ndarray,
) -> dict[str, EdgeCurve]:
    edge_curves: dict[str, EdgeCurve] = {}

    assignments = {
        "bottom": (corners[0], corners[1]),
        "right": (corners[1], corners[2]),
        "top": (corners[3], corners[2]),
        "left": (corners[0], corners[3]),
    }

    for edge_name, vectors in oriented_edges.items():
        adjusted = vectors.copy()
        start_corner, stop_corner = assignments[edge_name]
        adjusted[0] = start_corner
        adjusted[-1] = stop_corner
        parameters = np.linspace(0.0, 1.0, len(adjusted))
        edge_curves[edge_name] = EdgeCurve(
            detector_id=detector_id,
            edge_name=edge_name,
            parameters=parameters,
            vectors=normalize_vectors(adjusted),
        )

    return edge_curves


def _build_boundary_loop(edges: dict[str, EdgeCurve]) -> np.ndarray:
    bottom = edges["bottom"].vectors
    right = edges["right"].vectors
    top = edges["top"].vectors
    left = edges["left"].vectors
    return np.vstack(
        [
            bottom,
            right[1:],
            top[-2::-1],
            left[-2:0:-1],
        ]
    )


def build_sky_patch(detector_id: str, raw_edges: dict[str, np.ndarray]) -> SkyPatch:
    oriented_edges = orient_edges_for_patch(raw_edges)
    corners = _corner_vectors_from_edges(oriented_edges)
    edge_curves = _edge_curves_with_corner_lock(detector_id, oriented_edges, corners)
    boundary_loop = _build_boundary_loop(edge_curves)
    center_vector = mean_unit_vector(boundary_loop)
    basis_x, basis_y = build_tangent_basis(center_vector)
    polygon_xy = project_vectors_to_tangent(boundary_loop, center_vector, basis_x, basis_y)
    max_center_angle_rad = max(
        angular_distance_rad(center_vector, vector) for vector in boundary_loop
    )

    return SkyPatch(
        detector_id=detector_id,
        edges=edge_curves,
        corners=corners,
        center_vector=center_vector,
        tangent_basis_x=basis_x,
        tangent_basis_y=basis_y,
        boundary_loop_vectors=boundary_loop,
        boundary_polygon_xy=polygon_xy,
        max_center_angle_rad=float(max_center_angle_rad),
    )


def evaluate_sky_patch(patch: SkyPatch, u: float, v: float) -> np.ndarray:
    bottom = patch.edges["bottom"].sample(u)
    right = patch.edges["right"].sample(v)
    top = patch.edges["top"].sample(u)
    left = patch.edges["left"].sample(v)
    p00, p10, p11, p01 = patch.corners

    correction = (
        (1.0 - u) * (1.0 - v) * p00
        + u * (1.0 - v) * p10
        + u * v * p11
        + (1.0 - u) * v * p01
    )
    blended = (1.0 - v) * bottom + v * top + (1.0 - u) * left + u * right - correction
    return normalize_vectors(blended)


def patch_contains_vector(patch: SkyPatch, vector: np.ndarray) -> bool:
    if angular_distance_rad(patch.center_vector, vector) > patch.max_center_angle_rad:
        return False

    target_xy = project_vectors_to_tangent(
        vector,
        patch.center_vector,
        patch.tangent_basis_x,
        patch.tangent_basis_y,
    )
    return polygon_contains_point(target_xy, patch.boundary_polygon_xy)
