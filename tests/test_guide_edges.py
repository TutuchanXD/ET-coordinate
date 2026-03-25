from __future__ import annotations

import numpy as np
import pandas as pd

from et_coord.geometry import angular_distance_arcsec, lonlat_to_vector
from et_coord.sky_patch import split_guiding_boundary_vectors


def test_guide_boundary_regression(root_dir, registry):
    guide_edges = pd.read_csv(root_dir / "data" / "guiding_cmos_edge.csv")
    tolerances = []

    for cmos_id, group in guide_edges.groupby("cmos_id", sort=True):
        detector_id = registry.config.guide_cmos_mapping[int(cmos_id)]
        detector = registry.detectors[detector_id]
        vectors = lonlat_to_vector(
            group["ra_deg"].to_numpy(dtype=float),
            group["dec_deg"].to_numpy(dtype=float),
        )
        raw_segments = split_guiding_boundary_vectors(vectors, registry.config)

        for edge_name, raw_vectors in raw_segments.items():
            curve = detector.sky_patch.edges[edge_name]
            best_direct = np.mean(
                [
                    angular_distance_arcsec(a, b)
                    for a, b in zip(raw_vectors, curve.vectors, strict=True)
                ]
            )
            best_reversed = np.mean(
                [
                    angular_distance_arcsec(a, b)
                    for a, b in zip(raw_vectors, curve.vectors[::-1], strict=True)
                ]
            )
            tolerances.append(min(best_direct, best_reversed))

    assert max(tolerances) < 5.0
