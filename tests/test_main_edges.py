from __future__ import annotations

import numpy as np
import pandas as pd

from et_coord.geometry import angular_distance_arcsec, lonlat_to_vector


def test_main_boundary_regression(root_dir, registry):
    main_edges = pd.read_csv(root_dir / "data" / "all_projected_points.csv")
    config = registry.config
    tolerances = []

    for edge_index, group in main_edges.groupby("edge_index", sort=True):
        detector_id, edge_name = config.main_edge_mapping[int(edge_index)]
        detector = registry.detectors[detector_id]
        curve = detector.sky_patch.edges[edge_name]
        reference = lonlat_to_vector(
            group["ra"].to_numpy(dtype=float),
            group["dec"].to_numpy(dtype=float),
        )

        best_direct = np.mean(
            [
                angular_distance_arcsec(a, b)
                for a, b in zip(reference, curve.vectors, strict=True)
            ]
        )
        best_reversed = np.mean(
            [
                angular_distance_arcsec(a, b)
                for a, b in zip(reference, curve.vectors[::-1], strict=True)
            ]
        )
        tolerances.append(min(best_direct, best_reversed))

    assert max(tolerances) < 5.0
