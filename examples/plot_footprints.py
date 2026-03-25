from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib.pyplot as plt
import numpy as np

from et_coord import load_registry
from et_coord.geometry import equatorial_to_galactic_vector, vector_to_lonlat


def main() -> None:
    registry = load_registry(ROOT / "data")
    fig, (ax_focal, ax_sky) = plt.subplots(1, 2, figsize=(12, 6))

    for detector_id, detector in registry.detectors.items():
        focal = np.vstack([detector.focal_corners, detector.focal_corners[0]])
        ax_focal.plot(focal[:, 0], focal[:, 1], marker="o", label=detector_id)
        ax_focal.text(np.mean(focal[:-1, 0]), np.mean(focal[:-1, 1]), detector_id)

        if detector.sky_patch is None:
            continue
        gal_vectors = equatorial_to_galactic_vector(detector.sky_patch.boundary_loop_vectors)
        gal_lonlat = np.array([vector_to_lonlat(vector) for vector in gal_vectors], dtype=float)
        ax_sky.plot(gal_lonlat[:, 0], gal_lonlat[:, 1], label=detector_id)
        ax_sky.text(
            np.mean(gal_lonlat[:, 0]),
            np.mean(gal_lonlat[:, 1]),
            detector_id,
        )

    ax_focal.set_title("Focal Plane Layout (mm)")
    ax_focal.set_xlabel("X_mm")
    ax_focal.set_ylabel("Y_mm")
    ax_focal.set_aspect("equal")

    ax_sky.set_title("Sky Footprints (galactic)")
    ax_sky.set_xlabel("l_deg")
    ax_sky.set_ylabel("b_deg")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
