from __future__ import annotations

import sys
from pathlib import Path

import pytest
from astropy import units as u
from astropy_healpix import HEALPix
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def root_dir() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def data_dir(root_dir: Path) -> Path:
    return root_dir / "data"


@pytest.fixture(scope="session")
def registry(data_dir: Path):
    from et_coord import load_registry

    return load_registry(data_dir)


@pytest.fixture(scope="session")
def transformer(registry):
    from et_coord import Transformer

    return Transformer(registry)


@pytest.fixture()
def mock_gaia_catalog_dir(registry, tmp_path: Path) -> Path:
    from et_coord.geometry import vector_to_lonlat

    healpix = HEALPix(nside=32, order="nested")
    rows: list[dict[str, float | int]] = []

    star_specs = (
        ("guide_bright", "guide_top", 0.25, 0.50, 8.0, 8.5, 7.4, 0.0, 0.0, 2016.0, 1.0),
        ("guide_faint", "guide_top", 0.75, 0.50, 14.5, 15.0, 13.8, 0.0, 0.0, 2016.0, 0.5),
        ("guide_pm", "guide_top", 0.45, 0.30, 11.0, 11.4, 10.2, 3600.0, -1800.0, 2016.0, 0.8),
        ("main_star", "main_ru", 0.50, 0.50, 10.5, 10.9, 9.9, 0.0, 0.0, 2016.0, 0.3),
    )

    for source_id, (_, detector_id, u_value, v_value, g_mag, bp_mag, rp_mag, pmra, pmdec, ref_epoch, parallax) in enumerate(
        star_specs,
        start=1,
    ):
        detector = registry.detectors[detector_id]
        vector = detector.sky_patch.vector_at(u_value, v_value)
        ra_deg, dec_deg = vector_to_lonlat(vector)
        rows.append(
            {
                "source_id": source_id,
                "ra": ra_deg,
                "dec": dec_deg,
                "g_mean_mag": g_mag,
                "bp_mean_mag": bp_mag,
                "rp_mean_mag": rp_mag,
                "pmra": pmra,
                "pmdec": pmdec,
                "ref_epoch": ref_epoch,
                "parallax": parallax,
            }
        )

    files: dict[int, list[dict[str, float | int]]] = {}
    for row in rows:
        pixel = int(healpix.lonlat_to_healpix(row["ra"] * u.deg, row["dec"] * u.deg))
        files.setdefault(pixel, []).append(row)

    for pixel, file_rows in files.items():
        path = tmp_path / f"healpix_n05_nested_{pixel:05d}.csv"
        pd.DataFrame(file_rows).to_csv(path, index=False)

    return tmp_path
