from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u


DETECTOR_TO_CMOS_ID = {
    "guide_top": 1,
    "guide_left": 2,
    "guide_bottom": 3,
    "guide_right": 4,
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Generate dense RA/Dec and Galactic boundary samples for the microlens guider cameras."
        )
    )
    parser.add_argument(
        "--fov-csv",
        type=Path,
        default=root / "data_microlens_guideonly" / "original" / "fov_microlens_guider.csv",
        help="CSV with four guider detectors and their corner focal/field coordinates.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=root / "data_microlens_guideonly" / "generated" / "guiding_cmos_edge_microlens_dense.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--compat-output-csv",
        type=Path,
        default=root / "data_microlens_guideonly" / "guiding_cmos_edge.csv",
        help="ETguider-compatible 400-point-per-detector loop CSV path.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=root / "data_microlens_guideonly" / "original" / "guiding_cmos_edge_microlens_orientation.md",
        help="Markdown report path for detector orientation checks.",
    )
    parser.add_argument(
        "--ra-center",
        default="17h56m38s",
        help="Boresight right ascension, any SkyCoord-compatible string.",
    )
    parser.add_argument(
        "--dec-center",
        default="-29d22m38s",
        help="Boresight declination, any SkyCoord-compatible string.",
    )
    parser.add_argument(
        "--roll-from-north-deg",
        type=float,
        default=10.4,
        help=(
            "Angle from +Dec (north) to the detector +Y axis, positive toward +RA (east)."
        ),
    )
    parser.add_argument(
        "--roll-from-east-deg",
        type=float,
        default=None,
        help=(
            "Optional cross-check value for the angle from +RA (east) to the detector +X axis."
        ),
    )
    parser.add_argument(
        "--focal-length-mm",
        type=float,
        default=5160.0,
        help="Telescope focal length in millimeters.",
    )
    parser.add_argument(
        "--points-per-edge",
        type=int,
        default=400,
        help="Number of samples written on each detector edge.",
    )
    parser.add_argument(
        "--field-angle-tolerance-deg",
        type=float,
        default=0.02,
        help="Warn when the CSV field angles differ from atan(mm / focal_length).",
    )
    return parser.parse_args()


def sort_detector_corner_rows(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    focal = rows[["x_mm", "y_mm"]].to_numpy(dtype=float)
    field = rows[["x_deg", "y_deg"]].to_numpy(dtype=float)
    x_min = float(np.min(focal[:, 0]))
    x_max = float(np.max(focal[:, 0]))
    y_min = float(np.min(focal[:, 1]))
    y_max = float(np.max(focal[:, 1]))
    targets = np.array(
        [
            [x_max, y_min],
            [x_min, y_min],
            [x_min, y_max],
            [x_max, y_max],
        ],
        dtype=float,
    )

    remaining = list(range(len(focal)))
    order: list[int] = []
    for target in targets:
        best_index = min(
            remaining,
            key=lambda index: float(np.linalg.norm(focal[index] - target)),
        )
        order.append(best_index)
        remaining.remove(best_index)

    return focal[order], field[order]


def validate_field_angles(fov: pd.DataFrame, focal_length_mm: float, tolerance_deg: float) -> None:
    expected_x = np.rad2deg(np.arctan2(fov["x_mm"].to_numpy(dtype=float), focal_length_mm))
    expected_y = np.rad2deg(np.arctan2(fov["y_mm"].to_numpy(dtype=float), focal_length_mm))
    dx = np.max(np.abs(expected_x - fov["x_deg"].to_numpy(dtype=float)))
    dy = np.max(np.abs(expected_y - fov["y_deg"].to_numpy(dtype=float)))
    max_error = max(float(dx), float(dy))
    if max_error > tolerance_deg:
        warnings.warn(
            (
                "CSV field angles are not fully consistent with atan(mm / focal_length): "
                f"max abs error = {max_error:.6f} deg"
            ),
            stacklevel=2,
        )


def resolve_roll_deg(roll_from_north_deg: float, roll_from_east_deg: float | None) -> float:
    if roll_from_east_deg is not None and abs(roll_from_north_deg - roll_from_east_deg) > 0.5:
        warnings.warn(
            (
                "roll_from_north_deg and roll_from_east_deg differ by more than 0.5 deg. "
                "A rigid detector-to-sky rotation usually needs one self-consistent roll angle only. "
                "This script will use roll_from_north_deg as the actual rotation."
            ),
            stacklevel=2,
        )
    return float(roll_from_north_deg)


def sample_edge(start_xy_mm: np.ndarray, stop_xy_mm: np.ndarray, points_per_edge: int) -> np.ndarray:
    alpha = np.linspace(0.0, 1.0, points_per_edge, dtype=float)
    return (1.0 - alpha)[:, np.newaxis] * start_xy_mm[np.newaxis, :] + alpha[:, np.newaxis] * stop_xy_mm[np.newaxis, :]


def detector_edges(focal_corners: np.ndarray, points_per_edge: int) -> dict[str, np.ndarray]:
    p00, p10, p11, p01 = focal_corners
    return {
        "bottom": sample_edge(p00, p10, points_per_edge),
        "right": sample_edge(p10, p11, points_per_edge),
        "top": sample_edge(p01, p11, points_per_edge),
        "left": sample_edge(p00, p01, points_per_edge),
    }


def detector_edge_corners(focal_corners: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    p00, p10, p11, p01 = focal_corners
    return {
        "bottom": (p00, p10),
        "right": (p10, p11),
        "top": (p11, p01),
        "left": (p01, p00),
    }


def focal_xy_to_icrs(
    focal_xy_mm: np.ndarray,
    center: SkyCoord,
    focal_length_mm: float,
    roll_from_north_deg: float,
) -> SkyCoord:
    x_mm = focal_xy_mm[:, 0]
    y_mm = focal_xy_mm[:, 1]

    tangent_x = x_mm / focal_length_mm
    tangent_y = y_mm / focal_length_mm

    theta = np.deg2rad(roll_from_north_deg)
    xi = tangent_x * np.cos(theta) + tangent_y * np.sin(theta)
    eta = -tangent_x * np.sin(theta) + tangent_y * np.cos(theta)

    ra0 = center.ra.to_value(u.rad)
    dec0 = center.dec.to_value(u.rad)

    denominator = np.cos(dec0) - eta * np.sin(dec0)
    ra = ra0 + np.arctan2(xi, denominator)
    dec = np.arctan2(
        np.sin(dec0) + eta * np.cos(dec0),
        np.sqrt(denominator**2 + xi**2),
    )

    return SkyCoord(ra=ra * u.rad, dec=dec * u.rad, frame="icrs")


def build_rows(
    fov: pd.DataFrame,
    center: SkyCoord,
    focal_length_mm: float,
    roll_from_north_deg: float,
    points_per_edge: int,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for detector_id in DETECTOR_TO_CMOS_ID:
        detector_rows = fov.loc[fov["detector"] == detector_id].copy()
        focal_corners, _ = sort_detector_corner_rows(detector_rows)
        edges = detector_edges(focal_corners, points_per_edge)

        for edge_name, focal_xy_mm in edges.items():
            icrs = focal_xy_to_icrs(
                focal_xy_mm,
                center=center,
                focal_length_mm=focal_length_mm,
                roll_from_north_deg=roll_from_north_deg,
            )
            galactic = icrs.galactic

            for point_index in range(points_per_edge):
                rows.append(
                    {
                        "detector": detector_id,
                        "cmos_id": DETECTOR_TO_CMOS_ID[detector_id],
                        "edge_name": edge_name,
                        "point_index": point_index,
                        "x_mm": float(focal_xy_mm[point_index, 0]),
                        "y_mm": float(focal_xy_mm[point_index, 1]),
                        "ra_deg": float(icrs.ra.deg[point_index] % 360.0),
                        "dec_deg": float(icrs.dec.deg[point_index]),
                        "l_deg": float(galactic.l.deg[point_index] % 360.0),
                        "b_deg": float(galactic.b.deg[point_index]),
                    }
                )

    return rows


def sample_edge_without_endpoint(
    start_xy_mm: np.ndarray,
    stop_xy_mm: np.ndarray,
    points_per_edge: int,
) -> np.ndarray:
    alpha = np.arange(points_per_edge, dtype=float) / float(points_per_edge)
    return (1.0 - alpha)[:, np.newaxis] * start_xy_mm[np.newaxis, :] + alpha[:, np.newaxis] * stop_xy_mm[np.newaxis, :]


def build_compat_rows(
    fov: pd.DataFrame,
    center: SkyCoord,
    focal_length_mm: float,
    roll_from_north_deg: float,
    points_per_edge: int,
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    ordered_edges = ("bottom", "right", "top", "left")

    for detector_id in DETECTOR_TO_CMOS_ID:
        detector_rows = fov.loc[fov["detector"] == detector_id].copy()
        focal_corners, _ = sort_detector_corner_rows(detector_rows)
        edge_corners = detector_edge_corners(focal_corners)

        point_index_offset = 0
        for edge_name in ordered_edges:
            start_xy_mm, stop_xy_mm = edge_corners[edge_name]
            focal_xy_mm = sample_edge_without_endpoint(start_xy_mm, stop_xy_mm, points_per_edge)
            icrs = focal_xy_to_icrs(
                focal_xy_mm,
                center=center,
                focal_length_mm=focal_length_mm,
                roll_from_north_deg=roll_from_north_deg,
            )
            galactic = icrs.galactic

            for local_index in range(points_per_edge):
                rows.append(
                    {
                        "cmos_id": DETECTOR_TO_CMOS_ID[detector_id],
                        "point_index": point_index_offset + local_index,
                        "l_deg": float(galactic.l.deg[local_index] % 360.0),
                        "b_deg": float(galactic.b.deg[local_index]),
                        "ra_deg": float(icrs.ra.deg[local_index] % 360.0),
                        "dec_deg": float(icrs.dec.deg[local_index]),
                    }
                )

            point_index_offset += points_per_edge

    return rows


def compute_detector_centers(fov: pd.DataFrame) -> dict[str, np.ndarray]:
    centers: dict[str, np.ndarray] = {}
    for detector_id in DETECTOR_TO_CMOS_ID:
        detector_rows = fov.loc[fov["detector"] == detector_id].copy()
        focal_corners, _ = sort_detector_corner_rows(detector_rows)
        centers[detector_id] = np.mean(focal_corners, axis=0)
    return centers


def write_orientation_report(
    report_path: Path,
    fov: pd.DataFrame,
    center: SkyCoord,
    focal_length_mm: float,
    roll_from_north_deg: float,
) -> None:
    centers = compute_detector_centers(fov)
    detector_sky: dict[str, tuple[float, float]] = {}
    for detector_id, focal_xy_mm in centers.items():
        icrs = focal_xy_to_icrs(
            focal_xy_mm[np.newaxis, :],
            center=center,
            focal_length_mm=focal_length_mm,
            roll_from_north_deg=roll_from_north_deg,
        )
        detector_sky[detector_id] = (float(icrs.ra.deg[0] % 360.0), float(icrs.dec.deg[0]))

    horizontal = detector_sky["guide_right"][0] > detector_sky["guide_left"][0]
    vertical = detector_sky["guide_top"][1] > detector_sky["guide_bottom"][1]

    lines = [
        "# Microlens guider orientation check",
        "",
        f"Boresight center: RA={center.ra.deg:.8f} deg, Dec={center.dec.deg:.8f} deg",
        f"Roll used in projection: {roll_from_north_deg:.8f} deg",
        f"Focal length: {focal_length_mm:.3f} mm",
        "",
        "## Detector center sky positions",
        "",
        "| detector | focal_x_mm | focal_y_mm | ra_deg | dec_deg |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for detector_id in ("guide_top", "guide_left", "guide_bottom", "guide_right"):
        focal_xy_mm = centers[detector_id]
        ra_deg, dec_deg = detector_sky[detector_id]
        lines.append(
            f"| {detector_id} | {focal_xy_mm[0]:.6f} | {focal_xy_mm[1]:.6f} | {ra_deg:.8f} | {dec_deg:.8f} |"
        )

    lines.extend(
        [
            "",
            "## Consistency summary",
            "",
            f"- guide_top declination > guide_bottom declination: {'yes' if vertical else 'no'}",
            f"- guide_right right ascension > guide_left right ascension: {'yes' if horizontal else 'no'}",
            "- ETguider-compatible point loop order is bottom -> right -> top -> left.",
            "- Compatible file places corner-like transitions near point indices 0, 100, 200, 300 for each cmos_id.",
            "",
            "## Interpretation",
            "",
            "- The detector naming is consistent with the projected sky locations under the chosen boresight and roll angle if both checks above are 'yes'.",
            "- If the physical roll convention changes, regenerate the CSV with a different --roll-from-north-deg value and re-check this report.",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    fov = pd.read_csv(args.fov_csv)
    center = SkyCoord(args.ra_center, args.dec_center, frame="icrs")

    validate_field_angles(
        fov,
        focal_length_mm=args.focal_length_mm,
        tolerance_deg=args.field_angle_tolerance_deg,
    )
    roll_from_north_deg = resolve_roll_deg(
        args.roll_from_north_deg,
        args.roll_from_east_deg,
    )

    rows = build_rows(
        fov,
        center=center,
        focal_length_mm=args.focal_length_mm,
        roll_from_north_deg=roll_from_north_deg,
        points_per_edge=args.points_per_edge,
    )

    compat_rows = build_compat_rows(
        fov,
        center=center,
        focal_length_mm=args.focal_length_mm,
        roll_from_north_deg=roll_from_north_deg,
        points_per_edge=100,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.compat_output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    output = pd.DataFrame(rows)
    output.to_csv(args.output_csv, index=False, float_format="%.10f")
    compat_output = pd.DataFrame(compat_rows)
    compat_output.to_csv(args.compat_output_csv, index=False, float_format="%.10f")
    write_orientation_report(
        args.report_path,
        fov,
        center=center,
        focal_length_mm=args.focal_length_mm,
        roll_from_north_deg=roll_from_north_deg,
    )

    print(f"wrote {len(output)} rows to {args.output_csv}")
    print(f"wrote {len(compat_output)} rows to {args.compat_output_csv}")
    print(f"wrote orientation report to {args.report_path}")


if __name__ == "__main__":
    main()
