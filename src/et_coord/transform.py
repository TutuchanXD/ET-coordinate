from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from .focal_field import (
    field_to_local,
    focal_to_local,
    local_to_field,
    local_to_focal,
)
from .focal_pixel import local_to_pixel, pixel_to_local
from .geometry import (
    angular_distance_arcsec,
    angular_distance_rad,
    equatorial_to_galactic_vector,
    galactic_to_equatorial_vector,
    lonlat_to_vector,
    vector_to_lonlat,
)
from .models import InverseCandidate, Registry, TransformResult


class Transformer:
    def __init__(self, registry: Registry):
        self.registry = registry

    def pixel_to_focal(self, detector_id: str, xpix: float, ypix: float) -> TransformResult:
        detector = self.registry.get_detector(detector_id)
        u, v = pixel_to_local(detector, xpix, ypix)
        return self._result_from_local(detector_id, u, v)

    def focal_to_pixel(self, detector_id: str, x_mm: float, y_mm: float) -> TransformResult:
        detector = self.registry.get_detector(detector_id)
        u, v = focal_to_local(
            detector,
            x_mm,
            y_mm,
            max_iter=self.registry.config.focal_field_newton_max_iter,
            tol=self.registry.config.focal_field_newton_tol,
        )
        return self._result_from_local(detector_id, u, v)

    def focal_to_field(self, detector_id: str, x_mm: float, y_mm: float) -> TransformResult:
        return self.focal_to_pixel(detector_id, x_mm, y_mm)

    def field_to_focal(
        self,
        detector_id: str,
        field_x_deg: float,
        field_y_deg: float,
    ) -> TransformResult:
        detector = self.registry.get_detector(detector_id)
        u, v = field_to_local(
            detector,
            field_x_deg,
            field_y_deg,
            max_iter=self.registry.config.focal_field_newton_max_iter,
            tol=self.registry.config.focal_field_newton_tol,
        )
        return self._result_from_local(detector_id, u, v)

    def focal_to_sky(
        self,
        detector_id: str,
        x_mm: float,
        y_mm: float,
        *,
        frame: str = "galactic",
    ) -> TransformResult:
        detector = self.registry.get_detector(detector_id)
        if detector.sky_patch is None:
            raise ValueError(f"{detector_id} does not have a sky patch attached.")
        u, v = focal_to_local(
            detector,
            x_mm,
            y_mm,
            max_iter=self.registry.config.focal_field_newton_max_iter,
            tol=self.registry.config.focal_field_newton_tol,
        )
        vector = detector.sky_patch.vector_at(u, v)
        return self._result_from_local(detector_id, u, v, vector=vector, frame=frame)

    def pixel_to_sky(
        self,
        detector_id: str,
        xpix: float,
        ypix: float,
        *,
        frame: str = "galactic",
    ) -> TransformResult:
        focal = self.pixel_to_focal(detector_id, xpix, ypix)
        return self.focal_to_sky(
            detector_id,
            float(focal.x_mm),
            float(focal.y_mm),
            frame=frame,
        )

    def sky_to_focal(
        self,
        *,
        l: float | None = None,
        b: float | None = None,
        ra: float | None = None,
        dec: float | None = None,
    ) -> TransformResult:
        target_vector = self._sky_input_to_vector(l=l, b=b, ra=ra, dec=dec)
        candidates = self._candidate_detectors(target_vector)
        if not candidates:
            return self._out_of_fov_result(target_vector)

        inverse_candidates: list[InverseCandidate] = []
        for detector_id in candidates:
            inverse_candidates.append(self._solve_detector_inverse(detector_id, target_vector))
        inverse_candidates.sort(key=lambda candidate: candidate.residual_arcsec)

        best = inverse_candidates[0]
        if best.residual_arcsec > self.registry.config.sky_inverse_max_residual_arcsec:
            return self._out_of_fov_result(target_vector, inverse_candidates)
        return self._result_from_local(
            best.detector_id,
            best.u,
            best.v,
            vector=target_vector,
            frame="equatorial",
            residual_arcsec=best.residual_arcsec,
            candidates=tuple(inverse_candidates),
        )

    def transform(
        self,
        *,
        from_coord: str,
        to_coord: str,
        detector_id: str | None = None,
        frame: str = "galactic",
        **coords,
    ) -> TransformResult:
        from_coord = from_coord.lower()
        to_coord = to_coord.lower()
        if from_coord == "pixel":
            if detector_id is None:
                raise ValueError("detector_id is required for pixel transforms.")
            result = self.pixel_to_focal(detector_id, coords["xpix"], coords["ypix"])
        elif from_coord == "focal":
            if detector_id is None:
                raise ValueError("detector_id is required for focal transforms.")
            if to_coord == "sky":
                return self.focal_to_sky(detector_id, coords["x_mm"], coords["y_mm"], frame=frame)
            result = self.focal_to_pixel(detector_id, coords["x_mm"], coords["y_mm"])
        elif from_coord == "field":
            if detector_id is None:
                raise ValueError("detector_id is required for field transforms.")
            result = self.field_to_focal(detector_id, coords["field_x_deg"], coords["field_y_deg"])
        elif from_coord == "sky":
            result = self.sky_to_focal(
                l=coords.get("l"),
                b=coords.get("b"),
                ra=coords.get("ra"),
                dec=coords.get("dec"),
            )
        else:
            raise ValueError(f"Unsupported from_coord {from_coord!r}")

        if to_coord not in {"pixel", "focal", "field", "sky"}:
            raise ValueError(f"Unsupported to_coord {to_coord!r}")
        if to_coord == "sky":
            if result.detector_id is None or result.x_mm is None or result.y_mm is None:
                return result
            return self.focal_to_sky(result.detector_id, result.x_mm, result.y_mm, frame=frame)
        return result

    def _candidate_detectors(self, target_vector: np.ndarray) -> list[str]:
        margin_rad = math.radians(self.registry.config.sky_inverse_center_margin_deg)
        coarse: list[str] = []
        for detector_id, detector in self.registry.detectors.items():
            if detector.sky_patch is None:
                continue
            angle = angular_distance_rad(target_vector, detector.sky_patch.center_vector)
            if angle <= detector.sky_patch.max_center_angle_rad + margin_rad:
                coarse.append(detector_id)

        contained = [
            detector_id
            for detector_id in coarse
            if self.registry.get_detector(detector_id).sky_patch.contains_vector(target_vector)
        ]
        return contained or coarse

    def _solve_detector_inverse(
        self,
        detector_id: str,
        target_vector: np.ndarray,
        *,
        local_bounds: tuple[float, float] = (0.0, 1.0),
    ) -> InverseCandidate:
        detector = self.registry.get_detector(detector_id)
        if detector.sky_patch is None:
            raise ValueError(f"{detector_id} does not have a sky patch attached.")
        lower_bound, upper_bound = local_bounds

        def loss(local_uv: np.ndarray) -> float:
            vector = detector.sky_patch.vector_at(float(local_uv[0]), float(local_uv[1]))
            return angular_distance_rad(target_vector, vector)

        best_solution = None
        best_loss = None
        for guess in self.registry.config.sky_inverse_initial_guesses:
            result = minimize(
                loss,
                x0=np.array(guess, dtype=float),
                method="L-BFGS-B",
                bounds=((lower_bound, upper_bound), (lower_bound, upper_bound)),
                options={"maxiter": self.registry.config.sky_inverse_optimizer_maxiter},
            )
            candidate_uv = np.clip(result.x.astype(float), lower_bound, upper_bound)
            candidate_loss = loss(candidate_uv)
            if best_loss is None or candidate_loss < best_loss:
                best_loss = candidate_loss
                best_solution = candidate_uv

        if best_solution is None or best_loss is None:
            raise RuntimeError(f"Inverse solve failed for {detector_id}")

        fitted_vector = detector.sky_patch.vector_at(float(best_solution[0]), float(best_solution[1]))
        return InverseCandidate(
            detector_id=detector_id,
            u=float(best_solution[0]),
            v=float(best_solution[1]),
            residual_arcsec=angular_distance_arcsec(target_vector, fitted_vector),
        )

    def _result_from_local(
        self,
        detector_id: str,
        u: float,
        v: float,
        *,
        vector: np.ndarray | None = None,
        frame: str | None = None,
        residual_arcsec: float | None = None,
        candidates: tuple[InverseCandidate, ...] = (),
    ) -> TransformResult:
        detector = self.registry.get_detector(detector_id)
        x_mm, y_mm = local_to_focal(detector, u, v)
        field_x_deg, field_y_deg = local_to_field(detector, u, v)
        xpix, ypix = local_to_pixel(detector, u, v)

        l_deg = b_deg = ra_deg = dec_deg = None
        vector_xyz = None
        if vector is not None:
            ra_deg, dec_deg = vector_to_lonlat(vector)
            gal_vector = equatorial_to_galactic_vector(vector)
            l_deg, b_deg = vector_to_lonlat(gal_vector)
            vector_xyz = tuple(float(value) for value in vector.tolist())

        return TransformResult(
            status="ok",
            detector_id=detector_id,
            frame=frame,
            u=float(u),
            v=float(v),
            xpix=float(xpix),
            ypix=float(ypix),
            x_mm=float(x_mm),
            y_mm=float(y_mm),
            field_x_deg=float(field_x_deg),
            field_y_deg=float(field_y_deg),
            l_deg=None if l_deg is None else float(l_deg),
            b_deg=None if b_deg is None else float(b_deg),
            ra_deg=None if ra_deg is None else float(ra_deg),
            dec_deg=None if dec_deg is None else float(dec_deg),
            vector_xyz=vector_xyz,
            residual_arcsec=residual_arcsec,
            candidates=candidates,
        )

    def _out_of_fov_result(
        self,
        target_vector: np.ndarray,
        candidates: list[InverseCandidate] | None = None,
    ) -> TransformResult:
        ra_deg, dec_deg = vector_to_lonlat(target_vector)
        gal_vector = equatorial_to_galactic_vector(target_vector)
        l_deg, b_deg = vector_to_lonlat(gal_vector)
        return TransformResult(
            status="out_of_fov",
            detector_id=None,
            frame="equatorial",
            l_deg=float(l_deg),
            b_deg=float(b_deg),
            ra_deg=float(ra_deg),
            dec_deg=float(dec_deg),
            vector_xyz=tuple(float(value) for value in target_vector.tolist()),
            candidates=tuple(candidates or ()),
        )

    @staticmethod
    def _sky_input_to_vector(
        *,
        l: float | None = None,
        b: float | None = None,
        ra: float | None = None,
        dec: float | None = None,
    ) -> np.ndarray:
        if l is not None or b is not None:
            if l is None or b is None:
                raise ValueError("Both l and b are required for galactic sky input.")
            gal_vector = lonlat_to_vector(l, b)
            return galactic_to_equatorial_vector(gal_vector)
        if ra is None or dec is None:
            raise ValueError("Provide either (l, b) or (ra, dec) sky coordinates.")
        return lonlat_to_vector(ra, dec)


def pixel_to_focal(registry: Registry, detector_id: str, xpix: float, ypix: float) -> TransformResult:
    return Transformer(registry).pixel_to_focal(detector_id, xpix, ypix)


def focal_to_pixel(registry: Registry, detector_id: str, x_mm: float, y_mm: float) -> TransformResult:
    return Transformer(registry).focal_to_pixel(detector_id, x_mm, y_mm)


def focal_to_field(registry: Registry, detector_id: str, x_mm: float, y_mm: float) -> TransformResult:
    return Transformer(registry).focal_to_field(detector_id, x_mm, y_mm)


def field_to_focal(
    registry: Registry,
    detector_id: str,
    field_x_deg: float,
    field_y_deg: float,
) -> TransformResult:
    return Transformer(registry).field_to_focal(detector_id, field_x_deg, field_y_deg)


def focal_to_sky(
    registry: Registry,
    detector_id: str,
    x_mm: float,
    y_mm: float,
    *,
    frame: str = "galactic",
) -> TransformResult:
    return Transformer(registry).focal_to_sky(detector_id, x_mm, y_mm, frame=frame)


def pixel_to_sky(
    registry: Registry,
    detector_id: str,
    xpix: float,
    ypix: float,
    *,
    frame: str = "galactic",
) -> TransformResult:
    return Transformer(registry).pixel_to_sky(detector_id, xpix, ypix, frame=frame)


def sky_to_focal(
    registry: Registry,
    *,
    l: float | None = None,
    b: float | None = None,
    ra: float | None = None,
    dec: float | None = None,
) -> TransformResult:
    return Transformer(registry).sky_to_focal(l=l, b=b, ra=ra, dec=dec)


def transform(
    registry: Registry,
    *,
    from_coord: str,
    to_coord: str,
    detector_id: str | None = None,
    frame: str = "galactic",
    **coords,
) -> TransformResult:
    return Transformer(registry).transform(
        from_coord=from_coord,
        to_coord=to_coord,
        detector_id=detector_id,
        frame=frame,
        **coords,
    )
