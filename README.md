# ET Coordinate Package

This package implements the ET V0 coordinate-conversion prototype described in
`ET_坐标转换包开发说明_V0_final.pdf`.

It provides:

- per-detector `pixel <-> focal <-> field` conversion
- `focal -> sky` via boundary curves plus a Coons patch
- `sky -> focal` via candidate screening and bounded numerical optimization
- an interactive coordinate explorer that links sky, field, focal, and local detector views
- validation and regression tests against the three CSV inputs

## Layout

- `data/`: copied CSV inputs used by tests and examples
- `src/et_coord/`: package implementation
- `tests/`: regression and round-trip tests
- `examples/plot_footprints.py`: simple focal/sky footprint visualization
- `examples/launch_coordinate_server.py`: starts the recommended dynamic explorer
- `examples/launch_coordinate_explorer.py`: writes the older static HTML explorer

## Usage

```python
from pathlib import Path

from et_coord import Transformer, load_registry

root = Path("/home/cxgao/ET/et_focalplane")
registry = load_registry(root / "data")
transformer = Transformer(registry)

focal = transformer.pixel_to_focal("main_ru", xpix=1000.0, ypix=2000.0)
sky = transformer.focal_to_sky("main_ru", focal.x_mm, focal.y_mm, frame="galactic")
back = transformer.sky_to_focal(l=sky.l_deg, b=sky.b_deg)
```

For guiding and attitude-solving workflows, the package also exposes a focal-plane
principal-point definition and helpers to convert it into each detector's local
coordinates. The default principal point is defined in focal-plane millimeters
and currently fixed at `(0.0, 0.0)`:

```python
from et_coord import (
    PRINCIPAL_POINT_FOCAL_MM,
    all_detector_principal_points,
    detector_principal_point,
)

principal_points = all_detector_principal_points(registry)
guide_top = principal_points["guide_top"]
print(PRINCIPAL_POINT_FOCAL_MM, guide_top.xpix, guide_top.ypix, guide_top.inside_detector)

main_ru = detector_principal_point(registry, "main_ru")
print(main_ru.u, main_ru.v, main_ru.xpix, main_ru.ypix)
```

Each principal-point lookup returns a `PrincipalPointResult` with:

- `focal_x_mm`, `focal_y_mm`: the focal-plane principal-point definition
- `u`, `v`: detector-local normalized coordinates
- `xpix`, `ypix`: detector-local pixel coordinates
- `inside_detector`: whether the principal point falls inside that detector's footprint

The principal-point helpers intentionally allow off-detector solutions. This is
useful for guide-camera attitude pipelines where the focal-plane principal point
must remain globally well defined even when it falls outside the active detector
area.

All public transform calls return a `TransformResult` dataclass with the full
available coordinate chain, including `u`, `v`, pixel, focal, field, and sky
values when they are known.

## Interactive Explorer

```python
from pathlib import Path

from et_coord import start_coordinate_explorer_server

root = Path("/home/cxgao/ET/et_focalplane")
server, url = start_coordinate_explorer_server(root / "data")
print(url)
server.serve_forever()
```

The dynamic explorer is the recommended frontend. It serves Plotly locally,
ships only detector outlines to the browser, and resolves clicked points on the
Python backend in real time. This keeps the page small and enables exact
`sky/field/focal/local` coordinate lookup from arbitrary click positions.

It links four coordinate-space panels together:

- sky coordinates (`l`, `b`, with `RA`, `Dec` shown in the sidebar)
- field coordinates
- focal plane coordinates
- the selected detector's local pixel coordinates

The current explorer also supports:

- corner and detector-center snapping with visible highlight markers
- cross-panel point markers: selecting one point draws the corresponding
  position in sky, field, focal, and the active local panel together
- persistent multi-point history so earlier clicks remain visible for comparison
- editable `sky`, `field`, and `pixel` inputs in the sidebar
- linked zoom: zooming one global panel propagates the corresponding region to
  the other global panels
- high-contrast ring markers with a center dot so the precise selected location
  stays visible on light backgrounds
- linked local-panel switching: if a resolved point falls outside any detector
  footprint but is still within the global explorer field radius, the local
  panel follows the nearest detector and shows the point in that detector's
  pixel frame

### Explorer Semantics

- `field`, `focal`, and `local` interactions are accepted as long as the
  resolved point remains within a global explorer field radius of 17 deg.
- Points outside a detector footprint are marked in the sidebar as
  `outside footprint`, and the local panel automatically switches to the
  nearest detector.
- The fourth panel always shows the current detector-local pixel frame. When a
  point is outside all footprints, that panel follows the nearest detector and
  still draws the point there for context.
- Direct `sky` clicks or manual `sky` input outside detector sky patches use a
  constrained nearest-detector extrapolation and are explicitly marked as
  `approximate`.
- The approximate `sky` mode is intended for interactive exploration only; it
  should not be treated as a final calibrated inverse solution between
  detectors.

If you still want a fully self-contained file, the older static HTML exporter is
still available:

```python
from pathlib import Path

from et_coord import write_visualization_page

root = Path("/home/cxgao/ET/et_focalplane")
output = write_visualization_page(root / "data", root / "et_coordinate_explorer.html")
```

## Notes

- Internal sky vectors are stored in an equatorial J2000 basis.
- The current main-edge mapping, guide `cmos_id` mapping, and guide boundary
  ordering remain configuration-driven conventions.
- The dynamic explorer serves Plotly locally and keeps browser payloads small by
  sending outlines plus backend-resolved selections instead of dense point
  clouds.
- This is a V0 approximation package. Boundary interpolation can be replaced by
  denser LUTs or a later optical model without breaking the package structure.
