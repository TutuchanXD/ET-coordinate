# ET Coordinate Package

This package implements the ET V0 focal-plane coordinate-conversion prototype.

It provides:

- per-detector `pixel <-> focal <-> field` conversion
- `focal -> sky` via boundary curves plus a Coons patch
- `sky -> focal` via candidate screening and bounded numerical optimization
- sky point / sky region classification against detector footprints
- Gaia DR3 catalog queries by detector footprint or arbitrary sky region
- an interactive coordinate explorer that links sky, field, focal, and local detector views
- validation and regression tests against the three CSV inputs

## Layout

- `data/`: copied CSV inputs used by tests and examples
- `src/et_coord/`: package implementation
- `tests/`: regression and round-trip tests
- `examples/plot_footprints.py`: simple focal/sky footprint visualization
- `examples/launch_coordinate_server.py`: starts the recommended dynamic explorer
- `examples/launch_coordinate_explorer.py`: writes the older static HTML explorer
- `data_microlens/`: microlens payload data; currently supports guide-only mode
- `demo/microlens_guide_only_demo.ipynb`: guide-only microlens guider data demo
- `demo/gaia_query_demo.ipynb`: quick demo of region classification and Gaia queries
- `demo/focal_plane_layout_demo.ipynb`: focal-plane layout demo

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

## Frozen Semantic Registry Identity

The default transit registry has an owner-approved semantic-content identity.
The stable digest covers the registry identity schema, required CSV bytes,
every `ETCoordConfig` field, and the coordinate-transform algorithm sources:

```text
semantic_content_sha256 = 649fc99bbdc960d036d3da5865b045048d272de36bd20008d21660af01ce2fa4
```

It deliberately excludes governance fields, documentation, the local absolute
path, and the identity/attestation implementation itself. This separation means
that recording the approval does not change the content being approved and
avoids a self-referential hash.

At runtime, verify the bundled decision against the data, configuration, and
installed coordinate implementation before accepting `owner_frozen`:

```python
from et_coord import (
    semantic_registry_manifest,
    verify_semantic_registry_owner_attestation,
)

verification = verify_semantic_registry_owner_attestation("data")
if not verification["verified"]:
    raise RuntimeError(verification["errors"])

manifest = semantic_registry_manifest("data")
assert manifest["freeze_status"] == "owner_frozen"
assert manifest["semantic_content_sha256"] == verification[
    "actual_semantic_content_sha256"
]
```

The bundled attestation records:

- decision: `approve_owner_freeze`
- owner role: `ET science/project owner`
- decision date: `2026-07-22`
- verification method: `runtime_semantic_content_sha256_equality`
- cryptographic signature: `false`

This is intentionally a declarative decision record, not a cryptographic
signature and not authentication of a person or signing key. Runtime
verification assumes the installed package distribution is trusted. It checks
that the recomputed semantic-content digest and historical candidate digest
match the bundled record, that the record digest is intact, and that a supplied
record exactly matches the bundled approval. Merely changing `freeze_status`,
or creating a new self-consistent record, cannot produce a verified approval.

The identity schema remains additive `et_coord.semantic_registry_identity.v1`.
The former candidate remains traceable in every frozen manifest as:

```text
candidate sha256 = 19b3312a6528fcec2b481aea11ecdb5df9b2aa8408db7372897a3fb990545782
```

If any required CSV byte, semantic configuration field, or covered algorithm
source changes, `semantic_registry_manifest(...)` fails closed to
`candidate_pending_owner_freeze`, sets `owner_approval_required=true`, and does
not attach owner authority. A changed semantic identity needs a new explicit
owner decision; the current attestation must not be reused.

## Guide-Only Mode

The default registry represents the ET transit focal plane with four main
detectors and four guide detectors. The package also supports a guide-only
registry for data sets that contain guide cameras without a matching main-camera
sky model:

```python
from et_coord import ETCoordConfig, Transformer, load_registry

registry = load_registry("data_microlens", ETCoordConfig.microlens_guide_only())
transformer = Transformer(registry)
sky = transformer.pixel_to_sky("guide_top", xpix=1024.0, ypix=1024.0)
```

The microlens guide-only data set intentionally contains only `fov.csv` and
`guiding_cmos_edge.csv`; `load_registry(..., ETCoordConfig.microlens_guide_only())`
does not require `all_projected_points.csv`. Its `cmos_id` convention is the
package default: `1=guide_top`, `2=guide_left`, `3=guide_bottom`, `4=guide_right`.
Use `ETCoordConfig.transit_guide_only()` for transit guide-only subsets, so the
payload and detector subset remain explicit. Do not combine microlens guide-only
pointing with the default ET transit main-camera sky patches as one physical
instrument model. When microlens main-detector data arrives, it should extend
`data_microlens/` and use `ETCoordConfig.microlens()`.

## Sky Regions And Gaia Queries

The package can classify sky points / sky regions against detector footprints,
and can query a Gaia DR3 catalog stored as `healpix_n05_nested_*.csv` files.
The Gaia queries default to J2000-style positions by linearly propagating the
catalog `ra/dec` from each source `ref_epoch` to `target_epoch=2000.0` using
`pmra/pmdec`.

```python
from et_coord import (
    GaiaCatalog,
    GaiaSourceFilter,
    SkyCircleRegion,
    SkyPolygonRegion,
    classify_sky_point,
    classify_sky_region,
    query_detector_sources,
    query_region_sources,
)

catalog = GaiaCatalog("/home/cxgao/gaia_dr3_19mag")

point = classify_sky_point(registry, 270.0, 58.0, frame="equatorial")
region = SkyCircleRegion(lon_deg=270.0, lat_deg=58.0, radius_deg=0.6, frame="equatorial")
match = classify_sky_region(registry, region)

guide_stars = query_detector_sources(
    registry,
    catalog,
    "guide_top",
    filters=GaiaSourceFilter(g_mean_mag_max=12.0),
    include_coords=("pixel", "focal", "field"),
)

region_stars = query_region_sources(
    registry,
    catalog,
    SkyPolygonRegion(
        vertices_deg=((269.5, 57.5), (270.5, 57.5), (270.5, 58.5), (269.5, 58.5)),
        frame="equatorial",
    ),
    filters=GaiaSourceFilter(g_mean_mag_max=14.0),
    include_coords=("pixel",),
    target_epoch=2000.0,
)
```

Useful public query types:

- `SkyCircleRegion`: sky circle in `equatorial` or `galactic`
- `SkyPolygonRegion`: sky polygon in `equatorial` or `galactic`
- `classify_sky_point(...)`: tells you whether a point falls inside any detector
- `classify_sky_region(...)`: tells you whether a region is contained, intersects, or is outside
- `query_detector_sources(...)`: returns all catalog stars inside one detector
- `query_region_sources(...)`: returns all catalog stars inside the overlap of a sky region and detector footprints

`query_detector_sources` and `query_region_sources` always return sky columns
(`ra_deg`, `dec_deg`, `l_deg`, `b_deg`) plus the requested detector-space
columns:

- `pixel`: `u`, `v`, `xpix`, `ypix`, `inside_detector`
- `focal`: `focal_x_mm`, `focal_y_mm`
- `field`: `field_x_deg`, `field_y_deg`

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

## License

This project is licensed under the GNU General Public License v3.0.

## Notes

- Internal sky vectors are stored in an equatorial J2000 basis.
- The current main-edge mapping, guide `cmos_id` mapping, and guide boundary
  ordering remain configuration-driven conventions.
- The dynamic explorer serves Plotly locally and keeps browser payloads small by
  sending outlines plus backend-resolved selections instead of dense point
  clouds.
- This is a V0 approximation package. Boundary interpolation can be replaced by
  denser LUTs or a later optical model without breaking the package structure.
