# ET Coordinate Package

This package implements the ET V0 coordinate-conversion prototype described in
`ET_坐标转换包开发说明_V0_final.pdf`.

It provides:

- per-detector `pixel <-> focal <-> field` conversion
- `focal -> sky` via boundary curves plus a Coons patch
- `sky -> focal` via candidate screening and bounded numerical optimization
- validation and regression tests against the three CSV inputs

## Layout

- `data/`: copied CSV inputs used by tests and examples
- `src/et_coord/`: package implementation
- `tests/`: regression and round-trip tests
- `examples/plot_footprints.py`: simple focal/sky footprint visualization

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

All public transform calls return a `TransformResult` dataclass with the full
available coordinate chain, including `u`, `v`, pixel, focal, field, and sky
values when they are known.

## Notes

- Internal sky vectors are stored in an equatorial J2000 basis.
- The current main-edge mapping, guide `cmos_id` mapping, and guide boundary
  ordering remain configuration-driven conventions.
- This is a V0 approximation package. Boundary interpolation can be replaced by
  denser LUTs or a later optical model without breaking the package structure.
