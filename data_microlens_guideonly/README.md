# Microlens Guide-Only Data

This directory contains a guide-only registry dataset for the microlens guider
cameras. Load it with:

```python
from et_coord import ETCoordConfig, load_registry

registry = load_registry("data_microlens_guideonly", ETCoordConfig.guide_only())
```

Files:

- `fov.csv`: four microlens guider detector footprints in focal millimeters and
  field degrees.
- `guiding_cmos_edge.csv`: ET-compatible 400-point boundary loops with
  `cmos_id` values matching the package defaults:
  `1=guide_top`, `2=guide_left`, `3=guide_bottom`, `4=guide_right`.
- `original/`: source CSV and orientation report used to verify detector naming.

The sky boundaries were generated from the boresight, focal length, and roll
convention in `examples/generate_microlens_guider_edges.py`. This dataset is
intentionally guide-only; it should not be mixed with the default ET transit
main-detector sky patches in one physical pointing model.
