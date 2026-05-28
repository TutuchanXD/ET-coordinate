from __future__ import annotations

import json
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .focal_field import local_to_field, local_to_focal
from .focal_pixel import local_to_pixel
from .geometry import equatorial_to_galactic_vector, vector_to_lonlat
from .models import Registry
from .registry import load_registry


DETECTOR_COLORS = {
    "main_lu": "#0f766e",
    "main_ru": "#0ea5e9",
    "main_ld": "#dc6803",
    "main_rd": "#ef4444",
    "guide_top": "#7c3aed",
    "guide_left": "#14b8a6",
    "guide_bottom": "#f59e0b",
    "guide_right": "#8b5cf6",
}


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ET Coordinate Explorer</title>
  <style>
    :root {{
      --bg: #f5f1e8;
      --panel: rgba(255, 255, 255, 0.86);
      --ink: #18212d;
      --muted: #607082;
      --accent: #0f766e;
      --accent-soft: rgba(15, 118, 110, 0.12);
      --line: rgba(24, 33, 45, 0.09);
      --shadow: 0 20px 45px rgba(24, 33, 45, 0.08);
    }}

    * {{
      box-sizing: border-box;
    }}

    body {{
      margin: 0;
      font-family: "Avenir Next", "Segoe UI", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(14, 165, 233, 0.12), transparent 24rem),
        radial-gradient(circle at bottom right, rgba(217, 119, 6, 0.12), transparent 28rem),
        var(--bg);
    }}

    .shell {{
      width: min(1500px, calc(100vw - 32px));
      margin: 24px auto 40px;
      display: grid;
      grid-template-columns: minmax(280px, 360px) minmax(0, 1fr);
      gap: 20px;
      align-items: start;
    }}

    .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 24px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(18px);
    }}

    .sidebar {{
      padding: 24px;
      position: sticky;
      top: 24px;
    }}

    .eyebrow {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}

    h1 {{
      margin: 16px 0 10px;
      font-size: clamp(28px, 3vw, 40px);
      line-height: 1.05;
      letter-spacing: -0.03em;
    }}

    .lead {{
      margin: 0 0 18px;
      color: var(--muted);
      line-height: 1.6;
      font-size: 15px;
    }}

    .meta-grid,
    .coords-grid {{
      display: grid;
      gap: 12px;
    }}

    .meta-grid {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
      margin-top: 18px;
    }}

    .meta-card,
    .coord-card {{
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 14px 16px;
      background: rgba(255, 255, 255, 0.72);
    }}

    .meta-card .label,
    .coord-card .label {{
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 6px;
    }}

    .meta-card .value {{
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}

    .coords-grid {{
      margin-top: 18px;
    }}

    .coord-card pre {{
      margin: 0;
      font-family: "SFMono-Regular", "Menlo", monospace;
      font-size: 12px;
      line-height: 1.6;
      white-space: pre-wrap;
      word-break: break-word;
    }}

    .legend {{
      margin-top: 18px;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px 14px;
    }}

    .legend-item {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 13px;
      color: var(--muted);
    }}

    .swatch {{
      width: 12px;
      height: 12px;
      border-radius: 999px;
      flex: none;
    }}

    .tips {{
      margin-top: 18px;
      padding: 16px;
      border-radius: 18px;
      border: 1px dashed rgba(15, 118, 110, 0.28);
      background: rgba(15, 118, 110, 0.05);
      color: var(--muted);
      font-size: 13px;
      line-height: 1.7;
    }}

    .toggle-row {{
      display: flex;
      gap: 10px;
      margin-top: 18px;
      margin-bottom: 4px;
    }}

    .toggle-button {{
      appearance: none;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.72);
      color: var(--muted);
      border-radius: 999px;
      padding: 10px 14px;
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
      transition: all 140ms ease;
    }}

    .toggle-button.active {{
      color: white;
      background: var(--accent);
      border-color: var(--accent);
      box-shadow: 0 10px 20px rgba(15, 118, 110, 0.18);
    }}

    .stage {{
      padding: 12px;
    }}

    .plot-frame {{
      padding: 10px;
    }}

    @media (max-width: 1100px) {{
      .shell {{
        grid-template-columns: 1fr;
      }}

      .sidebar {{
        position: static;
      }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <aside class="sidebar card">
      <div class="eyebrow">ET Coordinate Explorer</div>
      <h1>Coordinate spaces, linked together.</h1>
      <p class="lead">
        Click a point in any panel to inspect its coordinates across sky,
        field, focal, and detector-local spaces. Detector corners and centers
        will snap when the pointer lands nearby.
      </p>
      <section class="meta-grid">
        <div class="meta-card">
          <div class="label">Detector</div>
          <div class="value" id="detector-id">--</div>
        </div>
        <div class="meta-card">
          <div class="label">Point Type</div>
          <div class="value" id="point-kind">--</div>
        </div>
        <div class="meta-card">
          <div class="label">Local uv</div>
          <div class="value" id="local-uv">--</div>
        </div>
        <div class="meta-card">
          <div class="label">Pixel</div>
          <div class="value" id="pixel-coords">--</div>
        </div>
      </section>
      <section class="coords-grid">
        <div class="coord-card">
          <div class="label">Sky</div>
          <pre id="sky-coords">--</pre>
        </div>
        <div class="coord-card">
          <div class="label">Field</div>
          <pre id="field-coords">--</pre>
        </div>
        <div class="coord-card">
          <div class="label">Focal</div>
          <pre id="focal-coords">--</pre>
        </div>
      </section>
      <div class="toggle-row">
        <button class="toggle-button active" id="sky-galactic" type="button">Sky: Galactic</button>
        <button class="toggle-button" id="sky-equatorial" type="button">Sky: Equatorial</button>
      </div>
      <section class="legend" id="legend"></section>
      <section class="tips">
        Clicking selects the nearest sampled point through an invisible picking
        layer, with explicit snapping to corners and detector centers. This is
        a clean interactive prototype before adding live continuous inverse
        solving directly in the browser.
      </section>
    </aside>
    <main class="stage card">
      <div class="plot-frame">
        {{PLOT_HTML}}
      </div>
    </main>
  </div>
  <script>
    const ET_COORD_BUNDLE = {{BUNDLE_JSON}};
    const ET_COORD_TRACES = {{TRACE_JSON}};

    const figure = document.getElementById('et-coordinate-figure');
    const legend = document.getElementById('legend');
    const galacticButton = document.getElementById('sky-galactic');
    const equatorialButton = document.getElementById('sky-equatorial');
    const detectorIdEl = document.getElementById('detector-id');
    const pointKindEl = document.getElementById('point-kind');
    const localUvEl = document.getElementById('local-uv');
    const pixelCoordsEl = document.getElementById('pixel-coords');
    const skyCoordsEl = document.getElementById('sky-coords');
    const fieldCoordsEl = document.getElementById('field-coords');
    const focalCoordsEl = document.getElementById('focal-coords');
    let currentSkyFrame = 'galactic';
    let selectedIndex = ET_COORD_BUNDLE.default_index;

    Object.entries(ET_COORD_BUNDLE.detector_colors).forEach(([detectorId, color]) => {{
      const item = document.createElement('div');
      item.className = 'legend-item';
      item.innerHTML = `<span class="swatch" style="background:${{color}}"></span>${{detectorId}}`;
      legend.appendChild(item);
    }});

    function formatPair(label1, value1, label2, value2, digits = 6) {{
      return `${{label1}}=${{Number(value1).toFixed(digits)}}\\n${{label2}}=${{Number(value2).toFixed(digits)}}`;
    }}

    function skyCoordsFor(sample) {{
      return currentSkyFrame === 'galactic'
        ? [sample.sky_gal_x, sample.sky_gal_y]
        : [sample.sky_eq_x, sample.sky_eq_y];
    }}

    function snapIndex(sample, panel) {{
      const specials = panel === 'local'
        ? ET_COORD_BUNDLE.special_indices.local[sample.detector_id]
        : ET_COORD_BUNDLE.special_indices[panel];
      const threshold = panel === 'local'
        ? ET_COORD_BUNDLE.local_snap_thresholds[sample.detector_id]
        : ET_COORD_BUNDLE.snap_thresholds[panel];

      let bestIndex = sample.sample_index;
      let bestDistance = Number.POSITIVE_INFINITY;
      for (const specialIndex of specials) {{
        const special = ET_COORD_BUNDLE.samples[specialIndex];
        const [sampleX, sampleY] = panel === 'sky'
          ? skyCoordsFor(sample)
          : [sample[panel + '_x'], sample[panel + '_y']];
        const [specialX, specialY] = panel === 'sky'
          ? skyCoordsFor(special)
          : [special[panel + '_x'], special[panel + '_y']];
        const dx = sampleX - specialX;
        const dy = sampleY - specialY;
        const distance = Math.hypot(dx, dy);
        if (distance < bestDistance) {{
          bestDistance = distance;
          bestIndex = specialIndex;
        }}
      }}
      return bestDistance <= threshold ? bestIndex : sample.sample_index;
    }}

    function setLocalVisibility(detectorId) {{
      const visibility = [];
      const traceIds = [];
      Object.entries(ET_COORD_TRACES.local_samples).forEach(([name, traceIndex]) => {{
        traceIds.push(traceIndex);
        visibility.push(name === detectorId);
      }});
      Object.entries(ET_COORD_TRACES.picker.local).forEach(([name, traceIndex]) => {{
        traceIds.push(traceIndex);
        visibility.push(name === detectorId);
      }});
      Object.entries(ET_COORD_TRACES.local_polygons).forEach(([name, traceIndex]) => {{
        traceIds.push(traceIndex);
        visibility.push(name === detectorId);
      }});

      Plotly.restyle(figure, {{visible: visibility}}, traceIds);
      const range = ET_COORD_BUNDLE.local_ranges[detectorId];
      Plotly.relayout(figure, {{
        'xaxis4.range': range.x,
        'yaxis4.range': range.y,
      }});
    }}

    function updateMarkers(sample) {{
      const [skyX, skyY] = skyCoordsFor(sample);
      Plotly.restyle(figure, {{
        x: [[skyX]],
        y: [[skyY]],
      }}, [ET_COORD_TRACES.selected.sky]);
      Plotly.restyle(figure, {{
        x: [[sample.field_x]],
        y: [[sample.field_y]],
      }}, [ET_COORD_TRACES.selected.field]);
      Plotly.restyle(figure, {{
        x: [[sample.focal_x]],
        y: [[sample.focal_y]],
      }}, [ET_COORD_TRACES.selected.focal]);
      Plotly.restyle(figure, {{
        x: [[sample.local_x]],
        y: [[sample.local_y]],
      }}, [ET_COORD_TRACES.selected.local]);
      setLocalVisibility(sample.detector_id);
    }}

    function updateCards(sample) {{
      selectedIndex = sample.sample_index;
      detectorIdEl.textContent = sample.detector_id;
      pointKindEl.textContent = sample.kind_label;
      localUvEl.textContent = `u=${{sample.u.toFixed(4)}}, v=${{sample.v.toFixed(4)}}`;
      pixelCoordsEl.textContent = `x=${{sample.xpix.toFixed(2)}}, y=${{sample.ypix.toFixed(2)}}`;
      skyCoordsEl.textContent =
        formatPair('l', sample.l_deg, 'b', sample.b_deg) +
        `\\nRA=${{sample.ra_deg.toFixed(6)}}\\nDec=${{sample.dec_deg.toFixed(6)}}`;
      fieldCoordsEl.textContent = formatPair('fx', sample.field_x_deg, 'fy', sample.field_y_deg);
      focalCoordsEl.textContent = formatPair('X', sample.x_mm, 'Y', sample.y_mm);
    }}

    function selectSample(sampleIndex, panel) {{
      const sample = ET_COORD_BUNDLE.samples[sampleIndex];
      const snappedSample = ET_COORD_BUNDLE.samples[snapIndex(sample, panel)];
      updateMarkers(snappedSample);
      updateCards(snappedSample);
    }}

    function switchSkyFrame(frame) {{
      currentSkyFrame = frame;
      galacticButton.classList.toggle('active', frame === 'galactic');
      equatorialButton.classList.toggle('active', frame === 'equatorial');

      const sampleTraceIds = [];
      const sampleTraceX = [];
      const sampleTraceY = [];
      const pickerTraceIds = [];
      const pickerTraceX = [];
      const pickerTraceY = [];
      const polygonTraceIds = [];
      const polygonTraceX = [];
      const polygonTraceY = [];

      Object.entries(ET_COORD_TRACES.sky_samples).forEach(([detectorId, traceIndex]) => {{
        sampleTraceIds.push(traceIndex);
        const [xValues, yValues] = frame === 'galactic'
          ? [ET_COORD_BUNDLE.detector_samples_xy.sky_gal[detectorId].x, ET_COORD_BUNDLE.detector_samples_xy.sky_gal[detectorId].y]
          : [ET_COORD_BUNDLE.detector_samples_xy.sky_eq[detectorId].x, ET_COORD_BUNDLE.detector_samples_xy.sky_eq[detectorId].y];
        sampleTraceX.push(xValues);
        sampleTraceY.push(yValues);
      }});
      Object.entries(ET_COORD_TRACES.picker.sky).forEach(([detectorId, traceIndex]) => {{
        pickerTraceIds.push(traceIndex);
        const [xValues, yValues] = frame === 'galactic'
          ? [ET_COORD_BUNDLE.detector_samples_xy.sky_gal[detectorId].x, ET_COORD_BUNDLE.detector_samples_xy.sky_gal[detectorId].y]
          : [ET_COORD_BUNDLE.detector_samples_xy.sky_eq[detectorId].x, ET_COORD_BUNDLE.detector_samples_xy.sky_eq[detectorId].y];
        pickerTraceX.push(xValues);
        pickerTraceY.push(yValues);
      }});

      Object.entries(ET_COORD_TRACES.sky_polygons).forEach(([detectorId, traceIndex]) => {{
        polygonTraceIds.push(traceIndex);
        const polygon = frame === 'galactic'
          ? ET_COORD_BUNDLE.detector_polygons[detectorId].sky_gal
          : ET_COORD_BUNDLE.detector_polygons[detectorId].sky_eq;
        polygonTraceX.push(polygon.map(point => point[0]));
        polygonTraceY.push(polygon.map(point => point[1]));
      }});

      Plotly.restyle(figure, {{x: sampleTraceX, y: sampleTraceY}}, sampleTraceIds);
      Plotly.restyle(figure, {{x: pickerTraceX, y: pickerTraceY}}, pickerTraceIds);
      Plotly.restyle(figure, {{x: polygonTraceX, y: polygonTraceY}}, polygonTraceIds);
      Plotly.relayout(figure, {{
        'xaxis.title.text': frame === 'galactic' ? 'l_deg' : 'ra_deg',
        'yaxis.title.text': frame === 'galactic' ? 'b_deg' : 'dec_deg',
      }});
      updateMarkers(ET_COORD_BUNDLE.samples[selectedIndex]);
    }}

    function initializeExplorer() {{
      if (figure.dataset.etCoordReady === '1') {{
        return;
      }}
      figure.dataset.etCoordReady = '1';

      figure.on('plotly_click', (event) => {{
        const point = event.points?.[0];
        if (!point) {{
          return;
        }}
        const trace = figure.data[point.curveNumber];
        if (!trace.meta || trace.meta[1] !== 'sample') {{
          return;
        }}
        selectSample(Number(point.customdata), trace.meta[0]);
      }});

      galacticButton.addEventListener('click', () => switchSkyFrame('galactic'));
      equatorialButton.addEventListener('click', () => switchSkyFrame('equatorial'));
      selectSample(ET_COORD_BUNDLE.default_index, 'focal');
    }}

    function bootExplorer() {{
      if (!window.Plotly || !figure || typeof figure.on !== 'function' || !figure.data || !figure.data.length) {{
        window.requestAnimationFrame(bootExplorer);
        return;
      }}
      initializeExplorer();
    }}

    bootExplorer();
  </script>
</body>
</html>
"""


def _closed_polygon(points: np.ndarray) -> np.ndarray:
    return np.vstack([points, points[0]])


def _default_detector_id(registry: Registry, *, preferred: str = "main_ru") -> str:
    detector = registry.detectors.get(preferred)
    if detector is not None and detector.sky_patch is not None:
        return preferred

    for detector_id, detector in registry.detectors.items():
        if detector.sky_patch is not None:
            return detector_id

    raise ValueError("Registry does not contain any detector with an attached sky patch.")


def _kind_label(kind: str) -> str:
    labels = {
        "corner": "Corner",
        "center": "Center",
        "grid": "Grid sample",
    }
    return labels.get(kind, kind)


def _sample_record(
    detector_id: str,
    detector,
    u: float,
    v: float,
    *,
    kind: str,
    sample_index: int,
) -> dict[str, object]:
    x_mm, y_mm = local_to_focal(detector, u, v)
    field_x_deg, field_y_deg = local_to_field(detector, u, v)
    xpix, ypix = local_to_pixel(detector, u, v)
    vector = detector.sky_patch.vector_at(u, v)
    ra_deg, dec_deg = vector_to_lonlat(vector)
    gal_vector = equatorial_to_galactic_vector(vector)
    l_deg, b_deg = vector_to_lonlat(gal_vector)
    return {
        "sample_index": sample_index,
        "detector_id": detector_id,
        "kind": kind,
        "kind_label": _kind_label(kind),
        "u": float(u),
        "v": float(v),
        "xpix": float(xpix),
        "ypix": float(ypix),
        "x_mm": float(x_mm),
        "y_mm": float(y_mm),
        "field_x_deg": float(field_x_deg),
        "field_y_deg": float(field_y_deg),
        "l_deg": float(l_deg),
        "b_deg": float(b_deg),
        "ra_deg": float(ra_deg),
        "dec_deg": float(dec_deg),
        "sky_gal_x": float(l_deg),
        "sky_gal_y": float(b_deg),
        "sky_eq_x": float(ra_deg),
        "sky_eq_y": float(dec_deg),
        "sky_x": float(l_deg),
        "sky_y": float(b_deg),
        "field_x": float(field_x_deg),
        "field_y": float(field_y_deg),
        "focal_x": float(x_mm),
        "focal_y": float(y_mm),
        "local_x": float(xpix),
        "local_y": float(ypix),
    }


def build_visualization_bundle(
    registry: Registry,
    *,
    sample_resolution: int = 29,
) -> dict[str, object]:
    samples: list[dict[str, object]] = []
    special_indices = {
        "sky": [],
        "field": [],
        "focal": [],
        "local": {detector_id: [] for detector_id in registry.detectors},
    }
    detector_samples = {detector_id: [] for detector_id in registry.detectors}
    detector_polygons = {}
    local_ranges = {}

    focal_points = []
    field_points = []
    sky_points = []
    sky_eq_points = []
    detector_samples_xy = {
        "sky_gal": {},
        "sky_eq": {},
    }
    detector_order: list[str] = []

    for detector_id, detector in registry.detectors.items():
        if detector.sky_patch is None:
            continue
        detector_order.append(detector_id)

        u_values = np.linspace(0.0, 1.0, sample_resolution)
        v_values = np.linspace(0.0, 1.0, sample_resolution)
        for u in u_values:
            for v in v_values:
                kind = "grid"
                if (u, v) in {(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)}:
                    kind = "corner"
                elif abs(u - 0.5) < 1e-12 and abs(v - 0.5) < 1e-12:
                    kind = "center"

                sample = _sample_record(
                    detector_id,
                    detector,
                    float(u),
                    float(v),
                    kind=kind,
                    sample_index=len(samples),
                )
                samples.append(sample)
                detector_samples[detector_id].append(sample["sample_index"])
                focal_points.append((sample["focal_x"], sample["focal_y"]))
                field_points.append((sample["field_x"], sample["field_y"]))
                sky_points.append((sample["sky_gal_x"], sample["sky_gal_y"]))
                sky_eq_points.append((sample["sky_eq_x"], sample["sky_eq_y"]))
                if kind != "grid":
                    special_indices["sky"].append(sample["sample_index"])
                    special_indices["field"].append(sample["sample_index"])
                    special_indices["focal"].append(sample["sample_index"])
                    special_indices["local"][detector_id].append(sample["sample_index"])

        gal_polygon = np.array(
            [
                vector_to_lonlat(equatorial_to_galactic_vector(vector))
                for vector in detector.sky_patch.boundary_loop_vectors
            ],
            dtype=float,
        )
        eq_polygon = np.array(
            [vector_to_lonlat(vector) for vector in detector.sky_patch.boundary_loop_vectors],
            dtype=float,
        )
        detector_polygons[detector_id] = {
            "focal": _closed_polygon(detector.focal_corners).tolist(),
            "field": _closed_polygon(detector.field_corners).tolist(),
            "sky_gal": _closed_polygon(gal_polygon).tolist(),
            "sky_eq": _closed_polygon(eq_polygon).tolist(),
            "local": [
                [0.0, 0.0],
                [detector.pixel_width, 0.0],
                [detector.pixel_width, detector.pixel_height],
                [0.0, detector.pixel_height],
                [0.0, 0.0],
            ],
        }
        sky_sample_indices = detector_samples[detector_id]
        detector_samples_xy["sky_gal"][detector_id] = {
            "x": [samples[index]["sky_gal_x"] for index in sky_sample_indices],
            "y": [samples[index]["sky_gal_y"] for index in sky_sample_indices],
        }
        detector_samples_xy["sky_eq"][detector_id] = {
            "x": [samples[index]["sky_eq_x"] for index in sky_sample_indices],
            "y": [samples[index]["sky_eq_y"] for index in sky_sample_indices],
        }
        local_ranges[detector_id] = {
            "x": [-0.06 * detector.pixel_width, 1.06 * detector.pixel_width],
            "y": [-0.06 * detector.pixel_height, 1.06 * detector.pixel_height],
        }

    focal_array = np.array(focal_points, dtype=float)
    field_array = np.array(field_points, dtype=float)
    sky_array = np.array(sky_points, dtype=float)
    sky_eq_array = np.array(sky_eq_points, dtype=float)

    focal_extent = np.ptp(focal_array, axis=0)
    field_extent = np.ptp(field_array, axis=0)
    sky_extent = np.ptp(sky_array, axis=0)
    sky_eq_extent = np.ptp(sky_eq_array, axis=0)

    default_detector_id = _default_detector_id(registry)
    default_index = next(
        sample["sample_index"]
        for sample in samples
        if sample["detector_id"] == default_detector_id and sample["kind"] == "center"
    )

    return {
        "samples": samples,
        "special_indices": special_indices,
        "detector_samples": detector_samples,
        "detector_polygons": detector_polygons,
        "detector_samples_xy": detector_samples_xy,
        "detector_colors": {
            detector_id: DETECTOR_COLORS.get(detector_id, "#18212d")
            for detector_id in detector_order
        },
        "default_index": default_index,
        "local_ranges": local_ranges,
        "snap_thresholds": {
            "focal": float(np.hypot(*focal_extent) * 0.035),
            "field": float(np.hypot(*field_extent) * 0.035),
            "sky": float(max(np.hypot(*sky_extent), np.hypot(*sky_eq_extent)) * 0.035),
        },
        "local_snap_thresholds": {
            detector_id: float(
                np.hypot(*np.array(local_ranges[detector_id]["x"]) * 0 + [
                    registry.detectors[detector_id].pixel_width,
                    registry.detectors[detector_id].pixel_height,
                ])
                * 0.055
            )
            for detector_id in registry.detectors
        },
    }


def _sample_arrays(bundle: dict[str, object], detector_id: str, panel: str) -> tuple[list[float], list[float], list[int]]:
    sample_indices = bundle["detector_samples"][detector_id]
    samples = bundle["samples"]
    return (
        [samples[index][f"{panel}_x"] for index in sample_indices],
        [samples[index][f"{panel}_y"] for index in sample_indices],
        sample_indices,
    )


def _polygon_arrays(bundle: dict[str, object], detector_id: str, panel: str) -> tuple[list[float], list[float]]:
    polygon = np.array(bundle["detector_polygons"][detector_id][panel], dtype=float)
    return polygon[:, 0].tolist(), polygon[:, 1].tolist()


def _initial_sample(bundle: dict[str, object]) -> dict[str, object]:
    return bundle["samples"][bundle["default_index"]]


def _create_plot(bundle: dict[str, object]) -> tuple[go.Figure, dict[str, object]]:
    initial = _initial_sample(bundle)
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Sky Coordinates (galactic l / b)",
            "Field Coordinates (deg, +X left)",
            "Focal Plane (mm, +X left)",
            "Detector Local Coordinates (pixel)",
        ),
        horizontal_spacing=0.08,
        vertical_spacing=0.12,
    )
    trace_indices = {
        "selected": {},
        "picker": {"sky": {}, "field": {}, "focal": {}, "local": {}},
        "local_samples": {},
        "local_polygons": {},
        "sky_samples": {},
        "sky_polygons": {},
    }

    for detector_id, color in bundle["detector_colors"].items():
        showlegend = True

        sky_x, sky_y, sky_custom = _sample_arrays(bundle, detector_id, "sky")
        sky_trace_index = len(fig.data)
        fig.add_trace(
            go.Scattergl(
                x=sky_x,
                y=sky_y,
                mode="markers",
                marker={"size": 5, "color": color, "opacity": 0.14},
                customdata=sky_custom,
                meta=["sky", "sample", detector_id],
                hoverinfo="skip",
                name=detector_id,
                legendgroup=detector_id,
                showlegend=showlegend,
            ),
            row=1,
            col=1,
        )
        trace_indices["sky_samples"][detector_id] = sky_trace_index
        poly_x = [point[0] for point in bundle["detector_polygons"][detector_id]["sky_gal"]]
        poly_y = [point[1] for point in bundle["detector_polygons"][detector_id]["sky_gal"]]
        sky_poly_index = len(fig.data)
        fig.add_trace(
            go.Scatter(
                x=poly_x,
                y=poly_y,
                mode="lines",
                line={"color": color, "width": 2},
                hoverinfo="skip",
                legendgroup=detector_id,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        trace_indices["sky_polygons"][detector_id] = sky_poly_index
        sky_picker_index = len(fig.data)
        fig.add_trace(
            go.Scattergl(
                x=sky_x,
                y=sky_y,
                mode="markers",
                marker={"size": 22, "color": color, "opacity": 0.005},
                customdata=sky_custom,
                meta=["sky", "sample", detector_id],
                hoverinfo="skip",
                showlegend=False,
                legendgroup=detector_id,
            ),
            row=1,
            col=1,
        )
        trace_indices["picker"]["sky"][detector_id] = sky_picker_index

        field_x, field_y, field_custom = _sample_arrays(bundle, detector_id, "field")
        fig.add_trace(
            go.Scattergl(
                x=field_x,
                y=field_y,
                mode="markers",
                marker={"size": 5, "color": color, "opacity": 0.14},
                customdata=field_custom,
                meta=["field", "sample", detector_id],
                hoverinfo="skip",
                legendgroup=detector_id,
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        poly_x, poly_y = _polygon_arrays(bundle, detector_id, "field")
        fig.add_trace(
            go.Scatter(
                x=poly_x,
                y=poly_y,
                mode="lines",
                line={"color": color, "width": 2},
                hoverinfo="skip",
                showlegend=False,
                legendgroup=detector_id,
            ),
            row=1,
            col=2,
        )
        field_picker_index = len(fig.data)
        fig.add_trace(
            go.Scattergl(
                x=field_x,
                y=field_y,
                mode="markers",
                marker={"size": 22, "color": color, "opacity": 0.005},
                customdata=field_custom,
                meta=["field", "sample", detector_id],
                hoverinfo="skip",
                showlegend=False,
                legendgroup=detector_id,
            ),
            row=1,
            col=2,
        )
        trace_indices["picker"]["field"][detector_id] = field_picker_index

        focal_x, focal_y, focal_custom = _sample_arrays(bundle, detector_id, "focal")
        fig.add_trace(
            go.Scattergl(
                x=focal_x,
                y=focal_y,
                mode="markers",
                marker={"size": 5, "color": color, "opacity": 0.14},
                customdata=focal_custom,
                meta=["focal", "sample", detector_id],
                hoverinfo="skip",
                showlegend=False,
                legendgroup=detector_id,
            ),
            row=2,
            col=1,
        )
        poly_x, poly_y = _polygon_arrays(bundle, detector_id, "focal")
        fig.add_trace(
            go.Scatter(
                x=poly_x,
                y=poly_y,
                mode="lines",
                line={"color": color, "width": 2},
                hoverinfo="skip",
                showlegend=False,
                legendgroup=detector_id,
            ),
            row=2,
            col=1,
        )
        focal_picker_index = len(fig.data)
        fig.add_trace(
            go.Scattergl(
                x=focal_x,
                y=focal_y,
                mode="markers",
                marker={"size": 22, "color": color, "opacity": 0.005},
                customdata=focal_custom,
                meta=["focal", "sample", detector_id],
                hoverinfo="skip",
                showlegend=False,
                legendgroup=detector_id,
            ),
            row=2,
            col=1,
        )
        trace_indices["picker"]["focal"][detector_id] = focal_picker_index

        local_x, local_y, local_custom = _sample_arrays(bundle, detector_id, "local")
        local_trace_index = len(fig.data)
        fig.add_trace(
            go.Scattergl(
                x=local_x,
                y=local_y,
                mode="markers",
                marker={"size": 5, "color": color, "opacity": 0.18},
                customdata=local_custom,
                meta=["local", "sample", detector_id],
                hoverinfo="skip",
                visible=(detector_id == initial["detector_id"]),
                showlegend=False,
            ),
            row=2,
            col=2,
        )
        trace_indices["local_samples"][detector_id] = local_trace_index
        poly_x, poly_y = _polygon_arrays(bundle, detector_id, "local")
        local_poly_index = len(fig.data)
        fig.add_trace(
            go.Scatter(
                x=poly_x,
                y=poly_y,
                mode="lines",
                line={"color": color, "width": 2.5},
                hoverinfo="skip",
                visible=(detector_id == initial["detector_id"]),
                showlegend=False,
            ),
            row=2,
            col=2,
        )
        trace_indices["local_polygons"][detector_id] = local_poly_index
        local_picker_index = len(fig.data)
        fig.add_trace(
            go.Scattergl(
                x=local_x,
                y=local_y,
                mode="markers",
                marker={"size": 24, "color": color, "opacity": 0.005},
                customdata=local_custom,
                meta=["local", "sample", detector_id],
                hoverinfo="skip",
                visible=(detector_id == initial["detector_id"]),
                showlegend=False,
                legendgroup=detector_id,
            ),
            row=2,
            col=2,
        )
        trace_indices["picker"]["local"][detector_id] = local_picker_index

    selected_marker_style = {
        "mode": "markers",
        "marker": {
            "size": 14,
            "color": "#ffffff",
            "line": {"width": 3, "color": "#18212d"},
            "symbol": "circle-open-dot",
        },
        "hoverinfo": "skip",
        "showlegend": False,
    }

    trace_indices["selected"]["sky"] = len(fig.data)
    fig.add_trace(go.Scatter(x=[initial["sky_x"]], y=[initial["sky_y"]], **selected_marker_style), row=1, col=1)
    trace_indices["selected"]["field"] = len(fig.data)
    fig.add_trace(go.Scatter(x=[initial["field_x"]], y=[initial["field_y"]], **selected_marker_style), row=1, col=2)
    trace_indices["selected"]["focal"] = len(fig.data)
    fig.add_trace(go.Scatter(x=[initial["focal_x"]], y=[initial["focal_y"]], **selected_marker_style), row=2, col=1)
    trace_indices["selected"]["local"] = len(fig.data)
    fig.add_trace(go.Scatter(x=[initial["local_x"]], y=[initial["local_y"]], **selected_marker_style), row=2, col=2)

    fig.update_layout(
        template="plotly_white",
        height=920,
        margin={"l": 24, "r": 24, "t": 64, "b": 24},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.88)",
        font={"family": "Avenir Next, Segoe UI, sans-serif", "size": 13, "color": "#18212d"},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(255,255,255,0.0)",
        },
        hovermode="closest",
    )

    fig.update_annotations(font={"size": 15, "color": "#18212d"})
    fig.update_xaxes(showgrid=True, gridcolor="rgba(24,33,45,0.08)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(24,33,45,0.08)", zeroline=False)

    fig.update_xaxes(title_text="l_deg", row=1, col=1)
    fig.update_yaxes(title_text="b_deg", row=1, col=1)
    fig.update_xaxes(title_text="field_x_deg", row=1, col=2, autorange="reversed")
    fig.update_yaxes(title_text="field_y_deg", row=1, col=2)
    fig.update_xaxes(title_text="X_mm", row=2, col=1, autorange="reversed")
    fig.update_yaxes(title_text="Y_mm", row=2, col=1)
    fig.update_xaxes(title_text="xpix", row=2, col=2)
    fig.update_yaxes(title_text="ypix", row=2, col=2)
    fig.update_layout(
        xaxis4={"range": bundle["local_ranges"][initial["detector_id"]]["x"]},
        yaxis4={"range": bundle["local_ranges"][initial["detector_id"]]["y"]},
    )
    return fig, trace_indices


def render_visualization_html(
    registry_or_data_dir: Registry | str | Path,
    *,
    sample_resolution: int = 41,
) -> str:
    registry = (
        registry_or_data_dir
        if isinstance(registry_or_data_dir, Registry)
        else load_registry(registry_or_data_dir)
    )
    bundle = build_visualization_bundle(registry, sample_resolution=sample_resolution)
    figure, trace_indices = _create_plot(bundle)
    plot_html = figure.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        div_id="et-coordinate-figure",
        config={
            "displaylogo": False,
            "responsive": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
            "scrollZoom": True,
        },
    )
    return (
        HTML_TEMPLATE.replace("{{PLOT_HTML}}", plot_html)
        .replace("{{BUNDLE_JSON}}", json.dumps(bundle))
        .replace("{{TRACE_JSON}}", json.dumps(trace_indices))
        .replace("{{", "{")
        .replace("}}", "}")
    )


def write_visualization_page(
    registry_or_data_dir: Registry | str | Path,
    output_path: str | Path | None = None,
    *,
    sample_resolution: int = 41,
    auto_open: bool = False,
) -> Path:
    registry = (
        registry_or_data_dir
        if isinstance(registry_or_data_dir, Registry)
        else load_registry(registry_or_data_dir)
    )
    destination = (
        Path(output_path)
        if output_path is not None
        else Path(registry.data_dir).resolve().parent / "et_coordinate_explorer.html"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        render_visualization_html(registry, sample_resolution=sample_resolution),
        encoding="utf-8",
    )
    if auto_open:
        webbrowser.open(destination.as_uri())
    return destination
