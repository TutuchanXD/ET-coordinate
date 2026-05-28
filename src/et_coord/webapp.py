from __future__ import annotations

import json
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from plotly.offline import get_plotlyjs

from .focal_field import field_to_local, focal_to_local
from .geometry import equatorial_to_galactic_vector, polygon_contains_point, vector_to_lonlat
from .models import Registry, TransformResult
from .registry import load_registry
from .transform import Transformer
from .visualization import DETECTOR_COLORS


EXPLORER_FIELD_RADIUS_LIMIT_DEG = 17.0
EXPLORER_LOCAL_EXTRAPOLATION_BOUNDS = (-4.0, 5.0)
EXPLORER_SKY_APPROX_LOCAL_BOUNDS = (-0.25, 1.25)
EXPLORER_SKY_APPROX_CANDIDATE_COUNT = 4


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ET Coordinate Explorer</title>
  <style>
    :root {
      --bg: #f5f1e8;
      --panel: rgba(255, 255, 255, 0.88);
      --ink: #18212d;
      --muted: #607082;
      --accent: #0f766e;
      --accent-soft: rgba(15, 118, 110, 0.12);
      --line: rgba(24, 33, 45, 0.09);
      --shadow: 0 20px 45px rgba(24, 33, 45, 0.08);
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      font-family: "Avenir Next", "Segoe UI", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(14, 165, 233, 0.12), transparent 24rem),
        radial-gradient(circle at bottom right, rgba(217, 119, 6, 0.12), transparent 28rem),
        var(--bg);
    }

    .shell {
      width: min(1500px, calc(100vw - 32px));
      margin: 24px auto 40px;
      display: grid;
      grid-template-columns: minmax(280px, 360px) minmax(0, 1fr);
      gap: 20px;
      align-items: start;
    }

    .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 24px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(18px);
    }

    .sidebar {
      padding: 24px;
      position: sticky;
      top: 24px;
    }

    .eyebrow {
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
    }

    h1 {
      margin: 16px 0 10px;
      font-size: clamp(28px, 3vw, 40px);
      line-height: 1.05;
      letter-spacing: -0.03em;
    }

    .lead {
      margin: 0 0 18px;
      color: var(--muted);
      line-height: 1.6;
      font-size: 15px;
    }

    .meta-grid,
    .coords-grid {
      display: grid;
      gap: 12px;
    }

    .meta-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
      margin-top: 18px;
    }

    .meta-card,
    .coord-card {
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 14px 16px;
      background: rgba(255, 255, 255, 0.72);
    }

    .meta-card .label,
    .coord-card .label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 6px;
    }

    .meta-card .value {
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .coords-grid {
      margin-top: 18px;
    }

    .coord-card pre {
      margin: 0;
      font-family: "SFMono-Regular", "Menlo", monospace;
      font-size: 12px;
      line-height: 1.6;
      white-space: pre-wrap;
      word-break: break-word;
    }

    .editor-stack {
      margin-top: 18px;
      display: grid;
      gap: 12px;
    }

    .section-label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .editor-card {
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 14px 16px;
      background: rgba(255, 255, 255, 0.72);
    }

    .editor-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 10px;
    }

    .editor-row {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }

    .input-group {
      display: grid;
      gap: 6px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.03em;
      text-transform: uppercase;
    }

    .coord-input {
      width: 100%;
      border: 1px solid rgba(24, 33, 45, 0.14);
      border-radius: 12px;
      padding: 10px 12px;
      background: rgba(255, 255, 255, 0.92);
      color: var(--ink);
      font-size: 13px;
      font-family: "SFMono-Regular", "Menlo", monospace;
      outline: none;
      transition: border-color 140ms ease, box-shadow 140ms ease;
    }

    .coord-input:focus {
      border-color: rgba(15, 118, 110, 0.46);
      box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.12);
    }

    .mini-button,
    .subtle-button {
      appearance: none;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
      transition: all 140ms ease;
    }

    .mini-button {
      border: 1px solid rgba(15, 118, 110, 0.24);
      background: rgba(15, 118, 110, 0.10);
      color: var(--accent);
      padding: 8px 12px;
    }

    .mini-button:hover,
    .subtle-button:hover {
      transform: translateY(-1px);
    }

    .subtle-button {
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.72);
      color: var(--muted);
      padding: 9px 14px;
    }

    .toolbar-row {
      margin-top: 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }

    .history-note {
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }

    .legend {
      margin-top: 18px;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px 14px;
    }

    .legend-item {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 13px;
      color: var(--muted);
    }

    .swatch {
      width: 12px;
      height: 12px;
      border-radius: 999px;
      flex: none;
    }

    .tips {
      margin-top: 18px;
      padding: 16px;
      border-radius: 18px;
      border: 1px dashed rgba(15, 118, 110, 0.28);
      background: rgba(15, 118, 110, 0.05);
      color: var(--muted);
      font-size: 13px;
      line-height: 1.7;
    }

    .toggle-row {
      display: flex;
      gap: 10px;
      margin-top: 18px;
      margin-bottom: 4px;
    }

    .toggle-button {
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
    }

    .toggle-button.active {
      color: white;
      background: var(--accent);
      border-color: var(--accent);
      box-shadow: 0 10px 20px rgba(15, 118, 110, 0.18);
    }

    .status {
      margin-top: 14px;
      min-height: 42px;
      color: #b45309;
      font-size: 13px;
      line-height: 1.5;
    }

    .stage {
      padding: 12px;
    }

    .plot-frame {
      padding: 10px;
      min-height: 940px;
    }

    #et-coordinate-figure {
      width: 100%;
      height: 920px;
    }

    @media (max-width: 1100px) {
      .shell {
        grid-template-columns: 1fr;
      }

      .sidebar {
        position: static;
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="sidebar card">
      <div class="eyebrow">ET Coordinate Explorer</div>
      <h1>Coordinate spaces, linked together.</h1>
      <p class="lead">
        This dynamic explorer draws lightweight detector outlines in the browser
        and resolves clicked positions on the Python backend in real time.
      </p>
      <section class="meta-grid">
        <div class="meta-card">
          <div class="label">Detector</div>
          <div class="value" id="detector-id">--</div>
        </div>
        <div class="meta-card">
          <div class="label">Status</div>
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
      <section class="editor-stack">
        <div class="section-label">Edit Coordinates</div>
        <div class="editor-card">
          <div class="editor-head">
            <div class="label" id="sky-editor-title">Edit Sky (galactic)</div>
            <button class="mini-button" id="apply-sky" type="button">Apply</button>
          </div>
          <div class="editor-row">
            <label class="input-group">
              <span id="sky-input-x-label">l</span>
              <input class="coord-input" id="sky-input-x" type="number" step="any" />
            </label>
            <label class="input-group">
              <span id="sky-input-y-label">b</span>
              <input class="coord-input" id="sky-input-y" type="number" step="any" />
            </label>
          </div>
        </div>
        <div class="editor-card">
          <div class="editor-head">
            <div class="label">Edit Field</div>
            <button class="mini-button" id="apply-field" type="button">Apply</button>
          </div>
          <div class="editor-row">
            <label class="input-group">
              <span>field x</span>
              <input class="coord-input" id="field-input-x" type="number" step="any" />
            </label>
            <label class="input-group">
              <span>field y</span>
              <input class="coord-input" id="field-input-y" type="number" step="any" />
            </label>
          </div>
        </div>
        <div class="editor-card">
          <div class="editor-head">
            <div class="label" id="pixel-editor-title">Edit Pixel (main_ru)</div>
            <button class="mini-button" id="apply-pixel" type="button">Apply</button>
          </div>
          <div class="editor-row">
            <label class="input-group">
              <span>xpix</span>
              <input class="coord-input" id="pixel-input-x" type="number" step="any" />
            </label>
            <label class="input-group">
              <span>ypix</span>
              <input class="coord-input" id="pixel-input-y" type="number" step="any" />
            </label>
          </div>
        </div>
      </section>
      <div class="toggle-row">
        <button class="toggle-button active" id="sky-galactic" type="button">Sky: Galactic</button>
        <button class="toggle-button" id="sky-equatorial" type="button">Sky: Equatorial</button>
      </div>
      <div class="toolbar-row">
        <button class="subtle-button" id="clear-history" type="button">Clear Saved Points</button>
        <div class="history-note" id="history-count">Saved points: 0</div>
      </div>
      <div class="status" id="status-line"></div>
      <section class="legend" id="legend"></section>
      <section class="tips">
        Click any panel or edit sky, field, or pixel coordinates by hand. The
        backend solves exact transforms in real time, snaps near corners and
        detector centers, and keeps earlier points visible for comparison.
      </section>
    </aside>
    <main class="stage card">
      <div class="plot-frame">
        <div id="et-coordinate-figure"></div>
      </div>
    </main>
  </div>

  <script src="/plotly.min.js"></script>
  <script>
    const ET_BOOTSTRAP = __BOOTSTRAP_JSON__;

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
    const statusLineEl = document.getElementById('status-line');
    const skyEditorTitleEl = document.getElementById('sky-editor-title');
    const skyInputXLabelEl = document.getElementById('sky-input-x-label');
    const skyInputYLabelEl = document.getElementById('sky-input-y-label');
    const skyInputXEl = document.getElementById('sky-input-x');
    const skyInputYEl = document.getElementById('sky-input-y');
    const fieldInputXEl = document.getElementById('field-input-x');
    const fieldInputYEl = document.getElementById('field-input-y');
    const pixelEditorTitleEl = document.getElementById('pixel-editor-title');
    const pixelInputXEl = document.getElementById('pixel-input-x');
    const pixelInputYEl = document.getElementById('pixel-input-y');
    const applySkyButton = document.getElementById('apply-sky');
    const applyFieldButton = document.getElementById('apply-field');
    const applyPixelButton = document.getElementById('apply-pixel');
    const clearHistoryButton = document.getElementById('clear-history');
    const historyCountEl = document.getElementById('history-count');

    const PANEL_META = {
      sky: { xaxis: 'xaxis', yaxis: 'yaxis', reversedX: false, reversedY: false, annotationIndex: 0 },
      field: { xaxis: 'xaxis2', yaxis: 'yaxis2', reversedX: true, reversedY: false, annotationIndex: 1 },
      focal: { xaxis: 'xaxis3', yaxis: 'yaxis3', reversedX: true, reversedY: false, annotationIndex: 2 },
      local: { xaxis: 'xaxis4', yaxis: 'yaxis4', reversedX: false, reversedY: false, annotationIndex: 3 },
    };

    const MAX_SAVED_POINTS = 24;
    let currentSkyFrame = 'galactic';
    let currentSelection = ET_BOOTSTRAP.default_selection;
    let savedSelections = [];
    let snapHighlight = null;
    let pointerDown = null;
    let isSyncingZoom = false;
    const traceIndices = {
      skyPolygons: {},
      history: {},
      snap: {},
      selected: {},
      localPolygon: null,
    };

    Object.entries(ET_BOOTSTRAP.detector_colors).forEach(([detectorId, color]) => {
      const item = document.createElement('div');
      item.className = 'legend-item';
      item.innerHTML = `<span class="swatch" style="background:${color}"></span>${detectorId}`;
      legend.appendChild(item);
    });

    function formatPair(label1, value1, label2, value2, digits = 6) {
      return `${label1}=${Number(value1).toFixed(digits)}\\n${label2}=${Number(value2).toFixed(digits)}`;
    }

    function polygonXY(points) {
      return {
        x: points.map((point) => point[0]),
        y: points.map((point) => point[1]),
      };
    }

    function cloneSelection(selection) {
      return { ...selection };
    }

    function isOkSelection(selection) {
      return Boolean(selection) && selection.status === 'ok';
    }

    function detectorColor(detectorId) {
      return ET_BOOTSTRAP.detector_colors[detectorId] || '#18212d';
    }

    function currentSkyPolygon(detectorId) {
      return currentSkyFrame === 'galactic'
        ? ET_BOOTSTRAP.detector_polygons[detectorId].sky_gal
        : ET_BOOTSTRAP.detector_polygons[detectorId].sky_eq;
    }

    function skyCoords(selection) {
      return currentSkyFrame === 'galactic'
        ? [selection.l_deg, selection.b_deg]
        : [selection.ra_deg, selection.dec_deg];
    }

    function localPanelTitle(detectorId) {
      return `Local (${detectorId}, pixel)`;
    }

    function selectedMarkerStyle(selection) {
      return {
        size: 21,
        color: detectorColor(selection.detector_id),
        symbol: 'circle-open-dot',
        line: { width: 2.2, color: selection.is_approximate ? '#b45309' : '#18212d' },
        opacity: 1.0,
      };
    }

    function historyMarkerStyle(colors) {
      return {
        size: 12,
        color: colors,
        symbol: 'circle-open-dot',
        opacity: 0.58,
        line: { width: 0.8, color: colors },
      };
    }

    function snapMarkerStyle(selection) {
      const snapColor = selection.special_kind === 'center' ? '#0f766e' : '#d97706';
      return {
        size: selection.special_kind === 'center' ? 30 : 28,
        color: snapColor,
        symbol: selection.special_kind === 'center' ? 'cross-open' : 'diamond-open',
        line: { width: 2.6, color: snapColor },
        opacity: 0.92,
      };
    }

    function sameSelection(left, right) {
      if (!isOkSelection(left) || !isOkSelection(right) || left.detector_id !== right.detector_id) {
        return false;
      }
      return Math.hypot(Number(left.x_mm) - Number(right.x_mm), Number(left.y_mm) - Number(right.y_mm)) < 1e-9;
    }

    function selectionCoords(selection, panelName, localDetectorId = currentSelection.detector_id) {
      if (!isOkSelection(selection)) {
        return null;
      }
      if (panelName === 'sky') {
        return skyCoords(selection);
      }
      if (panelName === 'field') {
        return [selection.field_x_deg, selection.field_y_deg];
      }
      if (panelName === 'focal') {
        return [selection.x_mm, selection.y_mm];
      }
      if (panelName === 'local') {
        if (!localDetectorId || selection.detector_id !== localDetectorId) {
          return null;
        }
        return [selection.xpix, selection.ypix];
      }
      return null;
    }

    function nearestSpecialPoint(selection, panelName) {
      if (!isOkSelection(selection)) {
        return null;
      }
      const sourceCoords = selectionCoords(selection, panelName, selection.detector_id);
      if (!sourceCoords) {
        return null;
      }
      const candidates = ET_BOOTSTRAP.special_points[selection.detector_id] || [];
      const threshold = panelName === 'local'
        ? ET_BOOTSTRAP.local_snap_thresholds[selection.detector_id]
        : ET_BOOTSTRAP.snap_thresholds[panelName];
      if (!Number.isFinite(threshold)) {
        return null;
      }

      let bestCandidate = null;
      let bestDistance = Infinity;
      candidates.forEach((candidate) => {
        const candidateCoords = selectionCoords(candidate, panelName, selection.detector_id);
        if (!candidateCoords) {
          return;
        }
        const distance = Math.hypot(
          sourceCoords[0] - candidateCoords[0],
          sourceCoords[1] - candidateCoords[1],
        );
        if (distance < bestDistance) {
          bestDistance = distance;
          bestCandidate = candidate;
        }
      });

      return bestDistance <= threshold ? bestCandidate : null;
    }

    function snapSelection(selection, panelName) {
      if (selection.is_approximate) {
        return { ...selection, snapped: false, special_label: null, special_kind: null };
      }
      const specialPoint = nearestSpecialPoint(selection, panelName);
      if (!specialPoint) {
        return { ...selection, snapped: false, special_label: null, special_kind: null };
      }
      return {
        ...specialPoint,
        snapped: true,
        is_approximate: selection.is_approximate,
        approximate_reason: selection.approximate_reason,
      };
    }

    function updateHistoryCount() {
      historyCountEl.textContent = `Saved points: ${savedSelections.length}`;
    }

    function currentSkyEditorLabels() {
      return currentSkyFrame === 'galactic'
        ? { title: 'Edit Sky (galactic)', x: 'l', y: 'b' }
        : { title: 'Edit Sky (equatorial)', x: 'RA', y: 'Dec' };
    }

    function syncEditorLabels() {
      const labels = currentSkyEditorLabels();
      skyEditorTitleEl.textContent = labels.title;
      skyInputXLabelEl.textContent = labels.x;
      skyInputYLabelEl.textContent = labels.y;
      pixelEditorTitleEl.textContent = `Edit Pixel (${currentSelection.detector_id})`;
    }

    function fillInput(element, value, digits) {
      element.value = Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : '';
    }

    function updateEditorInputs(selection) {
      syncEditorLabels();
      if (!isOkSelection(selection)) {
        return;
      }
      if (currentSkyFrame === 'galactic') {
        fillInput(skyInputXEl, selection.l_deg, 6);
        fillInput(skyInputYEl, selection.b_deg, 6);
      } else {
        fillInput(skyInputXEl, selection.ra_deg, 6);
        fillInput(skyInputYEl, selection.dec_deg, 6);
      }
      fillInput(fieldInputXEl, selection.field_x_deg, 6);
      fillInput(fieldInputYEl, selection.field_y_deg, 6);
      fillInput(pixelInputXEl, selection.xpix, 2);
      fillInput(pixelInputYEl, selection.ypix, 2);
    }

    function renderStatusMessage(selection) {
      const parts = [];
      if (selection.is_approximate) {
        parts.push(`Approximate sky extrapolation via nearest detector ${selection.detector_id}.`);
      }
      if (selection.snapped) {
        parts.push(`Snapped to ${selection.special_label} of ${selection.detector_id}.`);
      } else if (selection.inside_detector === false) {
        parts.push(`Outside detector footprint; local panel shows nearest detector ${selection.detector_id}.`);
      } else if (!selection.is_approximate) {
        parts.push(`Resolved on ${selection.detector_id}.`);
      }
      if (Number.isFinite(Number(selection.field_radius_deg))) {
        parts.push(`Field radius ${Number(selection.field_radius_deg).toFixed(3)} deg.`);
      }
      parts.push(`Local panel follows ${selection.detector_id}.`);
      parts.push(`Saved points: ${savedSelections.length}.`);
      statusLineEl.textContent = parts.join(' ');
    }

    function renderSelection(selection) {
      detectorIdEl.textContent = selection.detector_id;
      if (selection.is_approximate && selection.snapped) {
        pointKindEl.textContent = `approximate · snapped · ${selection.special_label}`;
      } else if (selection.is_approximate) {
        pointKindEl.textContent = selection.inside_detector === false
          ? 'approximate · outside footprint'
          : 'approximate';
      } else if (selection.snapped) {
        pointKindEl.textContent = `snapped · ${selection.special_label}`;
      } else {
        pointKindEl.textContent = selection.inside_detector === false ? 'resolved · outside footprint' : 'resolved';
      }
      localUvEl.textContent = `u=${selection.u.toFixed(4)}, v=${selection.v.toFixed(4)}`;
      pixelCoordsEl.textContent = `x=${selection.xpix.toFixed(2)}, y=${selection.ypix.toFixed(2)}`;
      skyCoordsEl.textContent =
        formatPair('l', selection.l_deg, 'b', selection.b_deg) +
        `\\nRA=${selection.ra_deg.toFixed(6)}\\nDec=${selection.dec_deg.toFixed(6)}`;
      fieldCoordsEl.textContent = formatPair('fx', selection.field_x_deg, 'fy', selection.field_y_deg);
      focalCoordsEl.textContent = formatPair('X', selection.x_mm, 'Y', selection.y_mm);
      updateHistoryCount();
      renderStatusMessage(selection);
    }

    function showErrorMessage(message) {
      updateHistoryCount();
      statusLineEl.textContent = message;
    }

    function currentDefaultRanges() {
      return {
        sky: currentSkyFrame === 'galactic' ? ET_BOOTSTRAP.default_ranges.sky_gal : ET_BOOTSTRAP.default_ranges.sky_eq,
        field: ET_BOOTSTRAP.default_ranges.field,
        focal: ET_BOOTSTRAP.default_ranges.focal,
        local: localRangeForSelection(currentSelection),
      };
    }

    function localRangeForSelection(selection) {
      const base = ET_BOOTSTRAP.local_ranges[selection.detector_id];
      let xMin = base.x[0];
      let xMax = base.x[1];
      let yMin = base.y[0];
      let yMax = base.y[1];
      const detectorSelections = [selection, ...savedSelections.filter((item) => item.detector_id === selection.detector_id)];
      detectorSelections.forEach((item) => {
        if (!isOkSelection(item)) {
          return;
        }
        xMin = Math.min(xMin, Number(item.xpix));
        xMax = Math.max(xMax, Number(item.xpix));
        yMin = Math.min(yMin, Number(item.ypix));
        yMax = Math.max(yMax, Number(item.ypix));
      });
      const baseSpanX = Math.abs(base.x[1] - base.x[0]);
      const baseSpanY = Math.abs(base.y[1] - base.y[0]);
      const xPad = Math.max(0.08 * Math.max(baseSpanX, xMax - xMin), 12.0);
      const yPad = Math.max(0.08 * Math.max(baseSpanY, yMax - yMin), 12.0);
      return {
        x: [xMin - xPad, xMax + xPad],
        y: [yMin - yPad, yMax + yPad],
      };
    }

    function orderedRange(center, span, descending) {
      return descending
        ? [center + span / 2.0, center - span / 2.0]
        : [center - span / 2.0, center + span / 2.0];
    }

    function normalizeRanges(panelName, ranges) {
      const meta = PANEL_META[panelName];
      const xAxis = figure._fullLayout?.[meta.xaxis];
      const yAxis = figure._fullLayout?.[meta.yaxis];
      const xValues = ranges.x;
      const yValues = ranges.y;
      const xCenter = (Math.min(...xValues) + Math.max(...xValues)) / 2.0;
      const yCenter = (Math.min(...yValues) + Math.max(...yValues)) / 2.0;
      const xSpan = Math.max(Math.abs(xValues[1] - xValues[0]), 1e-9);
      const ySpan = Math.max(Math.abs(yValues[1] - yValues[0]), 1e-9);
      if (!xAxis || !yAxis || !xAxis._length || !yAxis._length) {
        return {
          x: orderedRange(xCenter, xSpan, meta.reversedX),
          y: orderedRange(yCenter, ySpan, meta.reversedY),
        };
      }
      const unitsPerPixel = Math.max(xSpan / xAxis._length, ySpan / yAxis._length);
      return {
        x: orderedRange(xCenter, unitsPerPixel * xAxis._length, meta.reversedX),
        y: orderedRange(yCenter, unitsPerPixel * yAxis._length, meta.reversedY),
      };
    }

    async function applyRanges(rangeMap) {
      const relayout = {};
      Object.entries(rangeMap).forEach(([panelName, ranges]) => {
        if (!ranges) {
          return;
        }
        const normalized = normalizeRanges(panelName, ranges);
        const meta = PANEL_META[panelName];
        relayout[`${meta.xaxis}.range`] = normalized.x;
        relayout[`${meta.yaxis}.range`] = normalized.y;
      });
      if (Object.keys(relayout).length === 0) {
        return;
      }
      isSyncingZoom = true;
      try {
        await Plotly.relayout(figure, relayout);
      } finally {
        isSyncingZoom = false;
      }
    }

    function panelLayout() {
      return {
        template: 'plotly_white',
        height: 980,
        margin: { l: 58, r: 36, t: 88, b: 58 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(255,255,255,0.88)',
        font: { family: 'Avenir Next, Segoe UI, sans-serif', size: 13, color: '#18212d' },
        showlegend: false,
        hovermode: false,
        dragmode: 'zoom',
        uirevision: 'et-coordinate-explorer',
        annotations: [
          { text: currentSkyFrame === 'galactic' ? 'Sky (galactic l / b)' : 'Sky (equatorial RA / Dec)', x: 0.25, y: 1.02, xref: 'paper', yref: 'paper', showarrow: false, font: { size: 13, color: '#18212d' } },
          { text: 'Field (deg, +X left)', x: 0.77, y: 1.02, xref: 'paper', yref: 'paper', showarrow: false, font: { size: 13, color: '#18212d' } },
          { text: 'Focal (mm, +X left)', x: 0.25, y: 0.44, xref: 'paper', yref: 'paper', showarrow: false, font: { size: 13, color: '#18212d' } },
          { text: localPanelTitle(currentSelection.detector_id), x: 0.77, y: 0.44, xref: 'paper', yref: 'paper', showarrow: false, font: { size: 13, color: '#18212d' } },
        ],
        xaxis: { domain: [0.03, 0.47], anchor: 'y', title: { text: currentSkyFrame === 'galactic' ? 'l' : 'RA', standoff: 10 }, automargin: true, showgrid: true, gridcolor: 'rgba(24,33,45,0.08)', zeroline: false },
        yaxis: { domain: [0.61, 0.95], anchor: 'x', title: { text: currentSkyFrame === 'galactic' ? 'b' : 'Dec', standoff: 10 }, automargin: true, showgrid: true, gridcolor: 'rgba(24,33,45,0.08)', zeroline: false },
        xaxis2: { domain: [0.55, 0.99], anchor: 'y2', title: { text: 'field x', standoff: 10 }, automargin: true, autorange: 'reversed', showgrid: true, gridcolor: 'rgba(24,33,45,0.08)', zeroline: false },
        yaxis2: { domain: [0.61, 0.95], anchor: 'x2', title: { text: 'field y', standoff: 10 }, automargin: true, showgrid: true, gridcolor: 'rgba(24,33,45,0.08)', zeroline: false },
        xaxis3: { domain: [0.03, 0.47], anchor: 'y3', title: { text: 'X', standoff: 10 }, automargin: true, autorange: 'reversed', showgrid: true, gridcolor: 'rgba(24,33,45,0.08)', zeroline: false },
        yaxis3: { domain: [0.05, 0.39], anchor: 'x3', title: { text: 'Y', standoff: 10 }, automargin: true, showgrid: true, gridcolor: 'rgba(24,33,45,0.08)', zeroline: false },
        xaxis4: { domain: [0.55, 0.99], anchor: 'y4', title: { text: 'xpix', standoff: 10 }, automargin: true, showgrid: true, gridcolor: 'rgba(24,33,45,0.08)', zeroline: false },
        yaxis4: { domain: [0.05, 0.39], anchor: 'x4', title: { text: 'ypix', standoff: 10 }, automargin: true, showgrid: true, gridcolor: 'rgba(24,33,45,0.08)', zeroline: false },
      };
    }

    function buildTraces() {
      const traces = [];
      ET_BOOTSTRAP.detector_order.forEach((detectorId) => {
        const color = ET_BOOTSTRAP.detector_colors[detectorId];
        const sky = polygonXY(currentSkyPolygon(detectorId));
        traceIndices.skyPolygons[detectorId] = traces.length;
        traces.push({
          type: 'scatter',
          mode: 'lines',
          x: sky.x,
          y: sky.y,
          xaxis: 'x',
          yaxis: 'y',
          line: { color, width: 2 },
          hoverinfo: 'skip',
        });

        const field = polygonXY(ET_BOOTSTRAP.detector_polygons[detectorId].field);
        traces.push({
          type: 'scatter',
          mode: 'lines',
          x: field.x,
          y: field.y,
          xaxis: 'x2',
          yaxis: 'y2',
          line: { color, width: 2 },
          hoverinfo: 'skip',
        });

        const focal = polygonXY(ET_BOOTSTRAP.detector_polygons[detectorId].focal);
        traces.push({
          type: 'scatter',
          mode: 'lines',
          x: focal.x,
          y: focal.y,
          xaxis: 'x3',
          yaxis: 'y3',
          line: { color, width: 2 },
          hoverinfo: 'skip',
        });
      });

      const local = polygonXY(ET_BOOTSTRAP.detector_polygons[currentSelection.detector_id].local);
      traceIndices.localPolygon = traces.length;
      traces.push({
        type: 'scatter',
        mode: 'lines',
        x: local.x,
        y: local.y,
        xaxis: 'x4',
        yaxis: 'y4',
        line: { color: ET_BOOTSTRAP.detector_colors[currentSelection.detector_id], width: 2.5 },
        hoverinfo: 'skip',
      });

      const historyMarker = {
        type: 'scatter',
        mode: 'markers',
        marker: historyMarkerStyle([]),
        hoverinfo: 'skip',
      };
      traceIndices.history.sky = traces.length;
      traces.push({ ...historyMarker, x: [], y: [], xaxis: 'x', yaxis: 'y' });
      traceIndices.history.field = traces.length;
      traces.push({ ...historyMarker, x: [], y: [], xaxis: 'x2', yaxis: 'y2' });
      traceIndices.history.focal = traces.length;
      traces.push({ ...historyMarker, x: [], y: [], xaxis: 'x3', yaxis: 'y3' });
      traceIndices.history.local = traces.length;
      traces.push({ ...historyMarker, x: [], y: [], xaxis: 'x4', yaxis: 'y4' });

      const snapMarker = {
        type: 'scatter',
        mode: 'markers',
        marker: snapMarkerStyle({ special_kind: 'corner' }),
        hoverinfo: 'skip',
      };
      traceIndices.snap.sky = traces.length;
      traces.push({ ...snapMarker, x: [], y: [], xaxis: 'x', yaxis: 'y' });
      traceIndices.snap.field = traces.length;
      traces.push({ ...snapMarker, x: [], y: [], xaxis: 'x2', yaxis: 'y2' });
      traceIndices.snap.focal = traces.length;
      traces.push({ ...snapMarker, x: [], y: [], xaxis: 'x3', yaxis: 'y3' });
      traceIndices.snap.local = traces.length;
      traces.push({ ...snapMarker, x: [], y: [], xaxis: 'x4', yaxis: 'y4' });

      const [skyX, skyY] = skyCoords(currentSelection);
      const selectedMarker = {
        type: 'scatter',
        mode: 'markers',
        marker: selectedMarkerStyle(currentSelection),
        hoverinfo: 'skip',
      };
      traceIndices.selected.sky = traces.length;
      traces.push({ ...selectedMarker, x: [skyX], y: [skyY], xaxis: 'x', yaxis: 'y' });
      traceIndices.selected.field = traces.length;
      traces.push({ ...selectedMarker, x: [currentSelection.field_x_deg], y: [currentSelection.field_y_deg], xaxis: 'x2', yaxis: 'y2' });
      traceIndices.selected.focal = traces.length;
      traces.push({ ...selectedMarker, x: [currentSelection.x_mm], y: [currentSelection.y_mm], xaxis: 'x3', yaxis: 'y3' });
      traceIndices.selected.local = traces.length;
      traces.push({ ...selectedMarker, x: [currentSelection.xpix], y: [currentSelection.ypix], xaxis: 'x4', yaxis: 'y4' });

      return traces;
    }

    function updateHistoryMarkers() {
      ['sky', 'field', 'focal', 'local'].forEach((panelName) => {
        const x = [];
        const y = [];
        const colors = [];
        savedSelections.forEach((selection) => {
          const coords = selectionCoords(selection, panelName, currentSelection.detector_id);
          if (!coords) {
            return;
          }
          x.push(coords[0]);
          y.push(coords[1]);
          colors.push(detectorColor(selection.detector_id));
        });
        Plotly.restyle(figure, {
          x: [x],
          y: [y],
          marker: [historyMarkerStyle(colors)],
        }, [traceIndices.history[panelName]]);
      });
      updateHistoryCount();
    }

    function updateSnapMarkers() {
      ['sky', 'field', 'focal', 'local'].forEach((panelName) => {
        const coords = snapHighlight ? selectionCoords(snapHighlight, panelName, currentSelection.detector_id) : null;
        if (!coords) {
          Plotly.restyle(figure, {
            x: [[]],
            y: [[]],
          }, [traceIndices.snap[panelName]]);
          return;
        }
        Plotly.restyle(figure, {
          x: [[coords[0]]],
          y: [[coords[1]]],
          marker: [snapMarkerStyle(snapHighlight)],
        }, [traceIndices.snap[panelName]]);
      });
    }

    function updateMarkers(selection) {
      if (!isOkSelection(selection)) {
        return;
      }
      const [skyX, skyY] = skyCoords(selection);
      const marker = selectedMarkerStyle(selection);
      Plotly.restyle(figure, { x: [[skyX]], y: [[skyY]], marker: [marker] }, [traceIndices.selected.sky]);
      Plotly.restyle(figure, { x: [[selection.field_x_deg]], y: [[selection.field_y_deg]], marker: [marker] }, [traceIndices.selected.field]);
      Plotly.restyle(figure, { x: [[selection.x_mm]], y: [[selection.y_mm]], marker: [marker] }, [traceIndices.selected.focal]);
      Plotly.restyle(figure, { x: [[selection.xpix]], y: [[selection.ypix]], marker: [marker] }, [traceIndices.selected.local]);
    }

    async function updateLocalPanel(selection, previousDetectorId = null) {
      if (!isOkSelection(selection)) {
        return;
      }
      const detectorChanged = previousDetectorId !== selection.detector_id;
      const polygon = polygonXY(ET_BOOTSTRAP.detector_polygons[selection.detector_id].local);
      Plotly.restyle(figure, {
        x: [polygon.x],
        y: [polygon.y],
        line: [{ color: ET_BOOTSTRAP.detector_colors[selection.detector_id], width: 2.5 }],
      }, [traceIndices.localPolygon]);
      isSyncingZoom = true;
      try {
        await Plotly.relayout(figure, {
          'annotations[3].text': localPanelTitle(selection.detector_id),
        });
      } finally {
        isSyncingZoom = false;
      }
      if (detectorChanged || selection.inside_detector === false) {
        await applyRanges({ local: localRangeForSelection(selection) });
      }
    }

    async function switchSkyFrame(frame) {
      currentSkyFrame = frame;
      galacticButton.classList.toggle('active', frame === 'galactic');
      equatorialButton.classList.toggle('active', frame === 'equatorial');

      const traceIds = [];
      const xs = [];
      const ys = [];
      Object.entries(traceIndices.skyPolygons).forEach(([detectorId, traceIndex]) => {
        const polygon = polygonXY(currentSkyPolygon(detectorId));
        traceIds.push(traceIndex);
        xs.push(polygon.x);
        ys.push(polygon.y);
      });
      Plotly.restyle(figure, { x: xs, y: ys }, traceIds);
      isSyncingZoom = true;
      try {
        await Plotly.relayout(figure, {
          'xaxis.title.text': frame === 'galactic' ? 'l' : 'RA',
          'yaxis.title.text': frame === 'galactic' ? 'b' : 'Dec',
          'annotations[0].text': frame === 'galactic' ? 'Sky (galactic l / b)' : 'Sky (equatorial RA / Dec)',
        });
      } finally {
        isSyncingZoom = false;
      }
      updateMarkers(currentSelection);
      updateHistoryMarkers();
      updateSnapMarkers();
      renderSelection(currentSelection);
      updateEditorInputs(currentSelection);
      await applyRanges({ sky: currentDefaultRanges().sky });
    }

    function axisValueFromPixel(axis, pixel, orientation) {
      const range = axis.range.slice();
      if (orientation === 'x') {
        const ratio = pixel / axis._length;
        return range[0] + ratio * (range[1] - range[0]);
      }
      const ratio = pixel / axis._length;
      return range[1] + ratio * (range[0] - range[1]);
    }

    function panelClickPayload(event) {
      const rect = figure.getBoundingClientRect();
      const xPx = event.clientX - rect.left;
      const yPx = event.clientY - rect.top;
      const fullLayout = figure._fullLayout;
      const panels = [
        { panel: 'sky', xaxis: fullLayout.xaxis, yaxis: fullLayout.yaxis },
        { panel: 'field', xaxis: fullLayout.xaxis2, yaxis: fullLayout.yaxis2 },
        { panel: 'focal', xaxis: fullLayout.xaxis3, yaxis: fullLayout.yaxis3 },
        { panel: 'local', xaxis: fullLayout.xaxis4, yaxis: fullLayout.yaxis4 },
      ];
      for (const panelSpec of panels) {
        const left = panelSpec.xaxis._offset;
        const top = panelSpec.yaxis._offset;
        const width = panelSpec.xaxis._length;
        const height = panelSpec.yaxis._length;
        if (xPx < left || xPx > left + width || yPx < top || yPx > top + height) {
          continue;
        }
        return {
          panel: panelSpec.panel,
          x: axisValueFromPixel(panelSpec.xaxis, xPx - left, 'x'),
          y: axisValueFromPixel(panelSpec.yaxis, yPx - top, 'y'),
        };
      }
      return null;
    }

    async function requestSelection(payload) {
      const params = new URLSearchParams({
        panel: payload.panel,
        x: String(payload.x),
        y: String(payload.y),
        sky_frame: currentSkyFrame,
        detector_id: currentSelection.detector_id || '',
      });
      const response = await fetch(`/api/resolve?${params.toString()}`);
      return response.json();
    }

    function rememberSelection(selection) {
      if (!isOkSelection(selection)) {
        return;
      }
      if (savedSelections.some((existing) => sameSelection(existing, selection))) {
        return;
      }
      savedSelections = [...savedSelections, cloneSelection(selection)].slice(-MAX_SAVED_POINTS);
    }

    async function adoptSelection(selection, sourcePanel, { remember = true } = {}) {
      if (!isOkSelection(selection)) {
        showErrorMessage(selection.message || 'Outside ET field of view.');
        return;
      }
      const resolvedSelection = snapSelection(selection, sourcePanel);
      if (remember && isOkSelection(currentSelection) && !sameSelection(currentSelection, resolvedSelection)) {
        rememberSelection(currentSelection);
      }
      const previousDetectorId = currentSelection.detector_id;
      currentSelection = resolvedSelection;
      snapHighlight = currentSelection.snapped ? currentSelection : null;
      renderSelection(currentSelection);
      updateEditorInputs(currentSelection);
      updateMarkers(currentSelection);
      await updateLocalPanel(currentSelection, previousDetectorId);
      updateHistoryMarkers();
      updateSnapMarkers();
    }

    async function resolveAndAdopt(payload, options = {}) {
      const selection = await requestSelection(payload);
      await adoptSelection(selection, payload.panel, options);
    }

    function sourcePanelFromRelayout(relayoutData) {
      const keys = Object.keys(relayoutData);
      if (keys.some((key) => key.startsWith('xaxis4.') || key.startsWith('yaxis4.'))) {
        return 'local';
      }
      if (keys.some((key) => key.startsWith('xaxis3.') || key.startsWith('yaxis3.'))) {
        return 'focal';
      }
      if (keys.some((key) => key.startsWith('xaxis2.') || key.startsWith('yaxis2.'))) {
        return 'field';
      }
      if (keys.some((key) => key.startsWith('xaxis.') || key.startsWith('yaxis.'))) {
        return 'sky';
      }
      return null;
    }

    function extractRange(relayoutData, axisName, fallbackRange) {
      if (Array.isArray(relayoutData[`${axisName}.range`])) {
        return relayoutData[`${axisName}.range`].map(Number);
      }
      if (`${axisName}.range[0]` in relayoutData && `${axisName}.range[1]` in relayoutData) {
        return [
          Number(relayoutData[`${axisName}.range[0]`]),
          Number(relayoutData[`${axisName}.range[1]`]),
        ];
      }
      return fallbackRange.slice();
    }

    async function syncRegionFromPanel(panelName, xRange, yRange) {
      const params = new URLSearchParams({
        panel: panelName,
        x0: String(xRange[0]),
        x1: String(xRange[1]),
        y0: String(yRange[0]),
        y1: String(yRange[1]),
        sky_frame: currentSkyFrame,
        detector_id: currentSelection.detector_id || '',
      });
      const response = await fetch(`/api/map_region?${params.toString()}`);
      const payload = await response.json();
      if (payload.status !== 'ok') {
        return;
      }
      await applyRanges(payload.ranges);
    }

    function bindInteractions() {
      figure.addEventListener('pointerdown', (event) => {
        pointerDown = { x: event.clientX, y: event.clientY };
      });
      figure.addEventListener('click', async (event) => {
        if (event.target.closest('.modebar')) {
          return;
        }
        if (pointerDown) {
          const travel = Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y);
          pointerDown = null;
          if (travel > 4.0) {
            return;
          }
        }
        const payload = panelClickPayload(event);
        if (!payload) {
          return;
        }
        await resolveAndAdopt(payload);
      });
      figure.on('plotly_relayout', async (relayoutData) => {
        if (isSyncingZoom) {
          return;
        }
        const sourcePanel = sourcePanelFromRelayout(relayoutData);
        if (!sourcePanel) {
          return;
        }
        if (Object.keys(relayoutData).some((key) => key.endsWith('.autorange')) || 'autosize' in relayoutData) {
          await applyRanges(currentDefaultRanges());
          return;
        }
        const meta = PANEL_META[sourcePanel];
        const fullLayout = figure._fullLayout;
        const xRange = extractRange(relayoutData, meta.xaxis, fullLayout[meta.xaxis].range);
        const yRange = extractRange(relayoutData, meta.yaxis, fullLayout[meta.yaxis].range);
        await syncRegionFromPanel(sourcePanel, xRange, yRange);
      });
      galacticButton.addEventListener('click', () => switchSkyFrame('galactic'));
      equatorialButton.addEventListener('click', () => switchSkyFrame('equatorial'));

      applySkyButton.addEventListener('click', async () => {
        const x = Number(skyInputXEl.value);
        const y = Number(skyInputYEl.value);
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
          showErrorMessage('Sky inputs must be finite numbers.');
          return;
        }
        await resolveAndAdopt({ panel: 'sky', x, y });
      });

      applyFieldButton.addEventListener('click', async () => {
        const x = Number(fieldInputXEl.value);
        const y = Number(fieldInputYEl.value);
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
          showErrorMessage('Field inputs must be finite numbers.');
          return;
        }
        await resolveAndAdopt({ panel: 'field', x, y });
      });

      applyPixelButton.addEventListener('click', async () => {
        const x = Number(pixelInputXEl.value);
        const y = Number(pixelInputYEl.value);
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
          showErrorMessage('Pixel inputs must be finite numbers.');
          return;
        }
        await resolveAndAdopt({ panel: 'local', x, y });
      });

      [skyInputXEl, skyInputYEl].forEach((element) => {
        element.addEventListener('keydown', async (event) => {
          if (event.key !== 'Enter') {
            return;
          }
          event.preventDefault();
          applySkyButton.click();
        });
      });

      [fieldInputXEl, fieldInputYEl].forEach((element) => {
        element.addEventListener('keydown', async (event) => {
          if (event.key !== 'Enter') {
            return;
          }
          event.preventDefault();
          applyFieldButton.click();
        });
      });

      [pixelInputXEl, pixelInputYEl].forEach((element) => {
        element.addEventListener('keydown', async (event) => {
          if (event.key !== 'Enter') {
            return;
          }
          event.preventDefault();
          applyPixelButton.click();
        });
      });

      clearHistoryButton.addEventListener('click', () => {
        savedSelections = [];
        updateHistoryMarkers();
        renderSelection(currentSelection);
      });
    }

    async function initializeExplorer() {
      const traces = buildTraces();
      const layout = panelLayout();
      await Plotly.newPlot(figure, traces, layout, {
        displaylogo: false,
        responsive: true,
        scrollZoom: true,
        modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
      });
      renderSelection(currentSelection);
      updateEditorInputs(currentSelection);
      updateHistoryMarkers();
      updateSnapMarkers();
      await applyRanges(currentDefaultRanges());
      bindInteractions();
    }

    initializeExplorer();
  </script>
</body>
</html>
"""


def _closed_polygon(points: np.ndarray) -> list[list[float]]:
    polygon = np.round(np.asarray(points, dtype=float), 6)
    return np.vstack([polygon, polygon[0]]).tolist()


def _padded_range(points_xy: np.ndarray, *, padding: float = 0.08) -> dict[str, list[float]]:
    points = np.asarray(points_xy, dtype=float)
    x_min = float(np.min(points[:, 0]))
    x_max = float(np.max(points[:, 0]))
    y_min = float(np.min(points[:, 1]))
    y_max = float(np.max(points[:, 1]))
    x_pad = max((x_max - x_min) * padding, 1e-6)
    y_pad = max((y_max - y_min) * padding, 1e-6)
    return {
        "x": [round(x_min - x_pad, 6), round(x_max + x_pad, 6)],
        "y": [round(y_min - y_pad, 6), round(y_max + y_pad, 6)],
    }


def _point_to_segment_distance(point_xy: tuple[float, float], start_xy: np.ndarray, stop_xy: np.ndarray) -> float:
    point = np.asarray(point_xy, dtype=float)
    start = np.asarray(start_xy, dtype=float)
    stop = np.asarray(stop_xy, dtype=float)
    segment = stop - start
    length_sq = float(np.dot(segment, segment))
    if length_sq <= 0.0:
        return float(np.linalg.norm(point - start))
    projection = float(np.clip(np.dot(point - start, segment) / length_sq, 0.0, 1.0))
    closest = start + projection * segment
    return float(np.linalg.norm(point - closest))


def _distance_to_polygon(point_xy: tuple[float, float], polygon_xy: np.ndarray) -> float:
    polygon = np.asarray(polygon_xy, dtype=float)
    if polygon_contains_point(point_xy, polygon):
        return 0.0
    if np.allclose(polygon[0], polygon[-1]):
        polygon = polygon[:-1]
    distances = [
        _point_to_segment_distance(point_xy, polygon[index], polygon[(index + 1) % len(polygon)])
        for index in range(len(polygon))
    ]
    return float(min(distances))


def _inside_detector_local(u: float | None, v: float | None, *, tolerance: float = 1e-9) -> bool | None:
    if u is None or v is None:
        return None
    return (-tolerance <= u <= 1.0 + tolerance) and (-tolerance <= v <= 1.0 + tolerance)


def _default_detector_id(registry: Registry, *, preferred: str = "main_ru") -> str:
    detector = registry.detectors.get(preferred)
    if detector is not None and detector.sky_patch is not None:
        return preferred

    for detector_id, detector in registry.detectors.items():
        if detector.sky_patch is not None:
            return detector_id

    raise ValueError("Registry does not contain any detector with an attached sky patch.")


def _serialize_result(result: TransformResult, *, message: str | None = None) -> dict[str, object]:
    field_radius_deg = None
    if result.field_x_deg is not None and result.field_y_deg is not None:
        field_radius_deg = float(np.hypot(result.field_x_deg, result.field_y_deg))
    return {
        "status": result.status,
        "message": message,
        "detector_id": result.detector_id,
        "u": result.u,
        "v": result.v,
        "xpix": result.xpix,
        "ypix": result.ypix,
        "x_mm": result.x_mm,
        "y_mm": result.y_mm,
        "field_x_deg": result.field_x_deg,
        "field_y_deg": result.field_y_deg,
        "l_deg": result.l_deg,
        "b_deg": result.b_deg,
        "ra_deg": result.ra_deg,
        "dec_deg": result.dec_deg,
        "residual_arcsec": result.residual_arcsec,
        "inside_detector": _inside_detector_local(result.u, result.v),
        "field_radius_deg": field_radius_deg,
        "is_approximate": False,
        "approximate_reason": None,
    }


class CoordinateExplorerApp:
    def __init__(self, registry_or_data_dir: Registry | str | Path):
        self.registry = (
            registry_or_data_dir
            if isinstance(registry_or_data_dir, Registry)
            else load_registry(registry_or_data_dir)
        )
        self.transformer = Transformer(self.registry)
        self.bundle = self._build_bundle()

    def _build_bundle(self) -> dict[str, object]:
        detector_polygons: dict[str, dict[str, list[list[float]]]] = {}
        special_points: dict[str, list[dict[str, object]]] = {}
        local_ranges = {}
        detector_order: list[str] = []
        focal_points: list[np.ndarray] = []
        field_points: list[np.ndarray] = []
        sky_eq_points: list[np.ndarray] = []
        sky_gal_points: list[np.ndarray] = []

        for detector_id, detector in self.registry.detectors.items():
            if detector.sky_patch is None:
                continue
            detector_order.append(detector_id)
            eq_polygon = np.array(
                [vector_to_lonlat(vector) for vector in detector.sky_patch.boundary_loop_vectors],
                dtype=float,
            )
            gal_polygon = np.array(
                [
                    vector_to_lonlat(equatorial_to_galactic_vector(vector))
                    for vector in detector.sky_patch.boundary_loop_vectors
                ],
                dtype=float,
            )
            focal_points.append(detector.focal_corners)
            field_points.append(detector.field_corners)
            sky_eq_points.append(eq_polygon)
            sky_gal_points.append(gal_polygon)
            detector_polygons[detector_id] = {
                "focal": _closed_polygon(detector.focal_corners),
                "field": _closed_polygon(detector.field_corners),
                "sky_eq": _closed_polygon(eq_polygon),
                "sky_gal": _closed_polygon(gal_polygon),
                "local": [
                    [0.0, 0.0],
                    [detector.pixel_width, 0.0],
                    [detector.pixel_width, detector.pixel_height],
                    [0.0, detector.pixel_height],
                    [0.0, 0.0],
                ],
            }
            local_ranges[detector_id] = {
                "x": [-0.06 * detector.pixel_width, 1.06 * detector.pixel_width],
                "y": [-0.06 * detector.pixel_height, 1.06 * detector.pixel_height],
            }
            special_points[detector_id] = [
                self._special_point(detector_id, 0.0, 0.0, "lower-left corner", "corner"),
                self._special_point(detector_id, 1.0, 0.0, "lower-right corner", "corner"),
                self._special_point(detector_id, 1.0, 1.0, "upper-right corner", "corner"),
                self._special_point(detector_id, 0.0, 1.0, "upper-left corner", "corner"),
                self._special_point(detector_id, 0.5, 0.5, "center", "center"),
            ]

        default_detector_id = _default_detector_id(self.registry)
        default_detector = self.registry.detectors[default_detector_id]
        default_center = np.mean(default_detector.focal_corners, axis=0)
        default_selection = _serialize_result(
            self.transformer.focal_to_sky(
                default_detector_id,
                float(default_center[0]),
                float(default_center[1]),
                frame="galactic",
            )
        )
        default_ranges = {
            "sky_gal": _padded_range(np.vstack(sky_gal_points)),
            "sky_eq": _padded_range(np.vstack(sky_eq_points)),
            "field": _padded_range(np.vstack(field_points)),
            "focal": _padded_range(np.vstack(focal_points)),
        }
        snap_thresholds = {
            "sky": float(
                0.03
                * max(
                    np.hypot(
                        default_ranges["sky_gal"]["x"][1] - default_ranges["sky_gal"]["x"][0],
                        default_ranges["sky_gal"]["y"][1] - default_ranges["sky_gal"]["y"][0],
                    ),
                    np.hypot(
                        default_ranges["sky_eq"]["x"][1] - default_ranges["sky_eq"]["x"][0],
                        default_ranges["sky_eq"]["y"][1] - default_ranges["sky_eq"]["y"][0],
                    ),
                )
            ),
            "field": float(
                0.03
                * np.hypot(
                    default_ranges["field"]["x"][1] - default_ranges["field"]["x"][0],
                    default_ranges["field"]["y"][1] - default_ranges["field"]["y"][0],
                )
            ),
            "focal": float(
                0.03
                * np.hypot(
                    default_ranges["focal"]["x"][1] - default_ranges["focal"]["x"][0],
                    default_ranges["focal"]["y"][1] - default_ranges["focal"]["y"][0],
                )
            ),
        }
        local_snap_thresholds = {
            detector_id: float(
                0.04
                * np.hypot(
                    self.registry.detectors[detector_id].pixel_width,
                    self.registry.detectors[detector_id].pixel_height,
                )
            )
            for detector_id in detector_order
        }
        return {
            "detector_order": detector_order,
            "detector_colors": {
                detector_id: DETECTOR_COLORS.get(detector_id, "#18212d")
                for detector_id in detector_order
            },
            "detector_polygons": detector_polygons,
            "special_points": special_points,
            "local_ranges": local_ranges,
            "default_ranges": default_ranges,
            "snap_thresholds": snap_thresholds,
            "local_snap_thresholds": local_snap_thresholds,
            "default_selection": default_selection,
        }

    def _special_point(
        self,
        detector_id: str,
        u: float,
        v: float,
        label: str,
        kind: str,
    ) -> dict[str, object]:
        detector = self.registry.get_detector(detector_id)
        xpix = detector.pixel_width * u
        ypix = detector.pixel_height * v
        focal = self.transformer.pixel_to_focal(detector_id, xpix, ypix)
        result = self.transformer.focal_to_sky(detector_id, float(focal.x_mm), float(focal.y_mm), frame="galactic")
        payload = _serialize_result(result)
        payload["special_label"] = label
        payload["special_kind"] = kind
        return payload

    def _detector_for_panel_point(self, panel: str, x: float, y: float) -> str | None:
        for detector_id in self.bundle["detector_order"]:
            polygon = np.asarray(self.bundle["detector_polygons"][detector_id][panel], dtype=float)
            if polygon_contains_point((x, y), polygon):
                return detector_id
        return None

    def _nearest_detector_for_panel_point(self, panel: str, x: float, y: float) -> str | None:
        best_detector = None
        best_distance = None
        for detector_id in self.bundle["detector_order"]:
            polygon = np.asarray(self.bundle["detector_polygons"][detector_id][panel], dtype=float)
            distance = _distance_to_polygon((x, y), polygon)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_detector = detector_id
        return best_detector

    def _nearest_detectors_for_panel_point(self, panel: str, x: float, y: float) -> list[str]:
        ranked: list[tuple[float, str]] = []
        for detector_id in self.bundle["detector_order"]:
            polygon = np.asarray(self.bundle["detector_polygons"][detector_id][panel], dtype=float)
            ranked.append((_distance_to_polygon((x, y), polygon), detector_id))
        ranked.sort(key=lambda item: item[0])
        return [detector_id for _, detector_id in ranked]

    @staticmethod
    def _within_explorer_field_limit(result: TransformResult) -> bool:
        if result.field_x_deg is None or result.field_y_deg is None:
            return False
        return float(np.hypot(result.field_x_deg, result.field_y_deg)) <= EXPLORER_FIELD_RADIUS_LIMIT_DEG

    def _extrapolated_focal_result(
        self,
        detector_id: str,
        x_mm: float,
        y_mm: float,
        *,
        frame: str,
    ) -> TransformResult:
        detector = self.registry.get_detector(detector_id)
        u, v = focal_to_local(
            detector,
            x_mm,
            y_mm,
            max_iter=self.registry.config.focal_field_newton_max_iter,
            tol=self.registry.config.focal_field_newton_tol,
            clip_bounds=EXPLORER_LOCAL_EXTRAPOLATION_BOUNDS,
        )
        if detector.sky_patch is None:
            raise ValueError(f"{detector_id} does not have a sky patch attached.")
        vector = detector.sky_patch.vector_at(u, v)
        return self.transformer._result_from_local(detector_id, u, v, vector=vector, frame=frame)

    def _extrapolated_field_result(
        self,
        detector_id: str,
        field_x_deg: float,
        field_y_deg: float,
        *,
        frame: str,
    ) -> TransformResult:
        detector = self.registry.get_detector(detector_id)
        u, v = field_to_local(
            detector,
            field_x_deg,
            field_y_deg,
            max_iter=self.registry.config.focal_field_newton_max_iter,
            tol=self.registry.config.focal_field_newton_tol,
            clip_bounds=EXPLORER_LOCAL_EXTRAPOLATION_BOUNDS,
        )
        if detector.sky_patch is None:
            raise ValueError(f"{detector_id} does not have a sky patch attached.")
        vector = detector.sky_patch.vector_at(u, v)
        return self.transformer._result_from_local(detector_id, u, v, vector=vector, frame=frame)

    def _extrapolated_local_result(
        self,
        detector_id: str,
        xpix: float,
        ypix: float,
        *,
        frame: str,
    ) -> TransformResult:
        detector = self.registry.get_detector(detector_id)
        u = float(xpix / detector.pixel_width)
        v = float(ypix / detector.pixel_height)
        if detector.sky_patch is None:
            raise ValueError(f"{detector_id} does not have a sky patch attached.")
        vector = detector.sky_patch.vector_at(u, v)
        return self.transformer._result_from_local(detector_id, u, v, vector=vector, frame=frame)

    def _relaxed_sky_result(self, *, x: float, y: float, sky_frame: str) -> dict[str, object]:
        target_vector = (
            self.transformer._sky_input_to_vector(l=x, b=y)
            if sky_frame == "galactic"
            else self.transformer._sky_input_to_vector(ra=x, dec=y)
        )
        sky_panel = "sky_gal" if sky_frame == "galactic" else "sky_eq"
        ranked_candidates = self._nearest_detectors_for_panel_point(sky_panel, x, y)
        candidates = ranked_candidates[:EXPLORER_SKY_APPROX_CANDIDATE_COUNT]

        inverse_candidates = [
            self.transformer._solve_detector_inverse(
                detector_id,
                target_vector,
                local_bounds=EXPLORER_SKY_APPROX_LOCAL_BOUNDS,
            )
            for detector_id in candidates
        ]
        inverse_candidates.sort(key=lambda candidate: candidate.residual_arcsec)
        for candidate in inverse_candidates:
            result = self.transformer._result_from_local(
                candidate.detector_id,
                candidate.u,
                candidate.v,
                vector=target_vector,
                frame="equatorial",
                residual_arcsec=candidate.residual_arcsec,
                candidates=tuple(inverse_candidates),
            )
            if self._within_explorer_field_limit(result):
                payload = _serialize_result(
                    result,
                    message="Approximate sky extrapolation outside detector sky patches.",
                )
                payload["is_approximate"] = True
                payload["approximate_reason"] = "sky_extrapolation"
                return payload
        return _serialize_result(
            self.transformer._out_of_fov_result(target_vector, inverse_candidates),
            message="Outside the ET explorer field radius.",
        )

    def resolve_interaction(
        self,
        *,
        panel: str,
        x: float,
        y: float,
        sky_frame: str,
        detector_id: str | None,
    ) -> dict[str, object]:
        panel = panel.lower()
        sky_frame = sky_frame.lower()

        if panel == "sky":
            sky_panel = "sky_gal" if sky_frame == "galactic" else "sky_eq"
            if self._detector_for_panel_point(sky_panel, x, y) is None:
                return self._relaxed_sky_result(x=x, y=y, sky_frame=sky_frame)
            result = (
                self.transformer.sky_to_focal(l=x, b=y)
                if sky_frame == "galactic"
                else self.transformer.sky_to_focal(ra=x, dec=y)
            )
            if result.status != "ok":
                return _serialize_result(result, message="Outside ET field of view.")
            return _serialize_result(result)

        if panel == "focal":
            detector_name = self._detector_for_panel_point("focal", x, y)
            if detector_name is None:
                detector_name = self._nearest_detector_for_panel_point("focal", x, y)
            if detector_name is None:
                return {"status": "out_of_fov", "message": "Could not identify a nearby detector."}
            result = self._extrapolated_focal_result(detector_name, x, y, frame=sky_frame)
            if not self._within_explorer_field_limit(result):
                return {"status": "out_of_fov", "message": "Outside the ET explorer field radius."}
            return _serialize_result(result)

        if panel == "field":
            detector_name = self._detector_for_panel_point("field", x, y)
            if detector_name is None:
                detector_name = self._nearest_detector_for_panel_point("field", x, y)
            if detector_name is None:
                return {"status": "out_of_fov", "message": "Could not identify a nearby detector."}
            result = self._extrapolated_field_result(detector_name, x, y, frame=sky_frame)
            if not self._within_explorer_field_limit(result):
                return {"status": "out_of_fov", "message": "Outside the ET explorer field radius."}
            return _serialize_result(result)

        if panel == "local":
            if not detector_id:
                return {"status": "out_of_fov", "message": "Select a detector before local clicks."}
            result = self._extrapolated_local_result(detector_id, x, y, frame=sky_frame)
            if not self._within_explorer_field_limit(result):
                return {"status": "out_of_fov", "message": "Outside the ET explorer field radius."}
            return _serialize_result(result)

        return {"status": "error", "message": f"Unsupported panel {panel!r}."}

    def bootstrap_payload(self) -> dict[str, object]:
        return self.bundle

    def html_page(self) -> str:
        return HTML_TEMPLATE.replace("__BOOTSTRAP_JSON__", json.dumps(self.bundle))

    def map_region(
        self,
        *,
        panel: str,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        sky_frame: str,
        detector_id: str | None,
        samples_per_axis: int = 7,
    ) -> dict[str, object]:
        panel = panel.lower()
        sky_frame = sky_frame.lower()
        x_values = np.linspace(float(x0), float(x1), samples_per_axis)
        y_values = np.linspace(float(y0), float(y1), samples_per_axis)
        mapped: dict[str, list[tuple[float, float]]] = {
            "sky": [],
            "field": [],
            "focal": [],
            "local": [],
        }

        for x in x_values:
            for y in y_values:
                result = self.resolve_interaction(
                    panel=panel,
                    x=float(x),
                    y=float(y),
                    sky_frame=sky_frame,
                    detector_id=detector_id,
                )
                if result.get("status") != "ok":
                    continue
                mapped["sky"].append(
                    (
                        float(result["l_deg"]) if sky_frame == "galactic" else float(result["ra_deg"]),
                        float(result["b_deg"]) if sky_frame == "galactic" else float(result["dec_deg"]),
                    )
                )
                mapped["field"].append((float(result["field_x_deg"]), float(result["field_y_deg"])))
                mapped["focal"].append((float(result["x_mm"]), float(result["y_mm"])))
                if detector_id and result["detector_id"] == detector_id:
                    mapped["local"].append((float(result["xpix"]), float(result["ypix"])))

        ranges: dict[str, dict[str, list[float]]] = {}
        for target_panel, points in mapped.items():
            if not points:
                continue
            ranges[target_panel] = _padded_range(np.array(points, dtype=float), padding=0.04)
        return {"status": "ok", "ranges": ranges}


def _make_handler(app: CoordinateExplorerApp):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, object], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status.value)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK.value)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_js(self, script: str) -> None:
            body = script.encode("utf-8")
            self.send_response(HTTPStatus.OK.value)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_html(app.html_page())
                return

            if parsed.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT.value)
                self.end_headers()
                return

            if parsed.path == "/plotly.min.js":
                self._send_js(get_plotlyjs())
                return

            if parsed.path == "/api/bootstrap":
                self._send_json(app.bootstrap_payload())
                return

            if parsed.path == "/api/resolve":
                params = parse_qs(parsed.query)
                try:
                    payload = app.resolve_interaction(
                        panel=params["panel"][0],
                        x=float(params["x"][0]),
                        y=float(params["y"][0]),
                        sky_frame=params.get("sky_frame", ["galactic"])[0],
                        detector_id=params.get("detector_id", [""])[0] or None,
                    )
                except (KeyError, ValueError) as exc:
                    self._send_json({"status": "error", "message": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(payload)
                return

            if parsed.path == "/api/map_region":
                params = parse_qs(parsed.query)
                try:
                    payload = app.map_region(
                        panel=params["panel"][0],
                        x0=float(params["x0"][0]),
                        x1=float(params["x1"][0]),
                        y0=float(params["y0"][0]),
                        y1=float(params["y1"][0]),
                        sky_frame=params.get("sky_frame", ["galactic"])[0],
                        detector_id=params.get("detector_id", [""])[0] or None,
                    )
                except (KeyError, ValueError) as exc:
                    self._send_json({"status": "error", "message": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(payload)
                return

            self.send_error(HTTPStatus.NOT_FOUND.value)

        def log_message(self, format: str, *args) -> None:  # noqa: A003
            return

    return Handler


def start_coordinate_explorer_server(
    registry_or_data_dir: Registry | str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, str]:
    app = CoordinateExplorerApp(registry_or_data_dir)
    server = ThreadingHTTPServer((host, port), _make_handler(app))
    resolved_host, resolved_port = server.server_address[:2]
    url = f"http://{resolved_host}:{resolved_port}/"
    return server, url


def serve_coordinate_explorer(
    registry_or_data_dir: Registry | str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    auto_open: bool = True,
) -> str:
    server, url = start_coordinate_explorer_server(registry_or_data_dir, host=host, port=port)
    if auto_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return url
