/* Interactive Netherlands tile selector for GBA and 3DBAG downloads. */
(() => {
  'use strict';

  const state = {
    config: null,
    auto: true,
    level: 0,
    tiles: new Map(),
    selection: new Map(),
    boundaryGeoJSON: null,
    boundaryTiles: new Map(),
    busy: false,
    tileSeq: 0,
    ready: false,
  };

  const el = (id) => document.getElementById(id);
  const SOURCE_LABELS = { gba: 'GBA', '3dbag': '3DBAG' };

  const map = L.map('map', {
    zoomControl: true,
    preferCanvas: true,
    minZoom: 6,
    maxZoom: 18,
  }).setView([52.18, 5.35], 8);

  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }).addTo(map);

  const canvasRenderer = L.canvas({ padding: 0.4 });

  const boundaryLayer = L.geoJSON(null, {
    interactive: false,
    style: {
      color: '#1d4ed8',
      weight: 2,
      opacity: 0.8,
      fill: false,
      dashArray: '6 4',
    },
  }).addTo(map);

  const uploadedBoundaryLayer = L.geoJSON(null, {
    interactive: false,
    style: {
      color: '#0f766e',
      weight: 3,
      opacity: 0.95,
      fillColor: '#14b8a6',
      fillOpacity: 0.12,
    },
  }).addTo(map);

  const tileLayer = L.geoJSON(null, {
    renderer: canvasRenderer,
    style: tileStyle,
    onEachFeature: onEachTile,
  }).addTo(map);

  const selectionLayer = L.geoJSON(null, {
    renderer: canvasRenderer,
    interactive: false,
    style: selectionStyle,
  }).addTo(map);

  function tileStyle() {
    return {
      color: '#2563eb',
      weight: 1,
      opacity: 0.55,
      fillColor: '#3b82f6',
      fillOpacity: 0.06,
    };
  }

  function selectionStyle() {
    return {
      color: '#ea580c',
      weight: 2,
      opacity: 0.95,
      fillColor: '#fb923c',
      fillOpacity: 0.35,
    };
  }

  function onEachTile(feature, layer) {
    layer.on('click', (event) => {
      L.DomEvent.stop(event);
      toggleTile(feature.properties.id);
    });
  }

  async function api(url, options = {}) {
    const response = await fetch(url, options);
    let payload = null;
    try {
      payload = await response.json();
    } catch (error) {
      payload = null;
    }
    if (!response.ok) {
      const detail = payload && payload.detail ? payload.detail : `HTTP ${response.status}`;
      throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
    }
    return payload;
  }

  function autoLevelForZoom(zoom) {
    if (zoom <= 9) return 0;
    if (zoom <= 11) return 1;
    if (zoom <= 13) return 2;
    if (zoom <= 15) return 3;
    return 4;
  }

  function levelInfo(level) {
    return state.config.levels.find((item) => item.level === level) || null;
  }

  function levelName(level) {
    const info = levelInfo(level);
    return info ? `${info.name} (${info.size_m / 1000} km)` : `Level ${level}`;
  }

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function featureCollection(tiles) {
    return {
      type: 'FeatureCollection',
      features: tiles.map((tile) => ({
        type: 'Feature',
        id: tile.id,
        properties: { id: tile.id },
        geometry: tile.geometry,
      })),
    };
  }

  function renderTileLayer() {
    tileLayer.clearLayers();
    if (state.tiles.size) {
      tileLayer.addData(featureCollection([...state.tiles.values()]));
    }
  }

  function renderSelection() {
    selectionLayer.clearLayers();
    if (state.selection.size) {
      selectionLayer.addData(featureCollection([...state.selection.values()]));
    }
  }

  function updateStats() {
    const tiles = [...state.selection.values()];
    const area = tiles.reduce((sum, tile) => sum + tile.area_km2, 0);
    el('stat-tiles').textContent = String(tiles.length);
    el('stat-area').textContent = `${area.toFixed(2)} km\u00b2`;
    if (!tiles.length) {
      el('stat-extent').textContent = 'No selection';
    } else {
      const box = [Infinity, Infinity, -Infinity, -Infinity];
      for (const tile of tiles) {
        box[0] = Math.min(box[0], tile.bbox[0]);
        box[1] = Math.min(box[1], tile.bbox[1]);
        box[2] = Math.max(box[2], tile.bbox[2]);
        box[3] = Math.max(box[3], tile.bbox[3]);
      }
      el('stat-extent').textContent =
        `W ${box[0].toFixed(5)}, S ${box[1].toFixed(5)} \u2013 ` +
        `E ${box[2].toFixed(5)}, N ${box[3].toFixed(5)} (WGS84)`;
    }
    const disabled = !tiles.length || state.busy;
    el('download-gba').disabled = disabled;
    el('download-3dbag').disabled = disabled;
    el('download-both').disabled = disabled;
    el('clear-btn').disabled = !tiles.length || state.busy;
    el('clear-boundary').disabled = !state.boundaryGeoJSON || state.busy;
    el('boundary-file').disabled = state.busy;
  }

  function toggleTile(id) {
    if (state.boundaryGeoJSON && !state.boundaryTiles.has(id)) {
      showGridMessage(
        'This tile is outside the uploaded boundary. Clear the boundary to use map tile selection.'
      );
      return;
    }
    const tile = state.boundaryTiles.get(id) || state.tiles.get(id) || state.selection.get(id);
    if (!tile) return;
    if (state.selection.has(id)) {
      state.selection.delete(id);
    } else {
      if (state.selection.size >= state.config.max_tiles) {
        showGridMessage(`At most ${state.config.max_tiles} tiles can be selected per download.`);
        return;
      }
      const area =
        [...state.selection.values()].reduce((sum, item) => sum + item.area_km2, 0) +
        tile.area_km2;
      if (area > state.config.max_area_km2) {
        showGridMessage(
          `The selection would cover ${area.toFixed(1)} km\u00b2, above the ` +
            `${state.config.max_area_km2} km\u00b2 limit.`
        );
        return;
      }
      state.selection.set(id, tile);
    }
    clearGridMessage();
    renderSelection();
    updateStats();
  }

  function clearSelection() {
    state.selection.clear();
    renderSelection();
    updateStats();
  }

  async function loadBoundaryFile(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    try {
      if (file.size > 20 * 1024 * 1024) {
        throw new Error('GeoJSON boundary files must be 20 MB or smaller.');
      }
      const geojson = JSON.parse(await file.text());
      const data = await api('/api/tiles/from-boundary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ level: state.level, geojson }),
      });
      state.boundaryGeoJSON = geojson;
      state.boundaryTiles = new Map(data.tiles.map((tile) => [tile.id, tile]));
      state.selection = new Map(state.boundaryTiles);
      state.auto = false;
      el('level-select').value = String(state.level);
      el('level-hint').textContent =
        `Manual granularity: ${levelName(state.level)}. Change it to fit the boundary within the tile limit.`;
      uploadedBoundaryLayer.clearLayers();
      uploadedBoundaryLayer.addData(data.boundary);
      const status = el('boundary-status');
      status.hidden = false;
      status.textContent =
        `Boundary loaded: ${data.area_km2.toFixed(2)} km² across ${data.count} tile(s), clipped to Dutch land.`;
      map.fitBounds(uploadedBoundaryLayer.getBounds(), { padding: [20, 20], maxZoom: 14 });
      await refreshTiles();
      renderSelection();
      updateStats();
      clearGridMessage();
    } catch (error) {
      showGridMessage(`Could not load boundary: ${error.message}`);
    } finally {
      event.target.value = '';
    }
  }

  function clearBoundary() {
    state.boundaryGeoJSON = null;
    state.boundaryTiles.clear();
    state.selection.clear();
    uploadedBoundaryLayer.clearLayers();
    el('boundary-status').hidden = true;
    el('boundary-status').textContent = '';
    renderSelection();
    updateStats();
    clearGridMessage();
  }

  function showProgress(percent, message) {
    el('progress-wrap').hidden = false;
    el('progress-fill').style.width = `${clamp(percent, 0, 100)}%`;
    el('progress-bar-role').setAttribute('aria-valuenow', String(clamp(percent, 0, 100)));
    el('status-message').textContent = message || '';
  }

  function resetMessages() {
    el('status-error').hidden = true;
    el('status-error').textContent = '';
    el('status-error').classList.remove('warn');
    el('status-result').hidden = true;
    el('status-result').textContent = '';
  }

  function showError(message, warn = false) {
    const node = el('status-error');
    node.hidden = false;
    node.textContent = message;
    node.classList.toggle('warn', warn);
  }

  function notice(message) {
    showError(message, true);
  }

  function showGridMessage(message) {
    const node = el('grid-error');
    node.hidden = false;
    node.textContent = message;
  }

  function clearGridMessage() {
    const node = el('grid-error');
    node.hidden = true;
    node.textContent = '';
  }

  async function refreshTiles() {
    if (!state.config) return false;
    const seq = ++state.tileSeq;
    const bounds = map.getBounds();
    const bbox = [
      clamp(bounds.getWest(), -180, 180),
      clamp(bounds.getSouth(), -85, 85),
      clamp(bounds.getEast(), -180, 180),
      clamp(bounds.getNorth(), -85, 85),
    ].join(',');
    el('grid-info').textContent = 'Loading tiles\u2026';
    try {
      const data = await api(`/api/tiles?level=${state.level}&bbox=${bbox}`);
      if (seq !== state.tileSeq) return false;
      state.tiles = new Map(data.tiles.map((tile) => [tile.id, tile]));
      renderTileLayer();
      el('grid-info').textContent =
        `${data.count} selectable tile${data.count === 1 ? '' : 's'} at ${levelName(state.level)}`;
      clearGridMessage();
      return true;
    } catch (error) {
      if (seq !== state.tileSeq) return false;
      state.tiles.clear();
      renderTileLayer();
      el('grid-info').textContent = '';
      showGridMessage(`Could not display tiles: ${error.message}`);
      return false;
    }
  }

  async function changeLevel(level) {
    if (level === state.level) return;
    const previousLevel = state.level;
    const previousSelection = new Map(state.selection);
    if (state.boundaryGeoJSON) {
      const previousBoundaryTiles = new Map(state.boundaryTiles);
      try {
        const data = await api('/api/tiles/from-boundary', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ level, geojson: state.boundaryGeoJSON }),
        });
        state.level = level;
        state.boundaryTiles = new Map(data.tiles.map((tile) => [tile.id, tile]));
        state.selection = new Map(state.boundaryTiles);
        const visible = await refreshTiles();
        if (!visible) throw new Error('Tiles at this granularity could not be displayed.');
        el('boundary-status').textContent =
          `Boundary loaded: ${data.area_km2.toFixed(2)} km\u00b2 across ${data.count} tile(s), clipped to Dutch land.`;
        renderSelection();
        updateStats();
        clearGridMessage();
      } catch (error) {
        state.level = previousLevel;
        state.selection = previousSelection;
        state.boundaryTiles = previousBoundaryTiles;
        el('level-select').value = state.auto ? 'auto' : String(previousLevel);
        renderSelection();
        updateStats();
        await refreshTiles();
        showGridMessage(`Boundary selection kept at ${levelName(previousLevel)}: ${error.message}`);
      }
      return;
    }
    const ids = [...state.selection.keys()];
    if (ids.length) {
      try {
        const data = await api('/api/tiles/convert', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ level, tiles: ids }),
        });
        state.selection = new Map(data.tiles.map((tile) => [tile.id, tile]));
        if (data.reduced) {
          showGridMessage(
            'Selection kept approximately: one tile per previously selected tile, ' +
              'because the exact selection would exceed the tile limit.'
          );
        } else if (!data.tiles.length) {
          showGridMessage('The current selection has no tiles at this granularity.');
        }
      } catch (error) {
        state.selection.clear();
        showGridMessage(`Selection cleared: ${error.message}`);
      }
    }
    state.level = level;
    const visible = await refreshTiles();
    if (!visible) {
      state.level = previousLevel;
      state.selection = previousSelection;
      renderSelection();
      updateStats();
      el('level-select').value = state.auto ? 'auto' : String(previousLevel);
      await refreshTiles();
      el('level-hint').textContent = state.auto
        ? 'Auto follows the map zoom. Click tiles or upload a GeoJSON boundary.'
        : `Manual granularity: ${levelName(previousLevel)}. Panning and zooming keep this level.`;
      showGridMessage(
        `${levelName(level)} tiles cannot be displayed at this map scale; ` +
          'zoom in or choose a coarser granularity.'
      );
      return;
    }
    renderSelection();
    updateStats();
  }

  let moveTimer = null;
  function onMapMove() {
    if (!state.ready) return;
    if (moveTimer) clearTimeout(moveTimer);
    moveTimer = setTimeout(async () => {
      if (state.auto) {
        const target = autoLevelForZoom(map.getZoom());
        if (target !== state.level) {
          await changeLevel(target);
          return;
        }
      }
      await refreshTiles();
    }, 150);
  }

  function pollJob(jobId, source) {
    const timer = setInterval(async () => {
      try {
        const job = await api(`/api/downloads/${jobId}`);
        showProgress(job.progress, job.message);
        if (job.status === 'done') {
          clearInterval(timer);
          state.busy = false;
          updateStats();
          showResult(job, source);
        } else if (job.status === 'error') {
          clearInterval(timer);
          state.busy = false;
          updateStats();
          showError(`Download failed: ${job.error || job.message}`);
        }
      } catch (error) {
        clearInterval(timer);
        state.busy = false;
        updateStats();
        showError(`Lost contact with the backend: ${error.message}`);
      }
    }, 600);
  }

  function showResult(job, source) {
    const counts = job.result.counts || {};
    const parts = Object.keys(counts).map(
      (key) => `${SOURCE_LABELS[key] || key}: ${Number(counts[key]).toLocaleString()} buildings`
    );
    const resultNode = el('status-result');
    resultNode.hidden = false;
    resultNode.textContent =
      `Ready \u2014 ${parts.join(', ') || 'no buildings'} ` +
      `(${job.result.tile_count} tiles, ${job.result.area_km2} km\u00b2, ${job.result.crs}). `;
    const key = source === 'both' ? 'zip' : source;
    const url = job.result.files[key];
    if (!url) return;
    const link = document.createElement('a');
    link.href = url;
    link.textContent = 'Download again';
    link.setAttribute('download', '');
    resultNode.appendChild(link);
    const trigger = document.createElement('a');
    trigger.href = url;
    trigger.download = '';
    trigger.style.display = 'none';
    document.body.appendChild(trigger);
    trigger.click();
    trigger.remove();
  }

  async function startDownload(source) {
    if (!state.selection.size || state.busy) return;
    state.busy = true;
    updateStats();
    resetMessages();
    showProgress(1, 'Queued\u2026');
    try {
      const job = await api('/api/downloads', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source,
          tiles: [...state.selection.keys()],
          ...(state.boundaryGeoJSON ? { boundary_geojson: state.boundaryGeoJSON } : {}),
          crs: state.config.output_crs,
        }),
      });
      pollJob(job.id, source);
    } catch (error) {
      state.busy = false;
      updateStats();
      el('progress-wrap').hidden = true;
      showError(`Could not start the download: ${error.message}`);
    }
  }

  function bindEvents() {
    el('level-select').addEventListener('change', async (event) => {
      const value = event.target.value;
      if (value === 'auto') {
        state.auto = true;
        el('level-hint').textContent = 'Auto follows the map zoom. Click tiles or upload a GeoJSON boundary.';
        await changeLevel(autoLevelForZoom(map.getZoom()));
      } else {
        state.auto = false;
        const level = Number(value);
        el('level-hint').textContent =
          `Manual granularity: ${levelName(level)}. Panning and zooming keep this level.`;
        await changeLevel(level);
      }
    });
    el('clear-btn').addEventListener('click', clearSelection);
    el('boundary-file').addEventListener('change', loadBoundaryFile);
    el('clear-boundary').addEventListener('click', clearBoundary);
    el('download-gba').addEventListener('click', () => startDownload('gba'));
    el('download-3dbag').addEventListener('click', () => startDownload('3dbag'));
    el('download-both').addEventListener('click', () => startDownload('both'));
    map.on('moveend', onMapMove);
  }

  async function init() {
    if (typeof L === 'undefined') {
      notice('Leaflet could not be loaded from the CDN; the map requires internet access.');
      return;
    }
    try {
      const [config, boundary] = await Promise.all([
        api('/api/config'),
        api('/api/boundary'),
      ]);
      state.config = config;
      boundaryLayer.addData(boundary);
    } catch (error) {
      notice(`Backend not reachable: ${error.message}`);
      return;
    }
    const options = ['<option value="auto">Auto (follow zoom)</option>'];
    for (const level of state.config.levels) {
      options.push(
        `<option value="${level.level}">${level.name} \u2014 ${level.size_m / 1000} km</option>`
      );
    }
    el('level-select').innerHTML = options.join('');
    el('crs-label').textContent = state.config.output_crs;
    el('limit-hint').textContent =
      `Per download: max ${state.config.max_tiles} tiles, ` +
      `${state.config.max_area_km2} km\u00b2 and ` +
      `${Number(state.config.max_features).toLocaleString()} buildings.`;

    map.fitBounds(
      [
        [50.75, 3.30],
        [53.58, 7.23],
      ],
      { padding: [12, 12] }
    );
    state.level = autoLevelForZoom(map.getZoom());
    await refreshTiles();
    bindEvents();
    updateStats();
    state.ready = true;
  }

  document.addEventListener('DOMContentLoaded', init);
})();
