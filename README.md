# GBA vs 3DBAG building-height pipeline (Amsterdam + Utrecht)

This repository contains an end-to-end, reproducible pipeline that builds per-building
height/area layers for **3DBAG** and the **Global Building Atlas (GBA)**, then compares them.

Repository outputs are generated from scratch and can be written directly to Google Drive
(e.g. from Colab).

## Interactive building-data downloader (`app/`)

`app/` is a small, backend-enabled web application for selecting Netherlands
tiles on a map and downloading standardized building footprints and heights
from two independent sources:

- **GBA** - GlobalBuildingAtlas LoD1 (`global3D:lod1_global` WFS),
- **3DBAG** - LoD1.2 2D layer (`BAG3D:lod12` WFS).

Each download produces a separate, structurally compatible GeoJSON file
(`gba.geojson` and `3dbag.geojson`); the optional "both" action returns a ZIP
with the two files. The reference datasets analysed for the schema are the
existing repository files `data/GBA_Amsterdam_Utrecht_raw.geojson` and
`data/3DBAG_Amsterdam_Utrecht_lod12_clean.geojson` (this repository has no
`agent/data/` directory; those two files are the reference datasets and are
never modified by the app).

### Quick start

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>. The backend serves the frontend, the tile grid,
the two data sources and the downloads. No database, no GPU, no build step.
The map uses Leaflet and OpenStreetMap tiles from public CDNs, so the browser
needs internet access; the data services do too.

Stop the server with `Ctrl+C`. The generated files remain in `app/output/`.

### Architecture

```mermaid
flowchart TD
    User[User] --> Frontend[Leaflet map frontend]
    Frontend --> Backend[FastAPI backend]
    Backend --> Grid[Netherlands tile grid]
    Backend --> GBA[GBA viewer WFS]
    Backend --> BAG[3DBAG LoD1.2 WFS]
    GBA --> Process[Spatial filter + standardization]
    BAG --> Process
    Process --> Export[GeoJSON export]
    Export --> Download[File download]
    Download --> User
```

| File | Responsibility |
|---|---|
| `app/backend/main.py` | FastAPI routes, job queue, progress, file serving |
| `app/backend/config.py` | grid levels, limits, service URLs, output CRS |
| `app/backend/grid.py` | Netherlands boundary, nested metric grid, GeoJSON boundary parsing and tile lookup/conversion |
| `app/backend/gba.py` | GBA session + WFS retrieval, filtering, de-duplication |
| `app/backend/tdbag.py` | 3DBAG WFS retrieval, pagination, filtering, de-duplication |
| `app/backend/geojson_utils.py` | common schema, height standardization, GeoJSON writer |
| `app/backend/data/netherlands_boundary.geojson` | PDOK "Landgebied" boundary used for clipping |
| `app/frontend/` | `index.html`, `app.js`, `style.css` (Leaflet, no framework) |

Downloads run in a single-worker thread pool and expose a pollable job:

```
POST /api/tiles/from-boundary   {level: 0-4, geojson: {...}}
POST /api/downloads            {source: "gba"|"3dbag"|"both", tiles: [...], boundary_geojson?: {...}, crs?: "EPSG:28992"}
GET  /api/downloads/{id}        status, progress (0-100), message, error, result
GET  /api/downloads/{id}/file?source=gba|3dbag|zip
```

Other endpoints: `GET /api/config`, `GET /api/boundary`,
`GET /api/tiles?level=&bbox=`, `POST /api/tiles/convert`,
`GET /api/health`.

### Tile grid

The grid is a nested metric grid in EPSG:28992 anchored at the RD origin, so a
tile id (`L3_84_446`) is reproducible forever. Every level halves the previous
cell, which makes parent/child mapping exact.

| Level | Name | Cell size | Auto-selected at map zoom |
|---:|---|---:|---|
| 0 | Coarse | 8 km | <= 9 |
| 1 | Medium | 4 km | 10-11 |
| 2 | Fine | 2 km | 12-13 |
| 3 | Very fine | 1 km | 14-15 |
| 4 | Detailed | 0.5 km | >= 16 |

Tile generation is limited to the Netherlands:

- the official PDOK / Kadaster `bestuurlijkegebieden:Landgebied` boundary is
  loaded and simplified to 10 m for metric operations;
- only grid cells that intersect Dutch land are generated; a cell is dropped if
  less than 1 % of it is land, which removes border/coast slivers;
- every border tile is the **intersection** of its grid cell with the national
  boundary, so a tile never contains foreign territory and source results are
  filtered against that clipped geometry;
- the bounding box of a request is first clamped to the Dutch bounding box, and
  a viewport that would generate more than 12 000 candidate cells is rejected
  with a "zoom in or choose a coarser granularity" message.

The map only requests the tiles inside the current viewport, so the grid stays
responsive at every level. Selection behaviour:

- click a tile to select it, click it again to deselect it; "Clear selection"
  empties the selection;
- the sidebar shows the tile count, the union area in km² and the WGS84 extent;
- changing zoom/granularity keeps the selection: all intersecting tiles are
  selected at the new level, and when that would exceed the per-download tile
  limit, one tile per previously selected tile is kept (the tile with the
  largest overlap). The UI reports when this approximation happened;
- if a manually chosen granularity would need too many tiles for the current
  map scale, the previous level is restored and the UI asks to zoom in instead
  of leaving an empty map;
- upload a Polygon or MultiPolygon GeoJSON to select its intersecting area;
  coordinates default to WGS84, and a declared GeoJSON CRS is honored;
  the boundary is clipped to Dutch land and downloads include footprints that
  intersect it;
- limits per download: 100 tiles (up to 6 400 km² at the coarsest grid),
  500 000 buildings per source.

### GBA retrieval

- The public GBA WFS refuses requests without a short-lived `viewerSession`
  token, so the backend calls `/viewer-session`, keeps the session, refreshes it
  before its 900 s expiry or its 200-request budget, and retries once on HTTP
  403. This dependency on a temporary token is unavoidable; the token is never
  stored in output files.
- One WFS `GetFeature` request per tile, `srsName=EPSG:4326` and a WGS84 bbox
  derived from the clipped RD tile (the service rejects EPSG:28992 output).
- Features are parsed to polygons, reprojected to EPSG:28992 with pyproj,
  intersected with the clipped tile geometry, and de-duplicated by `ogc_fid`.
  Features outside the national boundary (from the bbox margin) are removed.
- The response's `numberMatched` is compared with the returned features; a
  truncated response is reported as an error instead of silently producing an
  incomplete file.
- Timeout 180 s, three attempts with linear backoff. Requests are sequential and
  the GBA session budget is respected.

### 3DBAG retrieval

- Official WFS layer `BAG3D:lod12` at `https://data.3dbag.nl/api/BAG3D/wfs`:
  the 2D projection of the LoD1.2 model (one polygon per building part) with
  the NAP roof/ground attributes.
- Requests use `srsName=EPSG:28992` and an RD bbox, so geometries and heights
  are already in the working CRS.
- Pagination with `count=2500` and `startIndex` until `numberMatched` is
  reached (maximum 40 pages); duplicates across overlapping tiles are removed
  by WFS `fid`; the result is filtered against the clipped tile geometry.
- Timeout 180 s, three attempts with linear backoff, sequential requests.

The official 3DBAG **API** (`https://api.3dbag.nl/collections/pand/items`) was
evaluated first: it returns CityJSONFeatures in EPSG:7415 but caps every
response at 50 buildings and paginates, which would need hundreds of requests
per square kilometre. The official **3D Tiles** and the tile index
(`tile_index.fgb`) represent 3D meshes or whole downloadable tiles; 3D Tiles
cannot be converted to footprints without a mesh projection pipeline, and
whole tiles are not tied to the interactive selection. The LoD1.2 WFS layer
therefore is the simplest reliable method and is used.

### CRS

- Processing and the default output CRS: **EPSG:28992 (Amersfoort / RD New)**,
  metres.
- The existing reference files in `data/` are stored in
  **EPSG:4326 / CRS84** (WGS84 longitude-latitude), and the comparison pipeline
  reprojects everything to EPSG:28992 for its metric work. The downloader keeps
  that metric CRS as its default because all geometry operations, areas and
  height filtering are metric.
- GeoJSON written in EPSG:28992 is not RFC 7946 and therefore declares its CRS
  explicitly with a `crs` member
  (`urn:ogc:def:crs:EPSG::28992`), exactly like the repository's reference
  files declare CRS84. GDAL/QGIS/GeoPandas read the file back as EPSG:28992.
- Both files always use the same CRS. Use `BUILDING_OUTPUT_CRS=EPSG:4326` when
  starting the server, or pass `"crs": "EPSG:4326"` in `POST /api/downloads`,
  to get RFC 7946 WGS84 output instead (6-decimal coordinates).

### Output schema

Both files have exactly the same property keys and order, so they can be
concatenated or passed to the same code. Source-specific values are `null` in
the other file.

| Property | Type | GBA | 3DBAG | Meaning |
|---|---|---|---|---|
| `id` | string | `GBA_<ogc_fid>` | `<identificatie>-<pand_deel_id>` | stable feature id, unique per file |
| `source` | string | `"GBA"` | `"3DBAG"` | dataset |
| `source_id` | string | `ogc_fid` | WFS `fid` | source record id |
| `bag_id` | string | null | `identificatie` | BAG building id |
| `height_m` | float/null | `height` | `b3_h_70p - b3_h_maaiveld` | building height above ground, metres |
| `height_nap_m` | float/null | null | `b3_h_70p` | roof elevation, metres NAP |
| `site_ground_nap_m` | float/null | null | `b3_h_maaiveld` | ground elevation, metres NAP |
| `height_method` | string | definition text | definition text | how `height_m` was derived |
| `area_m2` | float | geometry area | geometry area | footprint area computed in EPSG:28992 |
| `source_area_m2` | float/null | null | `b3_opp_grond` | ground-floor area reported by the source |
| `region` | string/null | `"NLD"` | null | GBA region code |
| `gba_var` | float/null | `var` | null | GBA height variance |
| `gba_source` | string/null | `source` (`ms`/`osm`) | null | GBA footprint source |
| `b3_dak_type` | string/null | null | `b3_dak_type` | 3DBAG roof type |
| `b3_bouwlagen` | int/null | null | `b3_bouwlagen` | estimated floor count |
| `b3_year_built` | int/null | null | `oorspronkelijkbouwjaar` | original construction year |

The core field names (`id`, `height_m`, `height_nap_m`,
`site_ground_nap_m`, `area_m2`) follow the existing reference files, so the
downloaded files can be loaded by `run_pipeline.py`
(`--gba-file ... --bag-file ...`); the loader reprojects them to EPSG:28992.

Coordinates are written with 2 decimals in EPSG:28992 (1 cm) and 6 decimals in
EPSG:4326 (~0.1 m). Geometries are valid, 2D, polygonal, and never clipped to
tile or uploaded-boundary edges (intersecting footprints are kept whole and
appear once).

### Building-height definitions

Both sources are converted to **height above ground in metres**;
absolute roof elevation alone is never used as building height.

- **GBA**: the `height` attribute of `global3D:lod1_global`. It is the
  model-based building height above the local ground produced by the
  GBA.Height pipeline (the LoD1 block is extruded from the ground to this
  height). `var` is the associated variance of the height estimate.
- **3DBAG**: `b3_h_70p - b3_h_maaiveld`. `b3_h_maaiveld` is the ground
  elevation (NAP) and `b3_h_70p` is the 70th-percentile roof elevation (NAP).
  The official 3DBAG documentation states that the LoD1.2 3D model is extruded
  with the 70th-percentile roof height, so this is the LoD1.2 height. On a test
  building the corresponding CityJSON LoD1.2 solid measures 8.924 m versus
  8.961 m from `b3_h_70p - b3_h_maaiveld`, i.e. about 4 cm difference caused by
  coordinate quantisation.
- Missing inputs are never replaced: `height_m` is `null` when the source
  height (or ground elevation) is missing. A reported height of `0` or a
  negative computed value is preserved as reported and is not silently
  invented, clamped or filled.
- `height_nap_m` and `site_ground_nap_m` preserve the absolute elevations for
  3DBAG; GBA does not publish a ground elevation, so both are `null` there and
  only `height_m` is comparable across sources.

### Download workflow

1. The user selects map tiles or uploads a GeoJSON boundary. Boundary uploads
   are intersected with Dutch land and split into the chosen grid level; the
   frontend posts the resulting tile ids, boundary, and output CRS.
2. The backend re-derives each tile from its id (client geometry is ignored),
   clips it to the uploaded boundary when present, rejects unknown tiles, and
   enforces the tile/area limits.
3. One job is queued (single worker). Progress moves through "fetching tile
   n/m", "standardizing", "writing" and is polled by the frontend every 600 ms.
4. Each source is fetched per tile, filtered to the clipped tile, de-duplicated
   and standardized; the GeoJSON is written with GeoPandas/pyogrio.
5. The finished file is served at
   `/api/downloads/{job_id}/file?source=gba|3dbag|zip`; the frontend triggers
   the browser download automatically and shows a "Download again" link.
6. A copy of the latest result is written to `app/output/gba.geojson` and
   `app/output/3dbag.geojson` (job-specific files stay in
   `app/output/<job_id>/`).

Empty selections are impossible (the API rejects them); empty source responses
produce a valid empty `FeatureCollection` and are reported as "0 buildings".
A failed tile aborts the job with a message naming the tile, so an incomplete
file is never presented as complete.

### Testing

The verification below used the live services (December 2026) and the real
reference files, not placeholder data.

Two small areas were requested end-to-end:

| Test | Tiles | GBA result | 3DBAG result |
|---|---|---|---|
| Delft city centre (1 km tile `L3_84_446`) | 1 | 2 062 buildings (2 112 returned, 50 outside tile), 2.6 s | 2 137 buildings (2 147 returned, 10 outside tile), 3.4 s |
| Utrecht centre (`L3_134_453`, `L3_135_453`, 2 km²) | 2 | 1 839 buildings (20 duplicates removed), 3DBAG ZIP 340 028 bytes | 1 793 buildings (19 duplicates removed) |

Additional checks:

- **Border clipping**: the Enschede/Germany tile `L2_131_235` covers a 4.0 km²
  grid cell but only 3.624 km² of Dutch land. A direct WFS query for the full
  cell returned 8 348 GBA buildings; 8 251 intersect the cell and 8 170
  intersect the Dutch-clipped tile - exactly the 8 170 ids the downloader
  returned. 184 bbox-margin features were removed, 89 of them in Germany.
- **Netherlands only**: a bbox inside Belgium returned 0 tiles; tile ids for
  cells outside Dutch land are rejected as unknown.
- **CRS and schema**: both files read back with GeoPandas as EPSG:28992,
  identical column lists, unique ids, valid 2D polygonal geometries. A
  `crs=EPSG:4326` download read back as EPSG:4326 with 6-decimal coordinates.
- **Heights**: `height_nap_m - site_ground_nap_m - height_m` is within
  `7e-15` m for every 3DBAG feature; 2 062/2 062 GBA and 2 137/2 137 3DBAG
  Delft features have a non-null height.
- **Existing pipeline compatibility**: `input_sources.load_local_gba` and
  `input_sources.load_local_3dbag` read the two canonical outputs directly
  (3 010 GBA and 3 085 3DBAG features, CRS recognized as EPSG:28992, no
  geometry repairs). The 3DBAG provided height matches the existing loader's
  `height_nap_m - site_ground_nap_m` derivation exactly (max |diff| 0.000 m).
- **Empty result**: a 0.5 km tile in a rural area produced empty but valid
  GeoJSON files (readable as 0 rows) and a valid two-member ZIP.
- **Frontend**: a headless Edge (Playwright) run loaded the 738-tile country
  grid, selected/deselected tiles by clicking, followed the zoom-based
  granularity through 1 km, switched to manual 2 km and back to auto, kept the
  selection through a granularity change (one 1 km tile -> four 0.5 km tiles),
  cleared the selection, and downloaded `gba.geojson` (151 buildings),
  `3dbag.geojson` (132 buildings) and a `buildings_*.zip`; the only console
  error was the browser's missing favicon.

Re-run the automated parts (requires the boundary file and internet):

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.backend.main:app --port 8000
python -m pytest app/test_downloader.py -q
```

The GeoJSON files were opened with GeoPandas/pyogrio (GDAL); any standard GIS
tool that honours the `crs` member can open them.

### Known limitations

- Both services are live and unpinned: counts and attributes can change between
  runs. The 3DBAG WFS is not the archived `v20250903` release; the GBA service
  is the public viewer WFS. For reproducible archives, keep the downloaded
  files and their `stats` block.
- GBA asks that its viewer service not be used for bulk extraction; the app is
  limited to 100 tiles and 500 000 buildings per source per download.
  GBA data is **CC BY-NC 4.0**: non-commercial use only.
- The GBA viewer session is mandatory and allows 200 WFS requests per token;
  the backend refreshes it automatically and downloads are serialized.
- The 3DBAG LoD1.2 WFS layer has one polygon per building part, so a building
  split into parts appears as several features (ids `...-0`, `...-1`, ...).
- The `b3_h_70p - b3_h_maaiveld` height differs from the CityJSON LoD1.2 solid
  by a few centimetres due to quantisation.
- Source responses are not cached on disk (only the boundary and the in-memory
  tile grid are cached); repeated downloads re-query the services.
- Jobs live in memory: restarting the backend invalidates old job links (the
  files stay in `app/output/`).
- The Leaflet/OpenStreetMap CDN and the data services require internet; the
  app is not offline-capable.
- EPSG:28992 output is not RFC 7946 GeoJSON; it is declared with a `crs`
  member. Use the EPSG:4326 option if a strict RFC 7946 consumer is required.

### Licensing and attribution

- **3DBAG** (TU Delft 3D Geoinformation / 3DGI): CC BY 4.0,
  <https://3dbag.nl>, <https://docs.3dbag.nl>.
- **GlobalBuildingAtlas** (TUM): CC BY-NC 4.0,
  <https://essd.copernicus.org/articles/17/6647/2025/>; the WFS is the official
  viewer service at <https://tubvsig-so2sat-vm1.srv.mwn.de/>.
- **Netherlands boundary**: PDOK / Kadaster "Bestuurlijke Gebieden"
  (`bestuurlijkegebieden:Landgebied`), CC BY 4.0,
  <https://www.pdok.nl>.
- **Leaflet** (BSD-2-Clause) and **OpenStreetMap** contributors (ODbL) for the
  basemap.

## Interactive notebook (CPU-only)

`GBA_3DBAG_Colab.ipynb` is the structured, interactive execution environment for
the whole pipeline. It is organised into architecture documentation, central
configuration, preflight checks, one section per processing stage, inspection
and validation cells, timing/benchmarking, and a final report.

- **Local-only by default:** `ALLOW_DOWNLOADS = False` is a hard switch. The
  notebook requires two local GeoJSON files (`GBA_FILE`, `BAG_FILE`) and raises
  a clear error instead of falling back to WFS/tile downloads. Set it to `True`
  only if you deliberately want the notebook to use Online Mode.
- **CPU-only:** no CUDA, cuDNN, Numba CUDA, CuPy, RAPIDS, GPU PyTorch/TensorFlow,
  or any GPU execution path. Numba, when available, is used only through
  `numba.njit` on the CPU.
- **Configurable parallelism:** `N_JOBS`, `PARALLEL_BACKEND`, `ENABLE_PARALLEL`,
  and `ENABLE_NUMBA` are set in one cell. `N_JOBS=1` is a fully sequential
  fallback.
- **Progress bars:** `tqdm.auto` for tile downloads, CityJSON parsing, GBA
  fetching, matching candidates, group metrics, and the false-negative /
  false-positive passes.
- **Optimized matching:** the default `fast` engine is exactly validated against
  the original `reference` engine. Measured on a 10,000-building synthetic
  layout: 74.98 s reference, 2.13 s optimized sequential (35×), 1.08 s with 8
  threads (70×). See `PERFORMANCE.md`.
- **Documentation:** `ARCHITECTURE.md` contains the current, workflow, and
  optimized Mermaid diagrams plus the full component/data-flow explanation.

Run it from the repository root and execute the cells from top to bottom. Edit
`GBA_FILE` and `BAG_FILE` in the configuration cell (they default to the
documented `data/` paths) or supply them through environment variables
(`GBA_3DBAG_GBA_FILE`, `GBA_3DBAG_BAG_FILE`). Other useful environment
variables are `GBA_3DBAG_OUT`, `GBA_3DBAG_WORK`, `GBA_3DBAG_N_JOBS`,
`GBA_3DBAG_ENGINE`, and `GBA_3DBAG_ALLOW_DOWNLOADS`.

A deterministic local dataset for trying the notebook without network access is
in `validation/data/` (generated by `validation/make_synthetic_dataset.py`):

```bash
python validation/make_synthetic_dataset.py
GBA_3DBAG_GBA_FILE=validation/data/GBA_synthetic.geojson \
GBA_3DBAG_BAG_FILE=validation/data/3DBAG_synthetic.geojson \
python -m jupyter notebook GBA_3DBAG_Colab.ipynb
```

With `ALLOW_DOWNLOADS=False` (the default), no WFS or tile request is made even
if the paths point to missing files; the notebook stops with a message naming
the missing inputs.

The new modules are `pipeline_stages.py` (stage orchestration shared by the CLI
and notebook) and `pipeline_accel.py` (CPU Numba kernels and ordered parallel
map). `run_pipeline.main` delegates to `pipeline_stages.run_all`, so the CLI and
the notebook use one execution path and one output contract.

## What it produces!!!

For both study cities (Amsterdam and Utrecht):

- `raw/3DBAG_Amsterdam_Utrecht_lod12_clean.geojson`
  - one polygon per 3DBAG building
  - `height_m`: 3DBAG LoD1.2 site height = `z_roof - z_base` (roof is the flat top of the LoD1.2 model)
  - `area_m2`: `b3_opp_grond` (area shown by the 3DBAG viewer)
  - `height_nap_m`, `site_ground_nap_m`, `orig_*`, `city`
- `raw/GBA_Amsterdam_Utrecht_lod12_clean.geojson`
  - the GBA footprint with its matched 3DBAG site height/area in `height_m` / `area_m2`
  - the GBA own height/area in `orig_height_m` / `orig_area_m2`
- `raw/GBA_Amsterdam_Utrecht_raw.geojson`
  - the GBA footprint with the GBA own height/area as `height_m` / `area_m2`
  - the matched 3DBAG site values in `site_height_m`, `site_area_m2`, `site_3dbag_id`
- `GBA_vs_3DBAG.geojson` (one feature per 3DBAG footprint, incl. false negatives)
- `GBA_vs_3DBAG_false_positives.geojson` (GBA footprints with no accepted 3DBAG match)
- `GBA_vs_3DBAG_structural_groups.csv`
- `comparison_summary.csv`, `comparison_category_breakdown.csv`, `run_metadata.json`
- `comparison_outputs.zip`, `raw/lod12_clean.zip`, `density_analysis_outputs.zip`
- `density_accuracy_summary.csv`, `grid_size_sensitivity.csv`,
  `density_distribution_by_grid.csv`, `density_analysis_report.md`,
  `density_analysis_metadata.json`
- `density_map.png`, `geometric_accuracy_by_density.png`,
  `height_accuracy_by_density.png`, `density_grid_250m.geojson`
- `figures/` with the complete paper figure set:
  - `figure2_overall_comparison.png` / `.pdf`
  - `figure3_iou_by_h3_density.png` / `.pdf`
  - `figure3_iou_by_h3_density_gaussian.png` / `.pdf`
  - `figure4_height_error_by_h3_density.png` / `.pdf`
  - `figure4_height_error_by_h3_density_gaussian.png` / `.pdf`
  - `figure5_h3_spatial_performance.png` / `.pdf`
  - `study_areas_netherlands.png` / `.pdf`
  - copies of the density-stratified figures
  - `README.md` with the numbers used in the figures
- `h3/h3_density_summary.csv`, `h3/h3_cell_summary.csv`,
  `h3/h3_group_metrics.geojson`, H3 figures and `h3/h3_metadata.json`

## Data sources and input modes

The pipeline supports two execution modes and never mixes them:

- **Local Input Mode** reads both datasets from local GeoJSON/vector files.
- **Online Mode** retrieves both datasets with the original online mechanisms:
  all **BAG3D:lod12 BuildingParts** from the live 3DBAG WFS
  (`https://data.3dbag.nl/api/BAG3D/wfs`), 3D LoD1.2 heights from CityJSON tiles
  pinned to release **v2025.09.03** (`https://data.3dbag.nl/v20250903/`), and the
  live GBA viewer WFS (`https://tubvsig-so2sat-vm1.srv.mwn.de`).

Default local paths (optional; no-input runs use Online Mode if these are absent):

```
data/GBA_Amsterdam_Utrecht_raw.geojson
data/3DBAG_Amsterdam_Utrecht_lod12_clean.geojson
```

They can be overridden with `GBA_3DBAG_GBA_FILE` and `GBA_3DBAG_BAG_FILE`.

Automatic input selection:

| GBA file | 3DBAG file | Behavior |
|---|---|---|
| present and valid | present and valid | Local Input Mode for both |
| missing | missing | Online Mode for both |
| present | missing | stop with an error naming the missing 3DBAG file |
| missing | present | stop with an error naming the missing GBA file |
| present but unusable/invalid | any state | stop with an error |
| any state | present but unusable/invalid | stop with an error |

An explicit `--gba-file` or `--bag-file` takes precedence over the default paths.
Both explicit paths must be supplied together. If an explicit file is missing,
unreadable, or incompatible, the run stops; it never falls back to Online Mode.

Before any dataset operation the pipeline verifies the project directory and the
configured dataset directories. A failure there stops the run. If both configured
dataset files are absent and their directories are accessible, Online Mode is selected.
Required drive letters are not hardcoded, so the repository can run on machines without
`D:` or `E:`; to enforce strict drive checks, set the environment variable
`GBA_3DBAG_REQUIRED_DRIVES` (for example `D:\;E:\`). By default the optional local
files live under `data/`; on other machines, either pass `--gba-file` and `--bag-file`,
set `GBA_3DBAG_GBA_FILE`/`GBA_3DBAG_BAG_FILE`, or let Online Mode run.

Online Mode downloads the GBA LoD1 data from the official viewer WFS and, for the
3DBAG side, downloads all BuildingParts from the `BAG3D:lod12` WFS for the
Amsterdam + Utrecht study areas only, then joins 3D LoD1.2 heights from the pinned
CityJSON tiles. It does not download the entire Netherlands. The GBA authors request
that their WFS not be used for bulk or automated extraction; for a public,
reproducible run, supply a local GBA file obtained from the official GBA.LoD1 release
and keep it with your project or archive.

Online Mode follows the same input-preparation steps as the paper reference run:
the 3DBAG WFS download is written atomically, failed tiles are retried with backoff,
and any tile that still fails is listed in
`raw/3DBAG_Amsterdam_Utrecht_lod12_wfs_all_parts_failed_tiles.json` so the next run
resumes only those tiles. BuildingParts without a 3D height in the pinned CityJSON
tiles are looked up in the 3DBAG pand API and, where still unavailable, use the WFS
70th-percentile height. Downloaded features are deduplicated by `wfs_fid` and `id`,
empty geometries are removed, and the input is written with 6-decimal coordinate
precision. Because both WFS services are live, exact reproduction of the paper
numbers still requires the same fixed local inputs.

## Setup

```bash
python -m pip install -r requirements.txt
```

The pipeline was tested with `geopandas`, `pyogrio`, `shapely >= 2`, `pyproj`, `pandas`,
`numpy`, and `requests`. The tests additionally require `pytest`.

## Run

Online mode (both default local files absent):

```bash
python run_pipeline.py --out /path/to/output --work /path/to/work
```

Local Input Mode using the exact default files:

```bash
python run_pipeline.py --out /path/to/output --work /path/to/work
```

Local Input Mode with explicit custom files:

```bash
python run_pipeline.py --out /path/to/output --work /path/to/work ^
  --gba-file "data/GBA_Amsterdam_Utrecht_raw.geojson" ^
  --bag-file "data/3DBAG_Amsterdam_Utrecht_lod12_clean.geojson"
```

`--tdbag-file` is accepted as an alias for `--bag-file`.

Useful options:

| option | meaning |
|---|---|
| `--out` | output directory (use your Google Drive folder in Colab) |
| `--work` | cache/work directory (default: `<out>/work`) |
| `--gba-file` | local GBA vector file; requires `--bag-file` |
| `--bag-file` | local 3DBAG vector file; requires `--gba-file` |
| `--gba-tile-step` | GBA WFS request tile size in degrees (default `0.03`; online only) |
| `--threads` | parallel downloads for 3DBAG tiles (online only) |
| `--jobs` | CPU workers for matching (default `1` = sequential) |
| `--parse-jobs` | CPU workers for CityJSON tile parsing (default `1` = sequential) |
| `--parse-backend` | parsing backend: `threads` or `processes` |
| `--engine` | matching engine: `fast` (default, validated) or `reference` (original implementation) |
| `--no-progress` | disable `tqdm` progress bars |
| `--h3` | run the optional H3 analysis after the pipeline |
| `--h3-resolution` | H3 resolution for `--h3` (default `8`) |
| `--figures` | generate the complete `figures/` folder after the pipeline |

The selected mode, exact sources, and whether remote dataset retrieval was used are
printed and recorded in `run_metadata.json`. Local files are validated before use:
CRS, polygonal geometry, empty/missing/invalid geometries, identifiers, and height
fields are checked. Invalid polygonal geometries are repaired with `make_valid`;
the number of repaired features is reported. Unrepairable geometries stop the run.
Original input files are never overwritten; the pipeline refuses an `--out` location
that would collide with an input file.

For the standard local files, the GBA height is read from `height_m` (the GBA own
height) and the 3DBAG height is derived from `height_nap_m - site_ground_nap_m`
(the existing LoD1.2 site-height definition). Other common field names are mapped
when present. Missing or invalid heights are never replaced with zero or estimates;
they are excluded from height metrics and counted.

### Reproduce the complete output set

```bash
python run_pipeline.py --out /path/to/output --work /path/to/work --figures
```

`--figures` runs the comparison and density analysis, then H3 analysis, the paper
figures, the study-area map, the Gaussian-fit figures, the density figures, and the
matching-category example maps. The resulting directory has the same structure as
the reference `outputs_local` run:

- `comparison_summary.csv`, `comparison_category_breakdown.csv`,
  `GBA_vs_3DBAG*.geojson`, `GBA_vs_3DBAG_structural_groups.csv`, `run_metadata.json`
- `raw/` clean/raw layers and zip files
- `density_*`, `grid_size_sensitivity.csv`, `geometric_accuracy_by_density.png`,
  `height_accuracy_by_density.png`, `density_grid_250m.geojson`
- `h3/` tables, group GeoJSON, figures, and metadata
- `figures/` paper figures, Gaussian fits, study-area map, density figures, and
  `matching_examples/` three-panel category examples

If `--figures` is omitted, the comparison and density outputs are still generated;
H3 and figures can be produced afterwards with:

```bash
python make_figures_folder.py --out /path/to/output
```

The output **structure** is fixed, but values depend on the input data. A custom
GeoJSON must contain polygonal building footprints and compatible height fields; the
loader maps common aliases and stops with a clear error for incompatible data. The
pipeline's configured study area and summary area remain Amsterdam + Utrecht; for a
different region, provide local files and adjust the study-area settings/figures as
needed.

### Google Colab

Open `GBA_3DBAG_Colab.ipynb` in Colab, set the repository path in the setup cell,
optionally mount Drive, set `OUT_DIR`/`WORK_DIR` in the configuration cell, and
run the notebook from top to bottom. The GBA, 3DBAG, matching, density, and
metadata stages are separate cells, so a failed or skipped optional stage does
not force a full rerun. Outputs are written to the configured `OUT_DIR`
(for example `/content/drive/MyDrive/GBA_3DBAG_outputs`).

Typical online runtime is about 40-90 minutes (3DBAG tile download + GBA WFS fetch +
matching), depending on network speed. Colab high-RAM is recommended for the matching
step. Local Input Mode skips all remote dataset retrieval. Set `N_JOBS` to the number
of CPU workers that fits the Colab runtime; `N_JOBS=1` runs sequentially.

### Density-stratified accuracy analysis

The density analysis runs automatically at the end of `run_pipeline.py`, in addition
to (not instead of) the existing overall comparison. Building density is:

```
number of 3DBAG reference buildings / grid-cell area in km2
```

Reference-building centroids are assigned to square grid cells in the metric working
CRS (`EPSG:28992`). Grid sizes 100 m, 250 m, and 500 m are evaluated for sensitivity.
The primary grid is **250 m**, chosen before inspecting accuracy outcomes because it
matches the pipeline's existing 250 m 3DBAG retrieval cell size and approximates an
urban block/neighbourhood scale.

For the primary grid, the 33rd and 66th percentiles of non-empty-cell density define:

- Low: density <= P33
- Medium: P33 < density <= P66
- High: density > P66
- Empty cells: unclassified, never low density

Geometric classes use each matched 3DBAG reference building as TP, each unmatched
3DBAG building as FN, and each unmatched GBA building as FP. Class precision, recall,
and F1 are pooled from class-level TP/FP/FN counts. Height metrics reuse the existing
matched-group heights, sign convention (`GBA - 3DBAG`), and validity rules; each group
is assigned once using the centroid of its 3DBAG reference union. Missing/invalid
heights are excluded and counted. Ties at a percentile can produce unequal class
sizes; this is reported and not forced.

The class comparisons are descriptive only. No significance test is performed, and
the analysis explicitly notes spatial dependence between neighbouring cells and the
modifiable-areal-unit sensitivity. See `density_analysis_report.md` for the generated
methodology, thresholds, sample counts, metrics, and limitations.

### H3 density analysis (after the pipeline)

```bash
python h3_analysis.py --out /path/to/output --resolution 8
```

This optional, separate analysis reads the comparison outputs and writes `h3/` tables,
group points, figures, and metadata. Density is the number of 3DBAG reference buildings
per occupied H3 cell; cells at or above the median are `Dense`, the rest `Sparse`.
Match groups are assigned to the H3 cell of the reference centroid (1:1) or the
centroid of the union of their reference buildings (multi-feature groups). It is not
replaced by the grid-based density analysis above.

### Complete figures folder

Generate the same figure set as the paper/reference run from an existing output
directory:

```bash
python make_figures_folder.py --out /path/to/output
```

Or generate it automatically at the end of a pipeline run:

```bash
python run_pipeline.py --out /path/to/output --work /path/to/work --figures
```

The `figures/` folder contains:

- `figure2_overall_comparison.png` / `.pdf` — overall building counts, group IoU/F1/
  precision/recall, and height MAE/RMSE with the current numeric values printed on the
  figure.
- `figure3_iou_by_h3_density.png` / `.pdf` — group IoU by H3 Sparse/Dense cells, with
  sample sizes, means, and medians.
- `figure3_iou_by_h3_density_gaussian.png` / `.pdf` — IoU boxplot plus empirical
  distribution and Gaussian fit; IoU is bounded and strongly skewed, so the normal curve
  is a reference overlay only.
- `figure4_height_error_by_h3_density.png` / `.pdf` — signed height difference by H3
  density, with sample sizes, means, and medians.
- `figure4_height_error_by_h3_density_gaussian.png` / `.pdf` — height-error boxplot plus
  empirical distribution and Gaussian fit; the empirical tails are heavier than normal.
- `figure5_h3_spatial_performance.png` / `.pdf` — spatial H3 maps of mean IoU, signed
  height error, and absolute height error.
- `study_areas_netherlands.png` / `.pdf` — study-area context map and insets.
- `density_map.png`, `geometric_accuracy_by_density.png`,
  `height_accuracy_by_density.png` ? the grid-based low/medium/high analysis figures.
- `matching_examples_panel.png` / `.pdf` and `matching_examples/` ? three-panel GBA-only,
  3DBAG-only, and overlay examples for each matching category.
- `README.md` ? the exact overall, H3, density-class, and grid-sensitivity numbers used
  in the figures, plus provenance and provenance caveats.

`make_figures_folder.py` reuses existing H3 outputs when present and runs
`h3_analysis.py` if they are missing. The paper figures and study-area map download
Sentinel-2 cloudless basemap tiles from EOX/Copernicus; if the network is unavailable,
the scripts use grey fallback tiles. Figure generation is separate from dataset
retrieval and does not change the comparison results.

### Tests

```bash
python -m pip install pytest
python -m pytest -q
```

The 45 tests cover environment checks, automatic and explicit input selection,
local-file validation and geometry repair, no-remote-request local execution,
grid construction, percentile thresholds and tied values, empty-cell handling,
TP/FP/FN assignment, pooled precision/recall/F1, height-metric validity rules,
output generation, a regression check of the existing comparison counts and
height metrics, and exact equivalence of the optimized matching engine against
the original reference engine (mixed structural cases, vectorized candidates,
parallel candidates, and max-height mode).

Additional validation and benchmarking:

```bash
python validation/validate_optimizations.py
python validation/benchmark.py --side 100 --jobs 8
```

`validation/validate_optimizations.py` asserts exact equality of every output
table, candidate pair, count, and geometry between the reference and optimized
engines. `validation/benchmark.py` writes
`validation/results/benchmark.json` and `.md`.

### Documentation

- `ARCHITECTURE.md` — current architecture, end-to-end workflow, optimized
  architecture, Mermaid diagrams, component and data-flow explanation.
- `PERFORMANCE.md` — measured bottlenecks, benchmark results, optimized
  functions, parallelized stages, validation results, limitations.


## Definitions

- **3DBAG site height**: for each building, all vertices of its LoD1.2 geometry are
  projected on the local up direction; the reported height is `max(z) - min(z)`.
  This is exactly the height the 3DBAG viewer shows when clicking the flat roof in the
  LoD1.2 view (`height.toFixed(1)`).
- **3DBAG area**: `b3_opp_grond` from the 3DBAG attributes.
- **GBA own height**: the `height` attribute from the GBA LoD1 footprint.
- **GBA clean file**: the GBA footprint with the matched 3DBAG site height/area for
  inspection; the GBA own values are kept in the `orig_*` fields.
- **Comparison**: 3DBAG reference = LoD1.2 site height; GBA compared = GBA own height.
  Height metrics are group-level (`MAE`, `RMSE`, `MAPE`) using the original matching
  algorithm of the study.
## Figures

python make_paper_figures.py --out /path/to/output

python study_area_map.py --out /path/to/output

python study_area_map.py --out /path/to/output --area "Name:min_lon,min_lat,max_lon,max_lat"

# any dataset with different column names (interactive or JSON mapping):

python make_figures_custom.py --out /path/to/output

python make_figures_custom.py --init-map columns.json

python make_figures_custom.py --out /path/to/output --map columns.json
## Method summary

For each 3DBAG building, all vertices of the LoD1.2 geometry are projected on the local
up direction; the site height is `max(z) - min(z)`, i.e. the flat-roof height shown by
the 3DBAG LoD1.2 viewer. The site area is `b3_opp_grond`. GBA provides one LoD1 footprint
and one height attribute per building. The two datasets are matched with the overlap-graph
algorithm in `pipeline_lib.py` (1:1, many-to-one, one-to-many, many-to-many;
false negatives and false positives are reported separately). Height agreement is measured
at group level with MAE, RMSE, and MAPE.

## Reference run

Command used for the reference output:

```bash
python run_pipeline.py --out D:\GBA_3DBAG_outputs --work D:\GBA_3DBAG_work
```

Data: 3DBAG WFS `BAG3D:lod12` all BuildingParts + CityJSON `v2025.09.03` 3D heights;
GBA WFS. Reference values below use the fixed local inputs from 2026-11-29.

| item | value |
|---|---|
| 3DBAG reference buildings | 474,635 |
| GBA buildings | 512,325 |
| matched 3DBAG buildings | 472,691 |
| false negatives | 1,944 |
| false positives | 39,748 |
| matched overlap groups | 469,101 |
| height MAE | 2.4676 m |
| height RMSE | 3.4100 m |
| height MAPE | 43.13% |

Small variations in these counts are expected because the 3DBAG WFS and GBA WFS are
live. For exact reproduction, supply fixed local inputs with both `--gba-file` and
`--bag-file`.

### Reference H3 results (Amsterdam + Utrecht, resolution 8)

- Occupied H3 cells: 877 (874 contain matched groups)
- Density threshold: median = 130 reference buildings per occupied cell
  (`Dense`: >= 130; `Sparse`: < 130)
- Cells: 435 Sparse, 439 Dense
- Groups: 469,101 (465,847 one-to-one + 3,254 multi-feature groups)

| Density | Groups | Mean IoU | Median IoU | Mean signed height error (m) | Median signed height error (m) | Mean absolute height error (m) | RMSE (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sparse | 15,862 | 0.9557 | 0.9915 | -1.5549 | -1.3455 | 3.0705 | 5.1947 |
| Dense | 453,239 | 0.9684 | 0.9888 | -1.0025 | -0.8140 | 2.4465 | 3.3303 |

The signed error is `GBA - 3DBAG`. Dense cells show a higher mean IoU and lower absolute
height error, while sparse cells have a higher median IoU but a heavier lower tail.

## Notes

- 3DBAG BuildingParts come from the live `BAG3D:lod12` WFS; their 3D LoD1.2 heights
  are joined from CityJSON tiles pinned to `v2025.09.03`. The WFS geometry set is not
  pinned, so WFS changes can affect exact counts.
- Building matching uses spatial overlap groups (1:1, many-to-one, one-to-many, many-to-many).
- False negatives are 3DBAG buildings without an accepted GBA match; false positives are
  GBA footprints without an accepted 3DBAG match.
- The bundled `pipeline_lib.py` is the comparison engine used in the original study.
  Only its GBA and comparison functions are exercised by `run_pipeline.py`.
- Local files are validated and normalized before comparison. Invalid polygonal
  geometries are repaired and counted; unrepairable or empty geometries stop the run.
  Local file provenance (dataset version and download date) is not verified from the
  file contents, and filesystem timestamps are not treated as download dates.

## Repository layout

```text
run_pipeline.py                  end-to-end pipeline and mode selection (CLI)
pipeline_stages.py               RunConfig/RunState and shared stage orchestration
pipeline_accel.py                CPU-only Numba kernel + ordered parallel_map
pipeline_lib.py                  matching and comparison engine
input_sources.py                 local input selection, validation, normalization
app/backend/main.py              FastAPI downloader app, jobs and downloads
app/backend/config.py            downloader settings (grid, limits, services)
app/backend/grid.py              Netherlands-only tile grid
app/backend/gba.py               GBA WFS retrieval
app/backend/tdbag.py             3DBAG WFS retrieval
app/backend/geojson_utils.py     common schema and GeoJSON writer
app/backend/data/                PDOK Netherlands boundary
app/frontend/                    Leaflet tile-selection frontend
app/test_downloader.py           offline downloader tests
density_analysis.py              grid-based low/medium/high density analysis
h3_analysis.py                   H3 resolution-8 density analysis (separate)
make_figures_folder.py           complete figures/ folder from pipeline outputs
make_matching_examples.py        three-panel matching-category example maps
make_paper_figures.py            paper figures from pipeline outputs
GBA_3DBAG_Colab.ipynb            interactive, staged, CPU-only notebook
make_figures_custom.py           same figures from any dataset via column mapping
study_area_map.py                study-area map (default: Amsterdam + Utrecht)
validation/                      synthetic dataset, equivalence suite, benchmark, output diff
test_matching_equivalence.py     optimized-vs-reference pytest coverage
ARCHITECTURE.md                  architecture and Mermaid diagrams
PERFORMANCE.md                   measured performance and validation report
requirements.txt
README.md
LICENSE
```

## Numbers and provenance

docs/paper_numbers_provenance.md maps every reported number in the manuscript to
the output file and field (or the code constant) that produced it.

## Code availability

https://github.com/farnia04/GBA_3DBAG-comparison

## Citation

If you use this code in a publication, please cite the repository above and the
3DBAG and GBA data sources listed under Attribution.

## Attribution

- 3DBAG by the 3D Geoinformation research group (TU Delft) and 3DGI, licensed under
  CC BY 4.0 (https://3dbag.nl).
- Global Building Atlas (GBA) data from its official web service; check the GBA terms of use.

## License

Code in this repository is released under the MIT License (see `LICENSE`).
Data licenses remain with the respective data providers.
