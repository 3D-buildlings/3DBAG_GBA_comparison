# Application architecture — 3DBAG vs GBA comparison

This document describes the architecture that existed before the refactor, the
end-to-end processing workflow, and the optimized architecture implemented in
`GBA_3DBAG_Colab.ipynb`. It reflects the actual repository code, not an
idealized design.

The notebook contains the same diagrams and a shorter explanation; this file is
the standalone reference.

---

## 1. Current architecture (before the refactor)

### 1.1 Components and responsibilities

| Component | Type | Responsibility |
|---|---|---|
| `GBA_3DBAG_Colab.ipynb` | notebook | Concise Colab runner: optional Drive mount, dependency install, then `!python run_pipeline.py`, `!python h3_analysis.py`, `!python make_paper_figures.py`. No intermediate state is visible. |
| `run_pipeline.py` | script | CLI, automatic Local/Online mode selection, environment checks, online 3DBAG WFS download, CityJSON tile download/parse, GBA viewer WFS fetch, normalization, matching call, comparison output writing, density analysis call, metadata, ZIP archives, optional `--figures`. |
| `pipeline_lib.py` | library | Scientific comparison engine: `compare_datasets` (STRtree candidates, pair thresholds, union-find overlap groups, group segmentation and height metrics), `write_geojson`, `build_summary_tables`, `validate_results`, constants for thresholds and output fields. Also contains older standalone fetch helpers that `run_pipeline.py` does not use for the study. |
| `input_sources.py` | library | Environment probing, automatic input selection, local vector reading, CRS validation, geometry validation/repair, 3DBAG height derivation, alias mapping, clean/reference layer construction. |
| `density_analysis.py` | library | 100/250/500 m square-grid density analysis, percentile classes, TP/FP/FN assignment, group class assignment, density summary/sensitivity/distribution tables, report, density figures. |
| `h3_analysis.py` | script/library | Optional H3 resolution-8 density analysis from the comparison outputs; writes `h3/`. |
| `make_figures_folder.py` | script | Orchestrates the complete `figures/` folder: runs the paper figures, study-area map, density figures, matching examples; reuses or runs H3. |
| `make_paper_figures.py` | script | Paper figures 2–5 from the comparison and H3 outputs. |
| `study_area_map.py` | script | Study-area context map. |
| `make_matching_examples.py` | script | Three-panel matching-category example maps for fixed paper examples. |
| `make_figures_custom.py` | script | Same figure set for arbitrary datasets via column mapping. |
| `conftest.py`, `test_*.py` | tests | Input selection/validation, density analysis, local-mode regression. |

### 1.2 Data sources and formats

- **Local Input Mode**
  - GBA: a GeoJSON/vector file with polygonal footprints, an identifier, and a
    height attribute (`height_m` or an accepted alias).
  - 3DBAG: a GeoJSON/vector file with polygonal footprints, an identifier, and
    either `height_nap_m` + `site_ground_nap_m` (site height derived as
    `z_roof - z_base`) or an accepted height field.
- **Online Mode**
  - 3DBAG `BAG3D:lod12` BuildingParts from `https://data.3dbag.nl/api/BAG3D/wfs`.
  - 3DBAG CityJSON tiles pinned to release `v2025.09.03`
    (`https://data.3dbag.nl/v20250903/`).
  - GBA LoD1 viewer WFS at `https://tubvsig-so2sat-vm1.srv.mwn.de`.
- **Working CRS**: EPSG:28992 (RD New, metres). Inputs are reprojected.
- **Output CRS**: EPSG:4326 (GeoJSON), 6-decimal coordinate precision.

### 1.3 Intermediate and final outputs

Intermediate:

- `raw/3DBAG_Amsterdam_Utrecht_lod12_clean.geojson`
- `raw/GBA_Amsterdam_Utrecht_lod12_clean.geojson`
- `raw/GBA_Amsterdam_Utrecht_raw.geojson`
- in-memory `ref` (3DBAG reference), `cmp` (GBA comparison), `site_map`,
  `groups`, `assigned`, `counts`.

Final:

- `GBA_vs_3DBAG.geojson`, `GBA_vs_3DBAG_false_positives.geojson`
- `GBA_vs_3DBAG_structural_groups.csv`
- `comparison_summary.csv`, `comparison_category_breakdown.csv`
- `run_metadata.json`
- `comparison_outputs.zip`, `raw/lod12_clean.zip`
- `density_accuracy_summary.csv`, `grid_size_sensitivity.csv`,
  `density_distribution_by_grid.csv`, `density_analysis_report.md`,
  `density_analysis_metadata.json`, density figures,
  `density_grid_250m.geojson`, `density_analysis_outputs.zip`
- optional `h3/` and `figures/`

### 1.4 Diagram 1 — Current application architecture

```mermaid
flowchart TB
    NB["GBA_3DBAG_Colab.ipynb<br/>concise runner (4 code cells)"]
    NB -->|"!python run_pipeline.py"| RP["run_pipeline.py<br/>CLI + online retrieval + orchestration"]
    NB -->|"!python h3_analysis.py"| H3["h3_analysis.py"]
    NB -->|"!python make_paper_figures.py"| PF["make_paper_figures.py"]

    RP --> IS["input_sources.py<br/>validate + normalize local inputs"]
    RP --> PL["pipeline_lib.py<br/>overlap graph + metrics"]
    RP --> DA["density_analysis.py<br/>100/250/500 m density"]
    RP --> OUT["Outputs<br/>GeoJSON, CSV, JSON, PNG, ZIP"]

    OUT --> MK["make_figures_folder.py"]
    MK --> H3
    MK --> PF
    MK --> SA["study_area_map.py"]
    MK --> ME["make_matching_examples.py"]
    MK --> OF["figures/ + h3/"]

    L1[("Local GBA GeoJSON")] --> IS
    L2[("Local 3DBAG GeoJSON")] --> IS
    W1[("3DBAG BAG3D:lod12 WFS")] --> RP
    W2[("3DBAG CityJSON tiles v2025.09.03")] --> RP
    W3[("GBA viewer WFS")] --> PL
    IS --> RP
```

### 1.5 How the original components interact

`run_pipeline.main` was one long function:

1. resolve mode and paths, verify environment, refuse output/input collisions;
2. Online Mode: download/select 3DBAG tiles, build the WFS 3D input, load and
   normalize the 3DBAG reference; or Local Mode: read/validate/normalize both
   local files;
3. call `pipeline_lib.compare_datasets`, assign GBA polygons to reference
   buildings, write the main/false-positive GeoJSONs and structural groups;
4. write summary CSVs and clean/raw layers;
5. call `density_analysis.run_density_analysis`;
6. write `run_metadata.json` and the ZIP archives;
7. optionally run `make_figures_folder.generate_figures`.

The notebook could only run the whole chain. Intermediate frames were not
available for inspection, validation, or partial reruns.

---

## 2. End-to-end processing workflow

### Diagram 2 — Workflow, data transformations, and parallel opportunities

```mermaid
flowchart TD
    S0["Stage 0<br/>Environment checks + input selection"] --> S1["Stage 1<br/>GBA layer<br/>read/fetch → CRS check → repair → normalize"]
    S0 --> S2["Stage 2<br/>3DBAG layer<br/>tiles/WFS or local file → validate → clean/raw layers → reference frame"]
    S1 --> S3["Stage 3<br/>Matching<br/>STRtree candidates → thresholds → overlap groups → group/height metrics"]
    S2 --> S3
    S3 --> S4["Stage 4<br/>Comparison outputs<br/>main GeoJSON + false positives + structural groups + summary CSVs + raw layers"]
    S4 --> S5["Stage 5<br/>Density analysis<br/>grids → percentiles → TP/FP/FN and height metrics by class"]
    S5 --> S6["Stage 6<br/>Metadata + archives"]
    S4 --> S7["Optional H3 analysis"]
    S4 --> S8["Optional figures"]

    subgraph PAR["Independent work that can run in parallel on the CPU"]
        P1["3DBAG tile downloads<br/>(threads, I/O-bound)"]
        P2["CityJSON tile parsing<br/>(optional threads/processes; default sequential)"]
        P3["Matching candidate generation<br/>(threads; GEOS releases the GIL)"]
    end
    S2 -.-> P1
    S2 -.-> P2
    S3 -.-> P3

    subgraph SEQ["Stages kept sequential"]
        Q1["Local input validation and geometry repair"]
        Q2["Union-find grouping and group geometry metrics"]
        Q3["Record/table writing and archives"]
        Q4["Density grids and report writing"]
    end
```

### 2.1 Data transformations

| Stage | Input | Transformation | Output |
|---|---|---|---|
| Input selection | env vars, default paths, CLI paths | probe files, verify environment, choose Local or Online, refuse overwrite | `selection`, `environment`, `input_summary` |
| GBA layer | GBA vector/WFS | CRS check, geometry repair, identifier/height alias mapping, internal schema | `cmp` (one row per GBA footprint) |
| 3DBAG layer | 3DBAG vector/WFS + CityJSON | geometry repair, `height_nap_m - site_ground_nap_m`, clean/reference frames | `ref`, `site_map`, clean/raw layers |
| Matching | `ref`, `cmp` | candidate pairs, thresholds, union-find groups, group and weighted height metrics | `main_result`, `false_positives_result`, `groups`, `counts`, `assigned` |
| Comparison outputs | results, `cmp`, `site_map`, `assigned` | write GeoJSON/CSV, build clean/raw GBA layers | comparison files and `raw/` |
| Density | `main_result`, false positives, `groups`, counts | grids, percentiles, class assignment, TP/FP/FN, height metrics | density tables, report, grid GeoJSON, figures |
| Metadata/archives | all outputs | record provenance/versions, ZIP | `run_metadata.json`, three ZIPs |
| Optional H3 | comparison outputs | H3 cell aggregation and figures | `h3/` |
| Optional figures | all outputs | paper figures, study map, examples | `figures/` |

### 2.2 Sequential dependencies

- Input validation/repair must finish before matching (geometry validity and
  CRS are prerequisites).
- The overlap graph must exist before groups.
- Groups must exist before group metrics, density classes, summaries, and
  archives.
- Per-group metrics depend on the union of each group's reference and compared
  geometries; they are not independent building-level tasks.

---

## 3. Optimized architecture (after the refactor)

### 3.1 New and changed components

| Component | Status | Purpose |
|---|---|---|
| `GBA_3DBAG_Colab.ipynb` | **refactored** | 42 cells: architecture, config, preflight, one run cell and one inspect/validate cell per stage, timing, benchmark, final report |
| `pipeline_stages.py` | **new** | `RunConfig`, `RunState`, `prepare_run`, `load_gba_input`, `load_3dbag_input`, `run_matching`, `write_comparison_tables`, `run_density_stage`, `write_metadata`, `write_archives`, `run_h3`, `run_figures`, `run_all` |
| `pipeline_accel.py` | **new** | CPU-only Numba pair-metric kernel, NumPy fallback, ordered `parallel_map`, CPU diagnostics |
| `pipeline_lib.compare_datasets` | **optimized, same contract** | Fast default engine; original retained as `_compare_datasets_reference` |
| `run_pipeline.py` | **modified orchestration** | `main` delegates to `pipeline_stages.run_all`; added `--jobs`, `--engine`, `--no-progress`, `--h3`; progress and parallel parsing |
| `validation/validate_optimizations.py` | **new** | Exact reference-vs-optimized comparison over mixed and grid layouts |
| `validation/benchmark.py` | **new** | Reproducible benchmark and Numba compile-vs-run measurement |
| `validation/make_synthetic_dataset.py` | **new** | Deterministic local dataset for notebook/validation runs |
| `validation/compare_outputs.py` | **new** | End-to-end output comparison for two pipeline runs |
| `test_matching_equivalence.py` | **new** | pytest coverage for the optimized engine and config validation |
| `ARCHITECTURE.md`, `PERFORMANCE.md` | **new** | Standalone documentation |

### 3.2 Diagram 3 — Proposed optimized architecture

```mermaid
flowchart TB
    subgraph NBL["Refactored notebook (interactive execution)"]
        C0["Setup<br/>repository + imports"]
        C1["Central configuration<br/>paths, N_JOBS, backend, Numba, progress"]
        C2["Preflight<br/>dependencies, CPU-only audit, resources"]
        C3["Stage cells<br/>GBA → 3DBAG → matching → outputs → density → metadata"]
        C4["Inspect / validate cells"]
        C5["Timing + benchmark cells"]
        C0 --> C1 --> C2 --> C3
        C3 --> C4
        C3 --> C5
    end

    C3 --> ST["pipeline_stages.py<br/>RunConfig / RunState / stage functions"]
    C4 --> VAL["validation/validate_optimizations.py<br/>exact equivalence"]
    C5 --> BEN["validation/benchmark.py<br/>reference vs fast vs parallel"]

    ST --> RP["run_pipeline.py<br/>online retrieval + compat CLI"]
    ST --> IS["input_sources.py<br/>validation + normalization"]
    ST --> PL["pipeline_lib.py<br/>matching + metrics"]
    ST --> DA["density_analysis.py"]

    RP --> ACC["pipeline_accel.py"]
    PL --> ACC
    ACC --> NB["Numba CPU kernels<br/>@njit / prange"]
    ACC --> TH["Ordered CPU parallel_map<br/>threads / processes"]
    RP --> TH
    RP --> TQ["tqdm progress<br/>(actual completed work)"]

    CPU["CPU-only boundary<br/>no CUDA / CuPy / RAPIDS / GPU backends"]
    ACC -.-> CPU
    NB -.-> CPU
    TH -.-> CPU
```

### 3.3 Notebook section map

| Notebook section | Executes | Inspects |
|---|---|---|
| 1. Architecture | — | current/workflow/optimized diagrams |
| 2. Setup | repository resolution, optional install/Drive | environment |
| 3. Configuration | validated settings | central config table |
| 4. Preflight | dependency/CPU-only audit | versions, cores, RAM, Numba |
| 5. Input selection | `prepare_run` | mode, sources, paths |
| 6. GBA input | `load_gba_input` | feature count, heights, validation stats |
| 7. 3DBAG input | `load_3dbag_input` | reference count, height/area summaries |
| 8. Matching | `run_matching` | counts, categories, groups, invariants |
| 9. Comparison tables | `write_comparison_tables` | summary and breakdown tables |
| 10. Density | `run_density_stage` | class summary, thresholds, map |
| 11. Metadata/archives | `write_metadata`, `write_archives` | metadata keys |
| 12. Optional H3/figures | `run_h3`, `run_figures` | H3 metadata/figure list |
| 13. Timing/benchmark/validation | timers, `validation/*` | stage timings, benchmark, exact equivalence |
| 14. Final report | — | scientific summary, output manifest, CPU-only confirmation |

### 3.4 Configuration management

`RunConfig` is a validated dataclass. The notebook builds it from one
configuration cell; the CLI builds it from argparse. Invalid worker counts,
backends, engines, tile steps, and H3 resolutions fail before any file is
written. Paths support environment-variable overrides, which is how the
automated notebook execution uses the synthetic validation dataset.

The notebook sets `allow_downloads=False` (exposed as `ALLOW_DOWNLOADS =
False`). This is a hard local-only switch: both `GBA_FILE` and `BAG_FILE` must
be readable local vector files, and `prepare_run` raises a clear
`InputSelectionError` naming the missing inputs instead of selecting Online
Mode. The `load_gba_input` and `load_3dbag_input` stages additionally refuse to
enter their online branches when the flag is false. The CLI keeps
`allow_downloads=True` so its existing Online Mode is unchanged.

### 3.5 Processing orchestration and partial execution

`run_all` is used by the CLI and by a full pipeline run. In the notebook each
stage function is called separately against the same `RunState`. Completed
stages can be skipped simply by not rerunning their cells. Stage functions
validate that their prerequisites exist and raise a clear "stage order" error
otherwise.

The notebook operates in Local Input Mode only: it compares the two GeoJSON
files named in the configuration cell and does not contact the 3DBAG WFS, the
CityJSON tile server, or the GBA viewer WFS.

### 3.6 CPU parallel processing

- **Tile downloads** (`download_tiles`): thread pool; progress per completed
  tile.
- **CityJSON parsing** (`parse_3dbag`, `parse_3dbag_parts`): optional ordered
  `parallel_map` over independent tiles (`PARSE_JOBS`), default sequential.
  Measured thread overhead for gzip/JSON/polygon parsing was higher than the
  sequential time on Windows, and process pools are not reliable on every
  Windows setup, so the fast default is sequential. The parallel API remains
  available for platforms where it helps.
- **Matching candidate generation** (`_candidate_pairs`): disjoint
  compared-polygon chunks in a thread pool; results concatenated in input order.
- **Everything else** stays sequential for the reasons in section 3.9.

`N_JOBS=1` always gives a sequential fallback. Worker exceptions are re-raised
with the failing task index; they are never silently dropped.

### 3.7 Progress monitoring

`tqdm.auto` is used for tile downloads, WFS downloads, CityJSON parsing, GBA
tile fetching, pand API lookups, matching candidates, group metrics, false
negatives, and false positives. Parallel progress advances when a chunk/tile
completes, not when it is submitted.

### 3.8 CPU-based Numba optimization

`pipeline_accel.pair_metrics_nb` is an `@njit(parallel=True, fastmath=False)`
kernel over candidate-pair arrays. It computes IoU, precision, recall, F1,
containment, centroid-overlap, centroid-auxiliary, and the keep mask. It is used
only on numeric arrays; GeoPandas/Shapely objects never enter Numba. A NumPy
fallback implements the same formulas and is used when Numba is missing or
disabled.

### 3.9 Why some stages remain sequential

- **Input validation/geometry repair**: already vectorized through Shapely and
  GeoPandas; the expensive work is inside GEOS.
- **Union-find and group assembly**: linear in the number of pairs and cheap
  compared with geometry operations.
- **Per-group geometry metrics**: need per-group unions/intersections over
  shared objects. Process workers would serialize large geometry arrays; thread
  parallelization of thousands of tiny GEOS calls has poor scaling and would
  complicate deterministic ordering.
- **Density analysis**: grid construction is vectorized NumPy and is not a
  bottleneck; the stage is dominated by report/plot writing.
- **Figure generation**: subprocess-based scripts already write independent
  files; parallelizing them would complicate memory and logging for little
  benefit.

---

## 4. Major bottlenecks and how the architecture addresses them

| Bottleneck | Evidence | Optimization |
|---|---|---|
| Pandas `Series`/`.iloc` per building/group in the matching loop | Profiling: >70% of matching time on a 10k layout; `_wavg` alone ~53 s of 164 s in a 10k profile | Column-array row views, 1:1 group fast path, NumPy weighted means, no per-row DataFrame indexing |
| Many scalar Shapely calls per candidate | Candidate loop intersects each compared polygon separately | Vectorized bulk STRtree query + Shapely intersection/area/distance/covers over arrays |
| Threshold/metric arithmetic over millions of pairs | Element-wise numeric arrays | CPU Numba `pair_metrics_nb` with `prange`; NumPy fallback |
| Tile downloads / parsing | 421 CityJSON tiles; network + gzip/JSON + polygon construction | Threaded downloads with progress; optional ordered parallel parsing; sequential parsing is the measured-fast default |
| Repeated whole-run execution | Concise notebook ran everything in one cell | Stage functions + per-stage cells + `RunConfig` |

Measured results are in `PERFORMANCE.md`.

---

## 5. CPU-only guarantee

- No CUDA, cuDNN, Numba CUDA, CuPy, RAPIDS, GPU PyTorch/TensorFlow, or GPU
  execution backend is imported or required.
- Numba is used only through `numba.njit`/`numba.prange` (CPU).
- Parallelism uses `concurrent.futures` thread/process pools on the CPU.
- `requirements.txt` contains no GPU package; the notebook preflight cell audits
  it and fails if a GPU-specific dependency is introduced.
- `run_metadata.json` records software versions; the notebook reports
  `GPU used: False` and the Numba CPU status.

---

## 6. Reproducing and validating

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python validation/validate_optimizations.py
python validation/benchmark.py --side 100 --jobs 8
```

End-to-end output comparison on a fixed input:

```bash
python run_pipeline.py --out out_fast --work work_fast \
  --gba-file validation/data/GBA_synthetic.geojson \
  --bag-file validation/data/3DBAG_synthetic.geojson --jobs 4 --no-progress

python run_pipeline.py --out out_ref --work work_ref \
  --gba-file validation/data/GBA_synthetic.geojson \
  --bag-file validation/data/3DBAG_synthetic.geojson --engine reference --no-progress

python validation/compare_outputs.py out_ref out_fast
```

The reference and optimized runs produce identical GeoJSON, CSV, and density
outputs on the validation dataset; `run_metadata.json` differs only in
timestamps and absolute output paths.
