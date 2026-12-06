# Performance, optimization, and validation report

All measurements below were produced in this repository on the same machine.
They are real measurements, not estimates. The synthetic layouts are
deterministic and deliberately regular; real 3DBAG/GBA data has more complex
geometries and more overlaps, so absolute times will differ.

**Environment**

| Item | Value |
|---|---|
| CPU | 12 logical cores |
| RAM | 25.3 GB |
| OS | Windows 11 (10.0.26100) |
| Python | 3.14.6 |
| NumPy | 2.4.6 |
| pandas | 3.0.3 |
| GeoPandas | 1.2.0 |
| Shapely | 2.1.2 |
| Numba | 0.65.1 |
| tqdm | 4.68.2 |

All processing is CPU-only. No GPU was used or required.

---

## 1. Bottleneck analysis before optimizing

A 10,000-building synthetic layout was run through the original
`pipeline_lib.compare_datasets`. Wall time was **73.2 s** and a `cProfile`
run (164 s under profiling) showed the following cumulative costs:

| Function / area | Cumulative time | Share of profiled run |
|---|---:|---:|
| pandas indexing and Series construction inside the group loop | ~120 s | >70% |
| `_wavg` (creates two pandas Series per group) | 53.3 s | ~32% |
| `_ref_base` / `_cmp_base` (one `Series` per record) | ~20 s | ~12% |
| Shapely/GEOS geometry operations | ~10 s | ~6% |

The important conclusion: for this dataset, **GEOS was not the bottleneck**;
Python/pandas per-row bookkeeping was. The original `_wavg` creates a
`pd.Series` twice per group, and the record builders do `DataFrame.iloc[i]` per
building. With ~470k groups, that is millions of pandas objects.

This guided the optimization: remove per-row pandas indexing and repeated
DataFrame lookups, add a 1:1 fast path, vectorize Shapely calls, and evaluate
pair thresholds with a CPU kernel.

---

## 2. Matching-engine benchmark

Command:

```bash
python validation/benchmark.py --side 100 --jobs 8
```

Input: 10,000 reference × 10,000 compared synthetic buildings (regular grid,
one overlap pair per building). Outputs were checked for exact equality against
the reference engine.

| Engine | Time | Speed-up vs reference |
|---|---:|---:|
| Reference (original implementation) | 74.983 s | 1.00× |
| Fast, sequential (`n_jobs=1`) | 2.130 s | **35.20×** |
| Fast, 8 threads | 1.076 s | **69.69×** |

Parallel speed-up over the optimized sequential run: **1.98×** on 8 threads.
The remaining serial part is the union-find/group/record construction, which is
intentionally sequential.

### 2.1 Peak Python memory

Measured separately on 1,600 buildings because `tracemalloc` distorts timing:

| Engine | Peak Python allocations |
|---|---:|
| Reference | 15.9 MB |
| Optimized | 15.8 MB |

The optimized engine does not increase peak Python memory. Geometry memory
inside GEOS is not tracked by `tracemalloc`; both engines hold the same
`ref`/`cmp` frames and the same output records.

### 2.2 Numba pair-metric kernel

200,000 candidate pairs, three warm repetitions:

| Measurement | Time |
|---|---:|
| First call (JIT cache load in this run) | 0.0029 s |
| Warm Numba execution | 0.0031 s |
| NumPy fallback | 0.0121 s |
| Warm kernel speed-up | **3.90×** |

A clean first compile (empty Numba cache) costs roughly 1–2 s; it is paid once
per process and cached on disk. The benchmark reports the compile/cache-load
time separately from warm execution so the two are not conflated.

---

## 3. What was optimized

### 3.1 Eliminating pandas per-row work

The optimized `compare_datasets`:

- reads rows through `_ColumnRow` views over column arrays instead of
  `DataFrame.iloc[i]`;
- extracts numeric height/area columns once as NumPy arrays;
- computes weighted group heights with NumPy (`_weighted_mean_arrays`) and a
  scalar fast path for one-value groups (`_weighted_mean_one`);
- caches geometry arrays, centroids, areas, and identifier arrays;
- uses a **1:1 group fast path**: a group with one reference and one compared
  polygon needs no `unary_union` and no second intersection; its group IoU,
  precision, recall, and F1 are the single pair's values, with the F1 formula
  recomputed exactly as before;
- keeps the original group ordering, pair ordering, group IDs, record fields,
  and metric definitions.

### 3.2 Vectorized candidate generation

For each chunk of compared polygons, the optimized candidate builder:

1. performs one bulk `STRtree.query` for the chunk;
2. computes intersections, areas, centroid distances, and `covers` with
   vectorized Shapely ufuncs over all candidate pairs;
3. evaluates thresholds and metrics with the CPU kernel;
4. sorts by `(compared index, tree index)` to preserve the reference pair order.

The scalar path is retained and is selected automatically for very small
datasets (`< 512` compared polygons) where vectorization overhead dominates.
The reference path (`engine="reference"`) is retained verbatim.

### 3.3 Parallel candidate generation

Compared-polygon chunks are independent. With `n_jobs > 1`, a thread pool
processes chunks and results are concatenated in chunk order. This preserves
determinism and avoids pickling hundreds of thousands of Shapely geometries.
Measured parallel speed-up on 10,000 buildings: **1.98×** with 8 threads on a
12-core CPU; the serial group/record phase bounds further scaling.

### 3.4 Progress and I/O

- 3DBAG tile downloads: thread pool with `tqdm` completed-tile progress.
- 3DBAG WFS download: progress per completed tile, resume support unchanged.
- CityJSON parsing (`parse_3dbag`, `parse_3dbag_parts`): optional ordered
  `parallel_map` over tiles (`PARSE_JOBS`), threads by default, processes
  configurable. The default is **sequential** (`PARSE_JOBS=1`) because a
  12-tile measurement showed threads at 11.44 s versus 8.47 s sequential, and a
  Windows process pool failed to start in this environment. The parallel API is
  retained for platforms where it is beneficial.
- GBA tile fetching: progress per completed tile, cache reuse unchanged.
- pand API lookups: progress per completed cell.
- Matching: progress per completed compared-polygon chunk (sequential) or
  completed chunk (parallel); group metrics and FN/FP passes also report
  completed work.

---

## 4. Parallelized stages

| Stage | Parallelism | Notes |
|---|---|---|
| 3DBAG tile downloads | Thread pool (`DOWNLOAD_THREADS`) | I/O-bound; already existed, now with progress |
| CityJSON tile parsing | Optional ordered thread/process map (`PARSE_JOBS`); default sequential | Independent tiles, but measured thread overhead was higher than sequential parsing (11.44 s vs 8.47 s for 12 tiles); process pools were unreliable on this Windows setup |
| Matching candidate generation | Thread pool over disjoint chunks (`N_JOBS`) | GEOS releases the GIL; ordered concatenation |
| GBA tile fetching | Sequential | Live viewer-session protocol and rate-limit risk; cached per tile |
| Group metrics | Sequential | Shared geometries; serialization would dominate |
| Density analysis | Sequential | Vectorized NumPy already fast; not the bottleneck |
| Figures | Sequential subprocesses | Independent files; parallelizing adds little |

`N_JOBS=1` is a fully sequential fallback everywhere.

---

## 5. Numba functions

| Function | Decorator | Used for |
|---|---|---|
| `pipeline_accel.pair_metrics_nb` | `@njit(cache=True, parallel=True, fastmath=False)` | IoU/precision/recall/F1/containment/centroid threshold evaluation over candidate-pair arrays |
| `pipeline_accel.pair_metrics_numpy` | — (fallback) | Same formulas when Numba is absent or disabled |

Why nothing else uses Numba:

- Shapely/GeoPandas geometry operations are native GEOS C/C++ and cannot be
  JIT-compiled by Numba; rewriting them would be slower and risk correctness.
- Union-find and record construction operate on Python objects; Numba does not
  support them efficiently.
- Density grid indexing, percentile computation, and weighted means are already
  vectorized NumPy and are not hotspots.
- Applying Numba to pandas/Shapely objects is unsupported.

---

## 6. Validation results

### 6.1 Exact equivalence, mixed cases

`validation/validate_optimizations.py` builds 13 reference / 12 compared
buildings covering:

- 1:1 match;
- many-to-one (2 references, 1 compared);
- one-to-many (1 reference, 2 compared);
- many-to-many (2 references, 2 compared);
- false negative;
- false positive;
- containment-only match (IoU 0.04, containment 1.0);
- disjoint buildings;
- missing, zero, and negative heights.

Results: reference vs fast/scalar, fast/vectorized, and fast with
`height_mode="max"` are **exactly equal** for all counts, main records,
false-positive records, groups, and candidate pairs.

### 6.2 Exact equivalence, grid and parallel

1,600-building grid (vectorized path) and 900-building grid (parallel path):
reference vs optimized outputs are exactly equal, including group IDs and
geometry. Parallel (`n_jobs=4`) is deterministic and equal to sequential.

### 6.3 End-to-end output equivalence

The synthetic local dataset (`validation/data/`) was run end-to-end twice:

```bash
python run_pipeline.py --out out_fast --work work_fast \
  --gba-file validation/data/GBA_synthetic.geojson \
  --bag-file validation/data/3DBAG_synthetic.geojson --jobs 4 --no-progress

python run_pipeline.py --out out_ref --work work_ref \
  --gba-file validation/data/GBA_synthetic.geojson \
  --bag-file validation/data/3DBAG_synthetic.geojson --engine reference --no-progress

python validation/compare_outputs.py out_ref out_fast
```

All compared outputs were identical:

- `GBA_vs_3DBAG.geojson` (483 features)
- `GBA_vs_3DBAG_false_positives.geojson` (1 feature)
- `raw/3DBAG_Amsterdam_Utrecht_lod12_clean.geojson` (483)
- `raw/GBA_Amsterdam_Utrecht_lod12_clean.geojson` (485)
- `raw/GBA_Amsterdam_Utrecht_raw.geojson` (485)
- `comparison_summary.csv`, `comparison_category_breakdown.csv`
- `GBA_vs_3DBAG_structural_groups.csv` (21 groups)
- `density_accuracy_summary.csv`, `grid_size_sensitivity.csv`,
  `density_distribution_by_grid.csv`
- `run_metadata.json` core fields (mode, counts, definitions, thresholds,
  cities, notes)

Both runs reported: 471 matched references, 12 false negatives, 1 false
positive, height MAE 1.0376 m, RMSE 1.3065 m, MAPE 7.147%.

### 6.4 Test suite

```bash
python -m pytest -q
```

**45 passed** (40 original tests + 5 new equivalence/config/download-guard
tests), typically
~15–40 s depending on whether the Numba cache is warm.

### 6.5 Notebook execution

The refactored notebook was executed end-to-end with
`jupyter nbconvert --execute` on the synthetic local dataset:

- all 21 code cells executed, no errors;
- matching invariants and output manifest checks passed;
- the equivalence validation cell passed;
- CPU-only audit passed.

Stage timings on the 483-building validation run (overhead-dominated, not a
performance benchmark):

| Stage | Time |
|---|---:|
| GBA input | 0.22 s |
| 3DBAG input | 0.54 s |
| Matching | 0.81 s |
| Comparison tables | 0.18 s |
| Density analysis | 1.82 s |
| Metadata | 0.11 s |
| Archives | 0.06 s |

---

## 7. Remaining limitations

- The headline speed-ups are for a regular synthetic grid. Real data has larger
  candidate counts, complex multipolygons, and more structural groups; the
  optimized engine still removes the same pandas overhead, but the ratio will
  differ. Run `validation/benchmark.py` on a real sample for a project-specific
  number.
- Parallel candidate generation uses threads. If GEOS does not release the GIL
  effectively on a platform, the parallel gain will be smaller.
- Group metrics and record construction remain sequential; they bound the
  speed-up at high thread counts.
- Online mode depends on live WFS services and network speed; exact
  reproduction of a published run requires fixed local inputs.
- Numba compilation is a one-time cost per process; the first run after clearing
  the Numba cache is slower.
- Figure generation for the paper's fixed matching examples only succeeds on the
  paper dataset. The notebook reports this explicitly when
  `FIGURES_STRICT=False`; the comparison and density outputs are unaffected.
- `tracemalloc` memory numbers cover Python allocations, not GEOS/Native
  allocations.
