"""Strict equivalence validation for the optimized matching engine.

Run with::

    python validation/validate_optimizations.py

The script builds deterministic synthetic building layouts (including 1:1,
many-to-one, one-to-many, many-to-many, false-negative, false-positive, and
threshold edge cases), runs the original reference engine and the optimized
engine, and compares every output table, pair record, count, and geometry
exactly.  It exits non-zero on any difference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pipeline_lib as p  # noqa: E402

B = 100000.0
Y = 400000.0


def _ref_frame(rows):
    n = len(rows)
    ids = [r[0] for r in rows]
    heights = [r[2] for r in rows]
    return gpd.GeoDataFrame(
        {
            "ref_id": ids,
            "ref_bag_id": ids,
            "ref_source": "3DBAG",
            "height_3dbag_m": heights,
            "height_3dbag_50p_m": heights,
            "height_3dbag_max_m": [None if h is None else h + 1 for h in heights],
            "height_3dbag_definition": "site",
            "height_3dbag_max_definition": "max",
            "h_roof50_3dbag_m": [None if h is None else h + 5 for h in heights],
            "h_roofmax_3dbag_m": [None if h is None else h + 6 for h in heights],
            "h_ground_3dbag_m": [5.0] * n,
            "h_nok_3dbag_m": [None] * n,
            "ref_area_m2": [r[1].area for r in rows],
            "city": ["Amsterdam"] * n,
        },
        geometry=[r[1] for r in rows],
        crs=p.WORK_CRS,
    )


def _cmp_frame(rows):
    n = len(rows)
    ids = [r[0] for r in rows]
    heights = [r[2] for r in rows]
    return gpd.GeoDataFrame(
        {
            "cmp_id": ids,
            "cmp_source_id": ids,
            "cmp_source": "GBA",
            "height_compared_m": heights,
            "height_compared_50p_m": heights,
            "height_compared_max_m": heights,
            "height_compared_method": "gba",
            "height_compared_definition": "gba",
            "h_roof50_cmp_m": [None] * n,
            "h_ground_cmp_m": [None] * n,
            "h_roof70_cmp_m": [None] * n,
            "h_roofmax_cmp_m": [None] * n,
            "year_built_cmp": [None] * n,
            "status_cmp": [None] * n,
            "n_parts_cmp": [1] * n,
            "gba_source": [None] * n,
            "gba_var": [None] * n,
            "cmp_area_m2": [r[1].area for r in rows],
            "city": ["Amsterdam"] * n,
        },
        geometry=[r[1] for r in rows],
        crs=p.WORK_CRS,
    )


def mixed_frames(stride=80.0):
    """Small layout covering every matching category and metric edge case."""
    ref_rows = []
    cmp_rows = []
    x = B
    ref_rows.append(("A_R", box(x, Y, x + 10, Y + 10), 12.0))
    cmp_rows.append(("A_C", box(x + 1, Y, x + 11, Y + 10), 13.5))
    x += stride
    ref_rows.append(("B_R1", box(x, Y, x + 10, Y + 10), 10.0))
    ref_rows.append(("B_R2", box(x + 10, Y, x + 20, Y + 10), 20.0))
    cmp_rows.append(("B_C", box(x, Y, x + 20, Y + 10), 16.0))
    x += stride
    ref_rows.append(("C_R", box(x, Y, x + 20, Y + 10), 15.0))
    cmp_rows.append(("C_C1", box(x, Y, x + 10, Y + 10), 14.0))
    cmp_rows.append(("C_C2", box(x + 10, Y, x + 20, Y + 10), 16.0))
    x += stride
    ref_rows.append(("D_R1", box(x, Y, x + 10, Y + 10), 9.0))
    ref_rows.append(("D_R2", box(x + 8, Y, x + 18, Y + 10), 19.0))
    cmp_rows.append(("D_C1", box(x + 1, Y, x + 11, Y + 10), 10.0))
    cmp_rows.append(("D_C2", box(x + 9, Y, x + 19, Y + 10), 21.0))
    x += stride
    ref_rows.append(("E_R", box(x, Y, x + 10, Y + 10), None))
    x += stride
    cmp_rows.append(("F_C", box(x, Y, x + 10, Y + 10), 7.0))
    x += stride
    ref_rows.append(("G_R", box(x, Y, x + 10, Y + 10), 12.0))
    cmp_rows.append(("G_C", box(x + 4, Y + 4, x + 6, Y + 6), 9.0))
    x += stride
    ref_rows.append(("H_R", box(x, Y, x + 10, Y + 10), 11.0))
    cmp_rows.append(("H_C", box(x + 30, Y, x + 40, Y + 10), 12.0))
    x += stride
    ref_rows.append(("I_R", box(x, Y, x + 10, Y + 10), 0.0))
    cmp_rows.append(("I_C", box(x + 1, Y, x + 11, Y + 10), -2.0))
    x += stride
    ref_rows.append(("J_R1", box(x, Y, x + 10, Y + 10), 10.0))
    ref_rows.append(("J_R2", box(x + 10, Y, x + 20, Y + 10), 20.0))
    cmp_rows.append(("J_C", box(x, Y, x + 20, Y + 10), None))
    x += stride
    ref_rows.append(("K_R", box(x, Y, x + 10, Y + 10), 8.0))
    cmp_rows.append(("K_C", box(x + 13, Y, x + 23, Y + 10), 9.0))
    return _ref_frame(ref_rows), _cmp_frame(cmp_rows)


def grid_frames(nx, ny, dx=14.0, dy=14.0, offset=0.7):
    """Regular grid used to exercise the vectorized / parallel candidate path."""
    xs = np.arange(nx) * dx + B
    ys = np.arange(ny) * dy + Y
    ref_geoms = []
    cmp_geoms = []
    ids = []
    counter = 0
    for x in xs:
        for y in ys:
            ref_geoms.append(box(x, y, x + 10.0, y + 10.0))
            cmp_geoms.append(
                box(x + offset, y + offset, x + 10.0 + offset, y + 10.0 + offset)
            )
            ids.append(f"B{counter:07d}")
            counter += 1
    n = len(ids)
    ref = gpd.GeoDataFrame(
        {
            "ref_id": ids,
            "ref_bag_id": ids,
            "ref_source": "3DBAG",
            "height_3dbag_m": np.linspace(5, 30, n),
            "height_3dbag_50p_m": np.linspace(5, 30, n),
            "height_3dbag_max_m": np.linspace(6, 31, n),
            "height_3dbag_definition": "site",
            "height_3dbag_max_definition": "max",
            "h_roof50_3dbag_m": np.linspace(10, 35, n),
            "h_roofmax_3dbag_m": np.linspace(11, 36, n),
            "h_ground_3dbag_m": np.full(n, 5.0),
            "h_nok_3dbag_m": np.full(n, np.nan),
            "ref_area_m2": np.full(n, 100.0),
            "city": "Amsterdam",
        },
        geometry=ref_geoms,
        crs=p.WORK_CRS,
    )
    cmp = gpd.GeoDataFrame(
        {
            "cmp_id": [f"G{i}" for i in ids],
            "cmp_source_id": ids,
            "cmp_source": "GBA",
            "height_compared_m": np.linspace(6, 31, n),
            "height_compared_50p_m": np.linspace(6, 31, n),
            "height_compared_max_m": np.linspace(7, 32, n),
            "height_compared_method": "gba",
            "height_compared_definition": "gba",
            "h_roof50_cmp_m": np.full(n, np.nan),
            "h_ground_cmp_m": np.full(n, np.nan),
            "h_roof70_cmp_m": np.full(n, np.nan),
            "h_roofmax_cmp_m": np.full(n, np.nan),
            "year_built_cmp": np.nan,
            "status_cmp": np.nan,
            "n_parts_cmp": 1,
            "gba_source": None,
            "gba_var": np.nan,
            "cmp_area_m2": np.full(n, 100.0),
            "city": "Amsterdam",
        },
        geometry=cmp_geoms,
        crs=p.WORK_CRS,
    )
    return ref, cmp


def compare_results(reference, optimized, label, failures):
    """Compare two compare_datasets results exactly; append failures."""
    ok = True
    if reference["counts"] != optimized["counts"]:
        ok = False
        failures.append(f"{label}: counts differ")
        for key in sorted(set(reference["counts"]) | set(optimized["counts"])):
            if reference["counts"].get(key) != optimized["counts"].get(key):
                failures.append(
                    f"  {key}: reference={reference['counts'].get(key)!r} "
                    f"optimized={optimized['counts'].get(key)!r}"
                )
    for name in ("main", "false_positives", "groups"):
        a = reference[name]
        b = optimized[name]
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            ok = False
            failures.append(f"{label}: {name} shape/columns differ")
            continue
        try:
            pd.testing.assert_frame_equal(
                pd.DataFrame(a.drop(columns="geometry", errors="ignore")),
                pd.DataFrame(b.drop(columns="geometry", errors="ignore")),
                check_dtype=False,
                check_exact=True,
            )
            if "geometry" in a.columns:
                import shapely

                if not bool(shapely.equals(a.geometry.values, b.geometry.values).all()):
                    raise AssertionError("geometry differs")
        except AssertionError as exc:
            ok = False
            failures.append(f"{label}: {name} differs: {str(exc)[:500]}")
    if reference["pairs"] != optimized["pairs"]:
        ok = False
        failures.append(f"{label}: candidate pair list differs")
    print(f"  {label}: {'OK' if ok else 'FAILED'}")
    return ok


def run_suite(grid_side=40, include_parallel=True):
    failures = []
    print("1. Mixed structural / metric cases")
    ref, cmp = mixed_frames()
    reference = p.compare_datasets(ref, cmp, "MIX", engine="reference")
    for pair_engine in ("scalar", "vectorized"):
        optimized = p.compare_datasets(
            ref, cmp, "MIX", engine="fast", pair_engine=pair_engine
        )
        compare_results(reference, optimized, f"fast/{pair_engine}", failures)
    max_reference = p.compare_datasets(
        ref, cmp, "MIX_MAX", height_mode="max", engine="reference"
    )
    max_optimized = p.compare_datasets(
        ref, cmp, "MIX_MAX", height_mode="max", engine="fast", pair_engine="scalar"
    )
    compare_results(max_reference, max_optimized, "fast/max-height", failures)

    print(f"2. Grid {grid_side}x{grid_side} (vectorized + parallel)")
    ref, cmp = grid_frames(grid_side, grid_side)
    reference = p.compare_datasets(ref, cmp, "GRID", engine="reference")
    optimized = p.compare_datasets(
        ref, cmp, "GRID", engine="fast", pair_engine="vectorized", n_jobs=1
    )
    compare_results(reference, optimized, "fast/vectorized", failures)
    if include_parallel:
        parallel = p.compare_datasets(
            ref, cmp, "GRID", engine="fast", pair_engine="vectorized", n_jobs=4
        )
        compare_results(reference, parallel, "fast/vectorized/4-threads", failures)

    print()
    if failures:
        print("VALIDATION FAILED")
        for failure in failures:
            print(" -", failure)
        return 1
    print("VALIDATION PASSED: optimized results are exactly equal to the reference.")
    return 0


if __name__ == "__main__":
    side = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    sys.exit(run_suite(grid_side=side))
