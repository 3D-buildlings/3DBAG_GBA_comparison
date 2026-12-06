"""Reproducible CPU benchmarks for the matching engine and Numba kernel.

Run with::

    python validation/benchmark.py --side 100

The benchmark uses a deterministic synthetic city grid, runs the original
reference engine and the optimized engine on the same input, verifies exact
equality, and writes ``validation/results/benchmark.json`` plus a Markdown
summary.  Numba compile/JIT time is measured separately from warm execution.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_DIR = Path(__file__).resolve().parent
for candidate in (ROOT, VALIDATION_DIR):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import pipeline_accel  # noqa: E402
import pipeline_lib as p  # noqa: E402
from validate_optimizations import compare_results, grid_frames  # noqa: E402


def _timed_compare(ref, cmp, **kwargs):
    started = time.perf_counter()
    result = p.compare_datasets(ref, cmp, "BENCH", height_mode="50p", **kwargs)
    elapsed = time.perf_counter() - started
    return result, elapsed


def _peak_memory(ref, cmp, **kwargs):
    """Peak Python allocations for a smaller run (tracemalloc skews timing)."""
    tracemalloc.start()
    try:
        p.compare_datasets(ref, cmp, "MEM", height_mode="50p", **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / (1024 * 1024)


def numba_microbenchmark(n=200_000, repeats=3):
    """Separate Numba compile/cache-load from warm kernel execution."""
    rng = np.random.default_rng(42)
    inter = rng.uniform(1.0, 100.0, n)
    ref_area = np.full(n, 100.0)
    cmp_area = np.full(n, 100.0)
    distance = rng.uniform(0.0, 20.0, n)
    ref_in = rng.random(n) > 0.5
    cmp_in = rng.random(n) > 0.5
    args = (
        inter,
        ref_area,
        cmp_area,
        distance,
        ref_in,
        cmp_in,
        p.MIN_INTERSECTION_AREA_M2,
        p.PAIR_IOU_MIN,
        p.CONTAINMENT_OVERLAP_MIN,
        p.CENTROID_MAX_DIST_M,
        p.CENTROID_MIN_IOU,
    )
    result = {"available": pipeline_accel.NUMBA_AVAILABLE, "n_pairs": n}
    warm_min = None
    if pipeline_accel.NUMBA_AVAILABLE:
        started = time.perf_counter()
        pipeline_accel.pair_metrics_nb(*args)
        result["first_call_s"] = round(time.perf_counter() - started, 4)
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            pipeline_accel.pair_metrics_nb(*args)
            samples.append(time.perf_counter() - started)
        warm_min = min(samples)
        result["warm_min_s"] = round(warm_min, 6)
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        pipeline_accel.pair_metrics_numpy(*args)
        samples.append(time.perf_counter() - started)
    numpy_min = min(samples)
    result["numpy_min_s"] = round(numpy_min, 6)
    if warm_min:
        result["warm_speedup"] = round(numpy_min / warm_min, 2)
    return result


def run(side=100, parallel_jobs=8):
    ref, cmp = grid_frames(side, side)
    n = len(ref)
    results = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
        "n_buildings": n,
        "engine_results": {},
        "numba": {},
    }

    # Warm the JIT/cache before timing the optimized runs.
    if pipeline_accel.NUMBA_AVAILABLE:
        p.compare_datasets(
            grid_frames(6, 6)[0],
            grid_frames(6, 6)[1],
            "WARM",
            engine="fast",
        )

    reference, reference_time = _timed_compare(ref, cmp, engine="reference")
    results["engine_results"]["reference"] = {
        "seconds": round(reference_time, 3),
    }

    fast, fast_time = _timed_compare(
        ref, cmp, engine="fast", pair_engine="vectorized", n_jobs=1
    )
    results["engine_results"]["fast_sequential"] = {
        "seconds": round(fast_time, 3),
        "speedup_vs_reference": round(reference_time / fast_time, 2),
    }

    parallel, parallel_time = _timed_compare(
        ref,
        cmp,
        engine="fast",
        pair_engine="vectorized",
        n_jobs=parallel_jobs,
    )
    results["engine_results"]["fast_parallel"] = {
        "seconds": round(parallel_time, 3),
        "jobs": parallel_jobs,
        "speedup_vs_reference": round(reference_time / parallel_time, 2),
        "speedup_vs_fast_sequential": round(fast_time / parallel_time, 2),
    }

    # Memory is measured separately on a smaller layout because tracemalloc
    # significantly slows execution and would distort the timings above.
    small_ref, small_cmp = grid_frames(min(40, side), min(40, side))
    memory = {
        "n_buildings": len(small_ref),
        "reference_peak_mb": round(
            _peak_memory(small_ref, small_cmp, engine="reference"), 1
        ),
        "fast_peak_mb": round(
            _peak_memory(small_ref, small_cmp, engine="fast", n_jobs=1), 1
        ),
    }
    results["memory"] = memory

    failures = []
    compare_results(reference, fast, "fast-sequential", failures)
    compare_results(reference, parallel, f"fast-{parallel_jobs}-threads", failures)
    results["equivalence"] = "PASS" if not failures else "FAIL"
    results["equivalence_failures"] = failures
    results["numba"] = numba_microbenchmark()

    out_dir = ROOT / "validation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (out_dir / "benchmark.md").write_text(render_markdown(results), encoding="utf-8")
    print(render_markdown(results))
    return 0 if not failures else 1


def render_markdown(results):
    er = results["engine_results"]
    lines = [
        "# Matching-engine benchmark",
        "",
        f"- Generated: {results['generated_utc']}",
        f"- Python {results['python']} on {results['platform']}",
        f"- Logical CPUs: {results['cpu_count']}",
        f"- Buildings per dataset: {results['n_buildings']:,}",
        "",
        "| engine | seconds | speed-up vs reference |",
        "|---|---:|---:|",
        f"| reference (original) | {er['reference']['seconds']:.3f} | 1.00x |",
        f"| fast, sequential | {er['fast_sequential']['seconds']:.3f} | "
        f"{er['fast_sequential']['speedup_vs_reference']:.2f}x |",
        f"| fast, {er['fast_parallel']['jobs']} threads | "
        f"{er['fast_parallel']['seconds']:.3f} | "
        f"{er['fast_parallel']['speedup_vs_reference']:.2f}x |",
        "",
        f"Optimized vs reference equivalence: **{results['equivalence']}**",
        "",
        "## Peak Python memory (separate smaller run)",
        "",
        f"- Buildings: {results['memory']['n_buildings']:,} per dataset",
        f"- Reference engine: {results['memory']['reference_peak_mb']:.1f} MB",
        f"- Optimized engine: {results['memory']['fast_peak_mb']:.1f} MB",
        "",
        "## Numba pair-metric kernel",
        "",
        f"- Numba available: {results['numba']['available']}",
        f"- Candidate pairs: {results['numba']['n_pairs']:,}",
    ]
    if "first_call_s" in results["numba"]:
        lines += [
            f"- First call (JIT compile or cache load): {results['numba']['first_call_s']:.4f} s",
            f"- Warm Numba execution: {results['numba']['warm_min_s']:.4f} s",
            f"- NumPy fallback: {results['numba']['numpy_min_s']:.4f} s",
            f"- Warm kernel speed-up: {results['numba']['warm_speedup']:.2f}x",
        ]
    else:
        lines.append(f"- NumPy fallback: {results['numba']['numpy_min_s']:.4f} s")
    lines += [
        "",
        "The benchmark measures a synthetic regular city grid; real-data timings",
        "depend on geometry complexity, overlaps, and storage speed.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    sys.exit(run(side=args.side, parallel_jobs=args.jobs))
