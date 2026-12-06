"""CPU-only acceleration helpers for the 3DBAG-GBA comparison pipeline.

Everything in this module runs on the CPU.  Numba is optional: when it is not
installed (or when ``GBA_3DBAG_NUMBA=0``), every kernel falls back to NumPy.
No CUDA, CuPy, RAPIDS, or GPU code path exists anywhere in this project.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

try:  # tqdm is already a project dependency
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

try:
    import numba
    from numba import njit, prange

    NUMBA_AVAILABLE = True
    NUMBA_VERSION = numba.__version__
except Exception:  # pragma: no cover - optional dependency
    numba = None
    NUMBA_AVAILABLE = False
    NUMBA_VERSION = None

    def njit(*args, **kwargs):
        def decorate(func):
            return func

        return decorate

    prange = range


ENABLE_NUMBA = os.environ.get("GBA_3DBAG_NUMBA", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)


def set_numba_enabled(enabled: bool) -> None:
    """Toggle the Numba path for the current process."""
    global ENABLE_NUMBA
    ENABLE_NUMBA = bool(enabled)


def numba_active() -> bool:
    return bool(NUMBA_AVAILABLE and ENABLE_NUMBA)


# ---------------------------------------------------------------------------
# Pair metrics kernel
# ---------------------------------------------------------------------------
# The geometry work (STRtree query, intersection, area) is done by GEOS through
# Shapely.  The numeric threshold/metric evaluation over the resulting arrays is
# pure element-wise arithmetic and is a good CPU Numba target: millions of
# candidates, no Python objects, deterministic IEEE-754 double operations.
# fastmath is deliberately disabled to preserve the reference results.

@njit(cache=True, parallel=True, fastmath=False)
def pair_metrics_nb(
    inter_area,
    ref_area,
    cmp_area,
    centroid_distance,
    ref_centroid_in_cmp,
    cmp_centroid_in_ref,
    min_intersection_area,
    pair_iou_min,
    containment_overlap_min,
    centroid_max_dist,
    centroid_min_iou,
):
    n = inter_area.size
    keep = np.zeros(n, dtype=np.bool_)
    iou = np.zeros(n, dtype=np.float64)
    precision = np.zeros(n, dtype=np.float64)
    recall = np.zeros(n, dtype=np.float64)
    f1 = np.zeros(n, dtype=np.float64)
    overlap_ref = np.zeros(n, dtype=np.float64)
    overlap_cmp = np.zeros(n, dtype=np.float64)
    overlap_max = np.zeros(n, dtype=np.float64)
    centroid_overlap = np.zeros(n, dtype=np.bool_)
    centroid_aux = np.zeros(n, dtype=np.bool_)
    for k in prange(n):
        ia = inter_area[k]
        ra = ref_area[k]
        ca = cmp_area[k]
        if not np.isfinite(ia) or ia < min_intersection_area:
            continue
        if ra <= 0.0 or ca <= 0.0:
            continue
        union_area = ra + ca - ia
        q = ia / union_area if union_area > 0.0 else 0.0
        ovr = ia / ra
        ovc = ia / ca
        om = ovr if ovr >= ovc else ovc
        co = bool(ref_centroid_in_cmp[k]) or bool(cmp_centroid_in_ref[k])
        aux = (
            centroid_distance[k] <= centroid_max_dist
            and co
            and q >= centroid_min_iou
        )
        iou[k] = q
        precision[k] = ovc
        recall[k] = ovr
        overlap_ref[k] = ovr
        overlap_cmp[k] = ovc
        overlap_max[k] = om
        centroid_overlap[k] = co
        centroid_aux[k] = aux
        f1[k] = 2.0 * ovc * ovr / (ovc + ovr) if (ovc + ovr) > 0.0 else 0.0
        keep[k] = (q >= pair_iou_min) or (om >= containment_overlap_min) or aux
    return (
        keep,
        iou,
        precision,
        recall,
        f1,
        overlap_ref,
        overlap_cmp,
        overlap_max,
        centroid_overlap,
        centroid_aux,
    )


def pair_metrics_numpy(
    inter_area,
    ref_area,
    cmp_area,
    centroid_distance,
    ref_centroid_in_cmp,
    cmp_centroid_in_ref,
    min_intersection_area,
    pair_iou_min,
    containment_overlap_min,
    centroid_max_dist,
    centroid_min_iou,
):
    """NumPy fallback with exactly the same arithmetic as the Numba kernel."""
    inter_area = np.asarray(inter_area, dtype=np.float64)
    ref_area = np.asarray(ref_area, dtype=np.float64)
    cmp_area = np.asarray(cmp_area, dtype=np.float64)
    centroid_distance = np.asarray(centroid_distance, dtype=np.float64)
    ref_centroid_in_cmp = np.asarray(ref_centroid_in_cmp, dtype=bool)
    cmp_centroid_in_ref = np.asarray(cmp_centroid_in_ref, dtype=bool)

    valid = (
        np.isfinite(inter_area)
        & (inter_area >= min_intersection_area)
        & (ref_area > 0.0)
        & (cmp_area > 0.0)
    )
    iou = np.zeros(inter_area.size, dtype=np.float64)
    precision = np.zeros(inter_area.size, dtype=np.float64)
    recall = np.zeros(inter_area.size, dtype=np.float64)
    f1 = np.zeros(inter_area.size, dtype=np.float64)
    overlap_ref = np.zeros(inter_area.size, dtype=np.float64)
    overlap_cmp = np.zeros(inter_area.size, dtype=np.float64)
    overlap_max = np.zeros(inter_area.size, dtype=np.float64)
    centroid_overlap = ref_centroid_in_cmp | cmp_centroid_in_ref

    ia = inter_area[valid]
    ra = ref_area[valid]
    ca = cmp_area[valid]
    union_area = ra + ca - ia
    q = np.divide(ia, union_area, out=np.zeros_like(ia), where=union_area > 0.0)
    ovr = ia / ra
    ovc = ia / ca
    iou[valid] = q
    precision[valid] = ovc
    recall[valid] = ovr
    overlap_ref[valid] = ovr
    overlap_cmp[valid] = ovc
    overlap_max[valid] = np.maximum(ovr, ovc)
    denom = ovc + ovr
    f1[valid] = np.divide(2.0 * ovc * ovr, denom, out=np.zeros_like(denom), where=denom > 0.0)
    centroid_aux = (
        (centroid_distance <= centroid_max_dist)
        & centroid_overlap
        & (iou >= centroid_min_iou)
    )
    keep = (iou >= pair_iou_min) | (overlap_max >= containment_overlap_min) | centroid_aux
    return (
        keep,
        iou,
        precision,
        recall,
        f1,
        overlap_ref,
        overlap_cmp,
        overlap_max,
        centroid_overlap,
        centroid_aux,
    )


def compute_pair_metrics(*args):
    """Dispatch to the CPU Numba kernel when available, else NumPy."""
    if numba_active():
        return pair_metrics_nb(*args)
    return pair_metrics_numpy(*args)


# ---------------------------------------------------------------------------
# Ordered parallel map with real completed-work progress
# ---------------------------------------------------------------------------


def _progress(iterable, total, desc, unit, enabled):
    if enabled and tqdm is not None:
        return tqdm(iterable, total=total, desc=desc, unit=unit, smoothing=0.1)
    return iterable


def parallel_map(
    func,
    items,
    n_jobs=1,
    backend="threads",
    desc="parallel",
    unit="task",
    enabled=True,
):
    """Run ``func`` over ``items`` and return results in input order.

    * ``n_jobs <= 1`` runs sequentially (safe fallback).
    * ``backend='threads'`` is used for Shapely/GEOS and I/O work, which
      releases the GIL and avoids pickling large geometry arrays.
    * ``backend='processes'`` is used for pure-Python CPU work; functions and
      arguments must be picklable.

    A worker exception is re-raised with the failing item index, so a failed
    task never disappears silently.  Progress counts completed items, not
    submitted ones.
    """
    items = list(items)
    total = len(items)
    if total == 0:
        return []
    if n_jobs is None:
        n_jobs = 1
    n_jobs = max(1, int(n_jobs))
    backend = (backend or "threads").lower()
    if backend not in ("threads", "processes"):
        raise ValueError("backend must be 'threads' or 'processes'")

    if n_jobs == 1 or total == 1:
        results = []
        for position, item in enumerate(
            _progress(items, total, desc, unit, enabled), start=0
        ):
            try:
                results.append(func(item))
            except Exception as exc:
                raise RuntimeError(
                    f"{desc}: task {position + 1}/{total} failed: {exc}"
                ) from exc
        return results

    executor_cls = ThreadPoolExecutor if backend == "threads" else ProcessPoolExecutor
    results = [None] * total
    try:
        with executor_cls(max_workers=n_jobs) as pool:
            futures = {
                pool.submit(func, item): position
                for position, item in enumerate(items)
            }
            progress = (
                tqdm(total=total, desc=desc, unit=unit, smoothing=0.1)
                if enabled and tqdm is not None
                else None
            )
            try:
                for future in as_completed(futures):
                    position = futures[future]
                    try:
                        results[position] = future.result()
                    except Exception as exc:
                        raise RuntimeError(
                            f"{desc}: task {position + 1}/{total} failed: {exc}"
                        ) from exc
                    if progress is not None:
                        progress.update(1)
            finally:
                if progress is not None:
                    progress.close()
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"{desc}: parallel execution failed: {exc}") from exc
    return results


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def cpu_info() -> dict:
    """Return CPU-only runtime facts used by the notebook and metadata."""
    info = {
        "logical_cpus": os.cpu_count(),
        "numba_available": NUMBA_AVAILABLE,
        "numba_version": NUMBA_VERSION,
        "numba_enabled": numba_active(),
        "gpu_used": False,
    }
    try:
        import psutil  # optional, not in requirements

        info["physical_cpus"] = psutil.cpu_count(logical=False)
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        info["physical_cpus"] = None
        info["ram_total_gb"] = None
    return info


def format_seconds(seconds: float) -> str:
    seconds = float(seconds)
    if not math.isfinite(seconds):
        return "n/a"
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)} min {sec:.1f} s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours} h {minutes} min {sec:.0f} s"
