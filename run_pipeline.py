#!/usr/bin/env python3
"""Reproduce the GBA vs 3DBAG (Amsterdam + Utrecht) deliverables.

The pipeline automatically chooses Local Input Mode or Online Mode:
1. in Online Mode, downloads all 3DBAG BuildingParts from the BAG3D:lod12 WFS,
   joins 3D LoD1.2 heights from the pinned CityJSON tiles, and fetches the GBA
   LoD1 footprints from the viewer WFS;
2. in Local Input Mode, reads and validates both datasets from local files;
3. builds the GBA / 3DBAG clean and raw GeoJSON deliverables;
4. runs the GBA vs 3DBAG comparison and writes all summary files and zips;
5. runs the density-stratified low/medium/high accuracy analysis.

All outputs are written under --out (for Colab, point this to Google Drive).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import requests
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.ops import unary_union

try:  # tqdm is a project dependency; keep the module importable without it.
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from pipeline_accel import parallel_map

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import pipeline_lib as p  # noqa: E402
import input_sources as inputs  # noqa: E402

CITIES = {
    "amsterdam": (4.728, 52.278, 5.079, 52.431),
    "utrecht": (5.0, 52.03, 5.18, 52.14),
}
CITY_LABEL = {"amsterdam": "Amsterdam", "utrecht": "Utrecht"}
TDBAG_VERSION = "v20250903"
TDBAG_RELEASE = "v2025.09.03"
TILE_INDEX_URL = f"https://data.3dbag.nl/{TDBAG_VERSION}/tile_index.fgb"
MIN_AREA_M2 = 1.0

REF_DEF = "3DBAG LoD1.2 site height (z_roof - z_base)"
CMP_DEF = "GBA own height (height attribute)"
NOTES = (
    "GBA vs 3DBAG only. 3DBAG reference uses the LoD1.2 site heights "
    "(z_roof - z_base) and b3_opp_grond areas; GBA uses its own height attribute. "
    "Main comparison GeoJSONs use 3DBAG geometry; false positives are separate files."
)


def log(msg: str = "") -> None:
    print(msg, flush=True)


def round_half_up(value: float, ndigits: int) -> float:
    factor = 10 ** ndigits
    return math.floor(value * factor + 0.5) / factor


def _r(value, ndigits: int, half: bool = False):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    number = float(value)
    return round_half_up(number, ndigits) if half else round(number, ndigits)


def city_boxes_rd() -> dict[str, Polygon]:
    tr = Transformer.from_crs(p.WGS84, p.WORK_CRS, always_xy=True)
    out = {}
    for name, bb in CITIES.items():
        x0, y0 = tr.transform(bb[0], bb[1])
        x1, y1 = tr.transform(bb[2], bb[3])
        out[name] = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    return out


def _surface_polygon(surface, xy):
    if not surface or not surface[0]:
        return None
    shell = [xy[i] for i in surface[0] if 0 <= i < len(xy)]
    if len(shell) < 3:
        return None
    holes = []
    for ring in surface[1:]:
        pts = [xy[i] for i in ring if 0 <= i < len(xy)]
        if len(pts) >= 3:
            holes.append(pts)
    try:
        poly = Polygon(shell, holes)
    except Exception:
        return None
    if not poly.is_valid:
        poly = make_valid(poly)
    if poly.is_empty or poly.area <= 0:
        return None
    return poly


def _footprint(obj, xy):
    geoms = obj.get("geometry") or []
    lod0 = [g for g in geoms if str(g.get("lod")) == "0"]
    candidates = lod0 if lod0 else geoms
    for geom in candidates:
        type_ = geom.get("type")
        polys = []
        if type_ == "MultiSurface":
            surfaces = geom.get("boundaries") or []
        elif type_ == "Solid":
            surfaces = [s for shell in (geom.get("boundaries") or []) for s in shell]
        else:
            continue
        for surface in surfaces:
            poly = _surface_polygon(surface, xy)
            if poly is not None:
                polys.append(poly)
        if not polys:
            continue
        try:
            merged = unary_union([make_valid(x) for x in polys])
        except Exception:
            merged = unary_union(polys)
        if isinstance(merged, (Polygon, MultiPolygon)) and not merged.is_empty:
            return merged
        if isinstance(merged, GeometryCollection):
            parts = [g for g in merged.geoms if isinstance(g, (Polygon, MultiPolygon))]
            if parts:
                merged = unary_union(parts)
                if isinstance(merged, (Polygon, MultiPolygon)) and not merged.is_empty:
                    return merged
    return None


def _collect_indices(target: set[int], value) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        target.add(value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_indices(target, item)


def _lod12_z(obj, objects, vertices, transform):
    sx, sy, sz = transform["scale"]
    tx, ty, tz = transform["translate"]
    nodes = [obj]
    seen = set()
    stack = list(obj.get("children") or [])
    while stack:
        key = stack.pop()
        if key in seen:
            continue
        seen.add(key)
        child = objects.get(key)
        if not child:
            continue
        nodes.append(child)
        stack.extend(child.get("children") or [])
    idx = set()
    for node in nodes:
        for geom in node.get("geometry") or []:
            if str(geom.get("lod")) == "1.2":
                _collect_indices(idx, geom.get("boundaries") or [])
    if not idx:
        return None, None
    zs = [tz + sz * vertices[i][2] for i in idx if 0 <= i < len(vertices)]
    if not zs:
        return None, None
    return min(zs), max(zs)


def _city_for(geom, city_boxes):
    centroid = geom.centroid
    for name, b in city_boxes.items():
        if b.contains(centroid):
            return name
    best = None
    best_area = 0.0
    for name, b in city_boxes.items():
        if geom.intersects(b):
            try:
                area = float(geom.intersection(b).area)
            except Exception:
                area = 0.0
            if area > best_area:
                best = name
                best_area = area
    return best


def select_tiles(index_path: Path) -> pd.DataFrame:
    idx = gpd.read_file(index_path)
    city_boxes = city_boxes_rd()
    parts = []
    for b in city_boxes.values():
        parts.append(idx[idx.geometry.intersects(b)])
    tiles = gpd.GeoDataFrame(
        pd.concat(parts, ignore_index=True), geometry="geometry", crs=idx.crs
    ).drop_duplicates("tile_id")
    log(f"3DBAG tiles selected: {len(tiles)}")
    return tiles[["tile_id", "cj_download"]].reset_index(drop=True)


def download(url: str, dest: Path, retries: int = 4) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return True
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return False


def download_tiles(
    tiles: pd.DataFrame, work: Path, threads: int = 8, show_progress: bool = True
) -> list[Path]:
    tile_dir = work / "3dbag_tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in tiles.itertuples(index=False):
        dest = tile_dir / Path(row.cj_download).name
        jobs.append((row.cj_download, dest))
    failed = []
    progress = (
        tqdm(total=len(jobs), desc="download 3DBAG tiles", unit="tile", smoothing=0.1)
        if show_progress and tqdm is not None
        else None
    )
    try:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            futures = {pool.submit(download, url, dest): dest for url, dest in jobs}
            for fut in as_completed(futures):
                dest = futures[fut]
                ok = fut.result()
                if not ok:
                    failed.append(str(dest))
                if progress is not None:
                    progress.update(1)
    finally:
        if progress is not None:
            progress.close()
    if failed:
        raise RuntimeError(f"failed to download {len(failed)} 3DBAG tiles")
    log(f"3DBAG tiles downloaded: {len(jobs)}")
    return [dest for _, dest in jobs]


def _parse_3dbag_tile(path: Path, city_boxes) -> list[dict]:
    """Parse one CityJSON tile into building rows (picklable worker)."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    transform = data.get("transform") or {}
    try:
        sx, sy, sz = transform["scale"]
        tx, ty, tz = transform["translate"]
    except Exception:
        return rows
    objects = data.get("CityObjects") or {}
    vertices = data.get("vertices") or []
    xy = [(tx + sx * v[0], ty + sy * v[1]) for v in vertices]
    for cid, obj in objects.items():
        if obj.get("type") != "Building":
            continue
        geom = _footprint(obj, xy)
        if geom is None:
            continue
        if not any(b.intersects(geom) for b in city_boxes.values()):
            continue
        city = _city_for(geom, city_boxes)
        if city is None:
            continue
        attrs = obj.get("attributes") or {}
        zmin, zmax = _lod12_z(obj, objects, vertices, transform)
        area = float(geom.area)
        if area < MIN_AREA_M2:
            continue
        rows.append(
            {
                "id": cid,
                "city": CITY_LABEL[city],
                "zmin": zmin,
                "zmax": zmax,
                "h50": attrs.get("b3_h_dak_50p"),
                "ground": attrs.get("b3_h_maaiveld"),
                "opp_grond": attrs.get("b3_opp_grond"),
                "area": area,
                "geometry": geom,
            }
        )
    return rows


def parse_3dbag(
    tile_files: list[Path],
    city_boxes,
    show_progress: bool = True,
    n_jobs: int = 1,
    backend: str = "threads",
) -> gpd.GeoDataFrame:
    tile_files = list(tile_files)
    worker = partial(_parse_3dbag_tile, city_boxes=city_boxes)
    pieces = parallel_map(
        worker,
        tile_files,
        n_jobs=n_jobs,
        backend=backend,
        desc="parse CityJSON tiles",
        unit="tile",
        enabled=show_progress,
    )
    rows = [row for piece in pieces for row in piece]
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=p.WORK_CRS)
    gdf = gdf.drop_duplicates("id").reset_index(drop=True)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
    log(f"3DBAG buildings in study cities: {len(gdf)}")
    return gdf


def build_3dbag_layers(gdf: gpd.GeoDataFrame, out_raw: Path):
    g = gdf.copy()
    site_h = g["zmax"] - g["zmin"]
    orig_h = g["h50"] - g["ground"]
    matched = site_h.notna() & g["opp_grond"].notna()
    no_lod12 = site_h.isna()
    site_match = np.where(matched, "matched", np.where(no_lod12, "no_lod12", "no_site_area"))

    height_m = np.where(matched, site_h, orig_h)
    height_nap = np.where(matched, g["zmax"], g["h50"])
    area_m2 = np.where(matched, g["opp_grond"], g["area"])
    height_m = [_r(v, 1 if m else 3, bool(m)) for v, m in zip(height_m, matched)]
    height_nap = [_r(v, 3) for v in height_nap]
    area_m2 = [_r(v, 2 if m else 3) for v, m in zip(area_m2, matched)]
    clean = gpd.GeoDataFrame(
        {
            "id": g["id"],
            "height_m": height_m,
            "height_nap_m": height_nap,
            "area_m2": area_m2,
            "city": g["city"],
            "orig_height_m": [_r(v, 3) for v in orig_h],
            "orig_height_nap_m": [_r(v, 3) for v in g["h50"]],
            "orig_area_m2": [_r(v, 3) for v in g["area"]],
            "site_ground_nap_m": [_r(v, 3) for v in g["zmin"]],
            "site_3dbag_id": np.where(matched, g["id"], None),
            "site_match": site_match,
        },
        geometry=g.geometry,
        crs=p.WORK_CRS,
    )
    clean_path = out_raw / "3DBAG_Amsterdam_Utrecht_lod12_clean.geojson"
    pyogrio.write_dataframe(
        clean.to_crs(p.WGS84), clean_path, driver="GeoJSON",
        layer_options={"COORDINATE_PRECISION": 6},
    )
    log(f"wrote {clean_path.name}: {len(clean)} features")

    ref = gpd.GeoDataFrame(
        {
            "ref_id": g["id"].astype(str),
            "ref_bag_id": g["id"].astype(str),
            "ref_source": "3DBAG",
            "height_3dbag_m": clean["height_m"],
            "height_3dbag_50p_m": clean["height_m"],
            "height_3dbag_max_m": clean["height_m"],
            "height_3dbag_definition": REF_DEF,
            "height_3dbag_max_definition": REF_DEF,
            "h_roof50_3dbag_m": clean["height_nap_m"],
            "h_roofmax_3dbag_m": clean["height_nap_m"],
            "h_ground_3dbag_m": clean["site_ground_nap_m"],
            "h_nok_3dbag_m": None,
            "ref_area_m2": clean["orig_area_m2"],
            "city": clean["city"],
        },
        geometry=clean.geometry,
        crs=p.WORK_CRS,
    )
    site_map = {
        str(row.id): {
            "height": row.height_m,
            "height_nap": row.height_nap_m,
            "area": row.area_m2,
            "ground": row.site_ground_nap_m,
        }
        for row in clean.itertuples(index=False)
        if row.site_match == "matched"
    }
    return clean, ref, site_map


WFS_URL = "https://data.3dbag.nl/api/BAG3D/wfs"
WFS_LAYER = "BAG3D:lod12"
WFS_TILE_M = 1000.0
WFS_MIN_TILE_M = 250.0
WFS_COUNT = 10000
WFS_PROPERTIES = ",".join(
    [
        "identificatie",
        "b3_pand_deel_id",
        "b3_dd_id",
        "b3_h_50p",
        "b3_h_70p",
        "b3_h_max",
        "b3_h_min",
        "b3_h_maaiveld",
        "b3_opp_grond",
        "b3_opp_dak_plat",
        "b3_opp_dak_schuin",
        "b3_dak_type",
        "b3_bouwlagen",
        "fid",
        "geom",
    ]
)
WFS_RAW_NAME = "3DBAG_Amsterdam_Utrecht_lod12_wfs_all_parts_raw.geojson"
WFS_3D_NAME = "3DBAG_Amsterdam_Utrecht_lod12_wfs_all_parts_3d.geojson"
WFS_FAILED_NAME = "3DBAG_Amsterdam_Utrecht_lod12_wfs_all_parts_failed_tiles.json"
WFS_RETRY_WAIT_S = (30, 60, 120, 240)
PAND_API_URL = "https://api.3dbag.nl/collections/pand/items"
PAND_API_CELL_M = 250.0
PAND_API_LIMIT = 1000


def _wfs_request(bounds):
    x0, y0, x1, y1 = bounds
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": WFS_LAYER,
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
        "bbox": f"{x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f},EPSG:28992",
        "count": str(WFS_COUNT),
        "propertyName": WFS_PROPERTIES,
    }
    url = WFS_URL + "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"3DBAG WFS request failed for {bounds}: {last}")


def _wfs_feature_record(feature, city, seen):
    props = dict(feature.get("properties") or {})
    fid = props.get("fid") or feature.get("id")
    if fid is None or str(fid) in seen:
        return None
    ident = props.get("identificatie")
    if ident is None:
        return None
    seen.add(str(fid))
    deel = props.get("b3_pand_deel_id")
    props["wfs_fid"] = fid
    props["id"] = f"{ident}-{deel}" if deel is not None else ident
    props["parent_id"] = ident
    props["city"] = city
    return {
        "type": "Feature",
        "properties": props,
        "geometry": feature.get("geometry"),
    }


def _wfs_collect_tile(bounds, seen, out, stats):
    x0, y0, x1, y1 = bounds
    try:
        data = _wfs_request(bounds)
    except Exception as exc:
        stats["failed"].append(
            {
                "bounds": [float(x0), float(y0), float(x1), float(y1)],
                "city": stats["city"],
            }
        )
        log(f"  [WARN] WFS tile failed ({stats['city']}): {bounds}: {exc}")
        return
    features = data.get("features") or []
    matched = data.get("numberMatched")
    if (
        matched is not None
        and matched > len(features)
        and (x1 - x0) > WFS_MIN_TILE_M
        and (y1 - y0) > WFS_MIN_TILE_M
    ):
        mx = (x0 + x1) / 2.0
        my = (y0 + y1) / 2.0
        for child in (
            (x0, y0, mx, my),
            (mx, y0, x1, my),
            (x0, my, mx, y1),
            (mx, my, x1, y1),
        ):
            _wfs_collect_tile(child, seen, out, stats)
        return
    for feature in features:
        record = _wfs_feature_record(feature, stats["city"], seen)
        if record is None:
            continue
        if stats["first"]:
            stats["first"] = False
        else:
            out.write(",\n")
        out.write(json.dumps(record, ensure_ascii=False, allow_nan=False))
        stats["count"] += 1
    stats["tiles"] += 1
    if stats["tiles"] % 25 == 0:
        log(f"  WFS tiles={stats['tiles']} features={stats['count']}")


def _raw_looks_complete(raw_path: Path) -> bool:
    try:
        with open(raw_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64))
            tail = handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return False
    return tail.rstrip().endswith("]}")


def _read_wfs_raw_fids(raw_path: Path) -> set[str]:
    try:
        frame = pyogrio.read_dataframe(
            raw_path, columns=["wfs_fid"], read_geometry=False
        )
    except Exception:
        frame = pyogrio.read_dataframe(raw_path, columns=["wfs_fid"])
    return {str(value) for value in frame["wfs_fid"].dropna()}


def _append_raw_features(raw_path: Path, features: list[dict], has_existing: bool) -> None:
    with open(raw_path, "r+b") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - 64))
        tail = handle.read()
        index = tail.rfind(b"]}")
        if index < 0:
            raise RuntimeError(
                "The cached 3DBAG WFS raw file has an unexpected JSON layout; "
                f"delete {raw_path.name} and rerun to rebuild it."
            )
        handle.seek(size - len(tail) + index)
        handle.truncate()
        if has_existing:
            handle.write(b",\n")
        else:
            handle.write(b"\n")
        payload = ",\n".join(
            json.dumps(feature, ensure_ascii=False, allow_nan=False)
            for feature in features
        ).encode("utf-8")
        handle.write(payload)
        handle.write(b"\n]}\n")


def _resume_failed_wfs_tiles(raw_path: Path, failed_path: Path) -> None:
    failed = json.loads(failed_path.read_text(encoding="utf-8"))
    if not failed:
        failed_path.unlink(missing_ok=True)
        return
    log(f"resuming {len(failed):,} previously failed 3DBAG WFS tiles ...")
    seen = _read_wfs_raw_fids(raw_path)
    has_existing = bool(seen)
    added = []
    still_failed = []
    for item in failed:
        bounds = tuple(item["bounds"])
        city = item.get("city") or ""
        try:
            data = _wfs_request(bounds)
        except Exception as exc:
            still_failed.append(item)
            log(f"  [WARN] WFS resume tile failed ({city}): {bounds}: {exc}")
            continue
        for feature in data.get("features") or []:
            record = _wfs_feature_record(feature, city, seen)
            if record is not None:
                added.append(record)
    if added:
        _append_raw_features(raw_path, added, has_existing)
    if still_failed:
        failed_path.write_text(json.dumps(still_failed, indent=2), encoding="utf-8")
        raise RuntimeError(
            f"{len(still_failed)} 3DBAG WFS tiles are still failing. "
            f"Rerun the same command to resume them from {failed_path.name}."
        )
    failed_path.unlink(missing_ok=True)
    log(f"3DBAG WFS resume done: added {len(added):,} features")


def fetch_3dbag_wfs_raw(out_raw: Path, show_progress: bool = True) -> Path:
    raw_path = out_raw / WFS_RAW_NAME
    failed_path = out_raw / WFS_FAILED_NAME
    if raw_path.exists() and raw_path.stat().st_size > 0:
        if not _raw_looks_complete(raw_path):
            log(f"cached 3DBAG WFS raw file is incomplete; rebuilding {raw_path.name}")
            raw_path.unlink()
            failed_path.unlink(missing_ok=True)
        else:
            if failed_path.exists():
                _resume_failed_wfs_tiles(raw_path, failed_path)
            log(f"using existing 3DBAG WFS raw file: {raw_path.name}")
            return raw_path
    failed_path.unlink(missing_ok=True)
    log("downloading 3DBAG WFS BAG3D:lod12 all BuildingParts ...")
    seen = set()
    stats = {"count": 0, "tiles": 0, "first": True, "city": "", "failed": []}
    boxes = city_boxes_rd()
    total_tiles = 0
    for geom in boxes.values():
        x0, y0, x1, y1 = geom.bounds
        total_tiles += max(1, math.ceil((x1 - x0) / WFS_TILE_M)) * max(
            1, math.ceil((y1 - y0) / WFS_TILE_M)
        )
    progress = (
        tqdm(total=total_tiles, desc="download 3DBAG WFS", unit="tile", smoothing=0.1)
        if show_progress and tqdm is not None
        else None
    )
    tmp_path = raw_path.with_name(raw_path.name + ".part")
    try:
        with open(tmp_path, "w", encoding="utf-8") as out:
            out.write('{"type":"FeatureCollection","features":[\n')
            for city, geom in boxes.items():
                stats["city"] = CITY_LABEL[city]
                x0, y0, x1, y1 = geom.bounds
                x = x0
                while x < x1:
                    y = y0
                    while y < y1:
                        _wfs_collect_tile(
                            (x, y, min(x + WFS_TILE_M, x1), min(y + WFS_TILE_M, y1)),
                            seen,
                            out,
                            stats,
                        )
                        if progress is not None:
                            progress.update(1)
                        y += WFS_TILE_M
                    x += WFS_TILE_M
                log(f"  {CITY_LABEL[city]} WFS done; total features={stats['count']:,}")
            for wait in WFS_RETRY_WAIT_S:
                if not stats["failed"]:
                    break
                retry = stats["failed"]
                stats["failed"] = []
                log(f"  retrying {len(retry):,} failed WFS tiles in {wait}s ...")
                time.sleep(wait)
                for item in retry:
                    stats["city"] = item["city"]
                    _wfs_collect_tile(tuple(item["bounds"]), seen, out, stats)
            out.write("\n]}\n")
        os.replace(tmp_path, raw_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        if progress is not None:
            progress.close()
    if stats["failed"]:
        failed_path.write_text(json.dumps(stats["failed"], indent=2), encoding="utf-8")
        raise RuntimeError(
            f"{len(stats['failed'])} 3DBAG WFS tiles still failed after retries. "
            f"The partial download was saved to {raw_path}; rerun the same command "
            f"to resume the missing tiles from {failed_path.name}."
        )
    log(f"3DBAG WFS raw written: {raw_path} ({stats['count']:,} features)")
    return raw_path


def _part_polygonal(geom):
    if geom is None:
        return None
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom if geom.area > 0 else None
    if isinstance(geom, GeometryCollection):
        parts = [
            part
            for part in geom.geoms
            if isinstance(part, (Polygon, MultiPolygon)) and part.area > 0
        ]
        if not parts:
            return None
        merged = unary_union(parts)
        return merged if getattr(merged, "area", 0) > 0 else None
    return None


def _part_footprint(boundaries, xy):
    candidates = []
    for shell in boundaries:
        for surface in shell:
            poly = _part_polygonal(_surface_polygon(surface, xy))
            if poly is not None and poly.area > 0:
                candidates.append(poly)
    if not candidates:
        return None
    merged = _part_polygonal(unary_union(candidates))
    return merged or max(candidates, key=lambda item: item.area)


def _parse_3dbag_part_tile(path: Path, city_boxes) -> list[tuple[str, dict]]:
    """Parse one CityJSON tile into BuildingPart rows (picklable worker)."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    transform = data.get("transform") or {}
    try:
        sx, sy, sz = transform["scale"]
        tx, ty, tz = transform["translate"]
    except Exception:
        return rows
    objects = data.get("CityObjects") or {}
    vertices = data.get("vertices") or []
    xy = [(tx + sx * vertex[0], ty + sy * vertex[1]) for vertex in vertices]
    for parent_id, parent in objects.items():
        if parent.get("type") != "Building":
            continue
        for child_id in parent.get("children") or []:
            child = objects.get(child_id)
            if not child:
                continue
            lod12 = [
                geometry
                for geometry in child.get("geometry") or []
                if str(geometry.get("lod")) == "1.2"
            ]
            if not lod12:
                continue
            zmin, zmax = _lod12_z(child, objects, vertices, transform)
            if zmin is None or zmax is None or zmax <= zmin:
                continue
            boundaries = lod12[0].get("boundaries") or []
            if not boundaries:
                continue
            surface = boundaries[0][0] if boundaries[0] else None
            poly = _part_polygonal(_surface_polygon(surface, xy)) if surface else None
            if poly is None:
                poly = _part_footprint(boundaries, xy)
            if poly is None or poly.area <= 0:
                continue
            rows.append(
                (
                    child_id,
                    {
                        "id": child_id,
                        "parent_id": parent_id,
                        "height_nap_m": _r(zmax, 3),
                        "site_ground_nap_m": _r(zmin, 3),
                        "area_m2": _r(float(poly.area), 2, True),
                    },
                )
            )
    return rows


def parse_3dbag_parts(
    tile_files: list[Path],
    city_boxes,
    show_progress: bool = True,
    n_jobs: int = 1,
    backend: str = "threads",
) -> pd.DataFrame:
    tile_files = list(tile_files)
    worker = partial(_parse_3dbag_part_tile, city_boxes=city_boxes)
    pieces = parallel_map(
        worker,
        tile_files,
        n_jobs=n_jobs,
        backend=backend,
        desc="parse CityJSON BuildingParts",
        unit="tile",
        enabled=show_progress,
    )
    rows = {}
    for piece in pieces:
        for child_id, row in piece:
            rows[child_id] = row
    frame = pd.DataFrame(rows.values())
    frame = frame.drop_duplicates("id").reset_index(drop=True)
    log(f"3DBAG CityJSON BuildingPart 3D rows: {len(frame):,}")
    return frame


def _pand_api_3d_heights(raw: gpd.GeoDataFrame, part_map: dict, show_progress: bool = True) -> dict:
    missing = sorted(
        {str(value) for value in raw["id"] if str(value) not in part_map}
    )
    if not missing:
        return {}
    log(
        f"3DBAG BuildingParts without CityJSON 3D height: {len(missing):,}; "
        "querying the 3DBAG pand API ..."
    )
    missing_set = set(missing)
    rows = raw[raw["id"].astype(str).isin(missing_set)]
    transformer = Transformer.from_crs(raw.crs or p.WGS84, p.WORK_CRS, always_xy=True)
    cells = set()
    for geometry in rows.geometry:
        if geometry is None or geometry.is_empty:
            continue
        centroid = geometry.centroid
        x, y = transformer.transform(centroid.x, centroid.y)
        x0 = math.floor(x / PAND_API_CELL_M) * PAND_API_CELL_M
        y0 = math.floor(y / PAND_API_CELL_M) * PAND_API_CELL_M
        cells.add((x0, y0, x0 + PAND_API_CELL_M, y0 + PAND_API_CELL_M))
    if not cells:
        return {}
    log(f"  pand API cells: {len(cells):,}")
    found = {}
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    )

    def fetch_cell(bounds):
        x0, y0, x1, y1 = bounds
        params = {
            "bbox": f"{x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f}",
            "limit": str(PAND_API_LIMIT),
        }
        for attempt in range(4):
            try:
                response = session.get(PAND_API_URL, params=params, timeout=180)
                if response.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                payload = response.json()
                transform = (payload.get("metadata") or {}).get("transform")
                if not transform:
                    return
                for feature in payload.get("features") or []:
                    ident = str(feature.get("id"))
                    if ident not in missing_set or ident in found:
                        continue
                    objects = feature.get("CityObjects") or {}
                    obj = objects.get(ident)
                    if obj is None:
                        obj = next(
                            (
                                item
                                for item in objects.values()
                                if item.get("type") == "Building"
                            ),
                            None,
                        )
                    if obj is None:
                        continue
                    vertices = feature.get("vertices") or []
                    zmin, zmax = _lod12_z(obj, objects, vertices, transform)
                    if zmin is not None and zmax is not None and zmax > zmin:
                        found[ident] = (float(zmin), float(zmax))
                return
            except Exception:
                time.sleep(1.5 * (attempt + 1))

    cells_sorted = sorted(cells)
    progress = (
        tqdm(
            total=len(cells_sorted),
            desc="pand API 3D heights",
            unit="cell",
            smoothing=0.1,
        )
        if show_progress and tqdm is not None
        else None
    )
    try:
        for cell in cells_sorted:
            fetch_cell(cell)
            if progress is not None:
                progress.update(1)
    finally:
        if progress is not None:
            progress.close()
    log(f"3DBAG pand API 3D heights recovered: {len(found):,}/{len(missing):,}")
    return found


def build_3dbag_wfs_input(
    tile_files: list[Path],
    city_boxes,
    out_raw: Path,
    n_jobs: int = 1,
    backend: str = "threads",
    show_progress: bool = True,
) -> Path:
    parts = parse_3dbag_parts(
        tile_files,
        city_boxes,
        show_progress=show_progress,
        n_jobs=n_jobs,
        backend=backend,
    )
    part_map = {str(row["id"]): row for _, row in parts.iterrows()}
    raw_path = fetch_3dbag_wfs_raw(out_raw, show_progress=show_progress)
    log("reading downloaded 3DBAG WFS features ...")
    raw = pyogrio.read_dataframe(raw_path)
    raw = raw[raw.geometry.notna() & ~raw.geometry.is_empty].reset_index(drop=True)
    raw = raw.drop_duplicates("wfs_fid").reset_index(drop=True)
    raw = raw.drop_duplicates("id").reset_index(drop=True)
    log(f"3DBAG WFS features after dedupe/empty removal: {len(raw):,}")

    api3d = _pand_api_3d_heights(raw, part_map, show_progress=show_progress)
    source_counts = {"cityjson_lod12_3d": 0, "api_lod12_3d": 0, "wfs_70p": 0}
    records = []
    for row in raw.to_dict("records"):
        geometry = row.pop("geometry")
        ident = str(row["id"])
        wfs_ground = row.get("b3_h_maaiveld")
        g50 = row.get("b3_h_50p")
        part = part_map.get(ident)
        if part is not None:
            hnap = part["height_nap_m"]
            ground = part["site_ground_nap_m"]
        else:
            hnap = None
            ground = None
        part_valid = (
            part is not None
            and hnap is not None
            and ground is not None
            and not pd.isna(hnap)
            and not pd.isna(ground)
        )
        if part_valid:
            h = round(float(hnap) - float(ground), 3)
            area = part["area_m2"]
            source = "cityjson_lod12_3d"
        elif ident in api3d:
            zmin, zmax = api3d[ident]
            hnap = round(zmax, 3)
            ground = round(zmin, 3)
            h = round(zmax - zmin, 3)
            area = row.get("b3_opp_grond")
            source = "api_lod12_3d"
        else:
            h = row.get("b3_h_70p")
            hnap = row.get("b3_h_70p")
            ground = wfs_ground
            area = row.get("b3_opp_grond")
            source = "wfs_70p"
        source_counts[source] += 1
        try:
            orig = (
                None
                if g50 is None or wfs_ground is None
                else round(float(g50) - float(wfs_ground), 3)
            )
        except Exception:
            orig = None
        row.update(
            {
                "height_m": h,
                "height_nap_m": hnap,
                "site_ground_nap_m": ground,
                "area_m2": area,
                "orig_height_m": orig,
                "orig_height_nap_m": g50,
                "orig_area_m2": row.get("b3_opp_grond"),
                "site_3dbag_id": ident,
                "site_match": "matched" if h is not None else "no_lod12",
                "height_source": source,
            }
        )
        row["geometry"] = geometry
        records.append(row)

    final = gpd.GeoDataFrame(records, geometry="geometry", crs=raw.crs)
    out_path = out_raw / WFS_3D_NAME
    pyogrio.write_dataframe(
        final.to_crs(p.WGS84),
        out_path,
        driver="GeoJSON",
        layer_options={"COORDINATE_PRECISION": 6},
    )
    log(f"3DBAG WFS 3D input written: {out_path.name} ({len(final):,} features)")
    log(f"3DBAG WFS height sources: {source_counts}")
    return out_path


def _tile_bboxes(bbox, step):
    xmin, ymin, xmax, ymax = bbox
    nx = max(1, int(math.ceil((xmax - xmin) / step)))
    ny = max(1, int(math.ceil((ymax - ymin) / step)))
    out = []
    for ix in range(nx):
        for iy in range(ny):
            x0 = xmin + ix * step
            y0 = ymin + iy * step
            out.append((x0, y0, min(x0 + step, xmax), min(y0 + step, ymax)))
    return out


def fetch_gba_tiled(
    work: Path, step: float, show_progress: bool = True
) -> gpd.GeoDataFrame:
    p.MAX_GBA_FEATURES = 3_000_000
    tile_dir = work / "gba_tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for city, bbox in CITIES.items():
        tiles = _tile_bboxes(bbox, step)
        log(f"GBA {city}: {len(tiles)} tiles (step={step} deg)")
        progress = (
            tqdm(
                total=len(tiles),
                desc=f"GBA {CITY_LABEL[city]} tiles",
                unit="tile",
                smoothing=0.1,
            )
            if show_progress and tqdm is not None
            else None
        )
        try:
            for i, tile in enumerate(tiles):
                part = tile_dir / f"{city}_{i:04d}.gpkg"
                if part.exists() and part.stat().st_size > 0:
                    g = pyogrio.read_dataframe(part)
                else:
                    g = None
                    for attempt in range(3):
                        try:
                            g = p.fetch_gba(tile)
                            break
                        except RuntimeError as exc:
                            if "no usable building footprints" in str(exc):
                                g = None
                                break
                            time.sleep(3 * (attempt + 1))
                    if g is not None and len(g):
                        pyogrio.write_dataframe(g, part, driver="GPKG", layer="buildings")
                    else:
                        log(f"  [WARN] GBA tile {city} #{i} returned no usable buildings")
                if g is not None and len(g):
                    g["city"] = CITY_LABEL[city]
                    frames.append(g)
                if progress is not None:
                    progress.update(1)
        finally:
            if progress is not None:
                progress.close()
    if not frames:
        raise RuntimeError("GBA returned no buildings")
    gba = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=p.WORK_CRS)
    gba = gba.drop_duplicates("cmp_id").reset_index(drop=True)
    gba = gba[gba.geometry.notna() & ~gba.geometry.is_empty].reset_index(drop=True)
    gba = gba[gba.geometry.area >= MIN_AREA_M2].reset_index(drop=True)
    log(f"GBA buildings: {len(gba)}")
    return gba


def normalize_gba(
    gdf: gpd.GeoDataFrame,
    city_boxes,
    id_col: str | None = None,
    height_col: str | None = None,
) -> gpd.GeoDataFrame:
    g = gdf.to_crs(p.WORK_CRS).copy()
    if id_col is None:
        id_col = next((c for c in ("cmp_id", "id", "fid") if c in g.columns), None)
    if id_col is None:
        g["cmp_id"] = [f"GBA_{i}" for i in range(len(g))]
        id_col = "cmp_id"
    if height_col is None:
        for c in ("orig_height_m", "height_compared_m", "height_m", "height"):
            if c in g.columns and g[c].notna().any():
                height_col = c
                break
    if height_col is None:
        g["height_compared_m"] = None
        height_col = "height_compared_m"
    if "city" not in g.columns:
        g["city"] = [CITY_LABEL.get(_city_for(geom, city_boxes), None) for geom in g.geometry]
    else:
        fallback = [CITY_LABEL.get(_city_for(geom, city_boxes), None) for geom in g.geometry]
        g["city"] = g["city"].where(g["city"].notna(), fallback)
    return gpd.GeoDataFrame(
        {
            "cmp_id": g[id_col].astype(str),
            "cmp_source_id": g[id_col].astype(str),
            "cmp_source": "GBA",
            "height_compared_m": pd.to_numeric(g[height_col], errors="coerce"),
            "height_compared_50p_m": pd.to_numeric(g[height_col], errors="coerce"),
            "height_compared_max_m": pd.to_numeric(g[height_col], errors="coerce"),
            "height_compared_method": CMP_DEF,
            "height_compared_definition": CMP_DEF,
            "h_roof50_cmp_m": None,
            "h_ground_cmp_m": None,
            "h_roof70_cmp_m": None,
            "h_roofmax_cmp_m": None,
            "year_built_cmp": None,
            "status_cmp": None,
            "n_parts_cmp": 1,
            "gba_source": None,
            "gba_var": None,
            "cmp_area_m2": g.geometry.area.astype(float),
            "city": g["city"],
        },
        geometry=g.geometry,
        crs=p.WORK_CRS,
    )


def assign_cmp_to_ref(groups: pd.DataFrame, ref: gpd.GeoDataFrame, cmp: gpd.GeoDataFrame) -> dict[str, str]:
    ref_geom = {str(row.ref_id): row.geometry for row in ref.itertuples(index=False)}
    cmp_geom = {str(row.cmp_id): row.geometry for row in cmp.itertuples(index=False)}
    assigned = {}
    for row in groups.itertuples(index=False):
        refs = [r for r in str(row.ref_ids).split(";") if r]
        cmps = [c for c in str(row.cmp_ids).split(";") if c]
        if not refs or not cmps:
            continue
        if len(refs) == 1:
            for c in cmps:
                assigned[c] = refs[0]
            continue
        for c in cmps:
            cg = cmp_geom.get(c)
            best = refs[0]
            best_area = -1.0
            if cg is not None:
                for r in refs:
                    rg = ref_geom.get(r)
                    if rg is None:
                        continue
                    try:
                        area = float(cg.intersection(rg).area)
                    except Exception:
                        area = 0.0
                    if area > best_area:
                        best_area = area
                        best = r
            assigned[c] = best
    return assigned


def build_gba_outputs(
    cmp: gpd.GeoDataFrame,
    site_map: dict,
    assigned: dict[str, str],
    out_raw: Path,
) -> None:
    clean_rows = []
    raw_rows = []
    for row in cmp.itertuples(index=False):
        cid = str(row.cmp_id)
        own_h = None if pd.isna(row.height_compared_m) else float(row.height_compared_m)
        own_area = float(row.cmp_area_m2)
        ref_id = assigned.get(cid)
        site = site_map.get(ref_id) if ref_id else None
        matched = site is not None and site.get("height") is not None and site.get("area") is not None
        no_lod12 = ref_id is not None and not matched
        city = getattr(row, "city", None)
        if matched:
            clean_rows.append(
                {
                    "id": cid,
                    "height_m": round_half_up(float(site["height"]), 1),
                    "height_nap_m": None if site.get("height_nap") is None else round(float(site["height_nap"]), 3),
                    "area_m2": round(float(site["area"]), 2),
                    "city": city,
                    "orig_height_m": None if own_h is None else round(own_h, 3),
                    "orig_height_nap_m": None,
                    "orig_area_m2": round(own_area, 3),
                    "site_ground_nap_m": None if site.get("ground") is None else round(float(site["ground"]), 3),
                    "site_3dbag_id": ref_id,
                    "site_match": "matched",
                }
            )
            raw_rows.append(
                {
                    "id": cid,
                    "height_m": None if own_h is None else round(own_h, 3),
                    "height_nap_m": None,
                    "area_m2": round(own_area, 3),
                    "city": city,
                    "site_height_m": round_half_up(float(site["height"]), 1),
                    "site_area_m2": round(float(site["area"]), 2),
                    "site_height_nap_m": None if site.get("height_nap") is None else round(float(site["height_nap"]), 3),
                    "site_ground_nap_m": None if site.get("ground") is None else round(float(site["ground"]), 3),
                    "site_3dbag_id": ref_id,
                    "site_match": "matched",
                }
            )
        else:
            match = "no_lod12" if no_lod12 else "no_3dbag_match"
            clean_rows.append(
                {
                    "id": cid,
                    "height_m": None if own_h is None else round(own_h, 3),
                    "height_nap_m": None,
                    "area_m2": round(own_area, 3),
                    "city": city,
                    "orig_height_m": None,
                    "orig_height_nap_m": None,
                    "orig_area_m2": None,
                    "site_ground_nap_m": None,
                    "site_3dbag_id": None,
                    "site_match": match,
                }
            )
            raw_rows.append(
                {
                    "id": cid,
                    "height_m": None if own_h is None else round(own_h, 3),
                    "height_nap_m": None,
                    "area_m2": round(own_area, 3),
                    "city": city,
                    "site_height_m": None,
                    "site_area_m2": None,
                    "site_height_nap_m": None,
                    "site_ground_nap_m": None,
                    "site_3dbag_id": None,
                    "site_match": match,
                }
            )
    clean = gpd.GeoDataFrame(clean_rows, geometry=cmp.geometry, crs=p.WORK_CRS)
    raw = gpd.GeoDataFrame(raw_rows, geometry=cmp.geometry, crs=p.WORK_CRS)
    clean["site_3dbag_id"] = clean["site_3dbag_id"].astype(object).where(clean["site_3dbag_id"].notna(), None)
    raw["site_3dbag_id"] = raw["site_3dbag_id"].astype(object).where(raw["site_3dbag_id"].notna(), None)
    clean_path = out_raw / "GBA_Amsterdam_Utrecht_lod12_clean.geojson"
    raw_path = out_raw / "GBA_Amsterdam_Utrecht_raw.geojson"
    pyogrio.write_dataframe(clean.to_crs(p.WGS84), clean_path, driver="GeoJSON", layer_options={"COORDINATE_PRECISION": 6})
    pyogrio.write_dataframe(raw.to_crs(p.WGS84), raw_path, driver="GeoJSON", layer_options={"COORDINATE_PRECISION": 6})
    log(f"wrote {clean_path.name}: {len(clean)} features")
    log(f"wrote {raw_path.name}: {len(raw)} features")


def main() -> None:
    parser = argparse.ArgumentParser(description="GBA vs 3DBAG pipeline")
    parser.add_argument("--out", required=True, help="output directory (use Google Drive in Colab)")
    parser.add_argument("--work", default=None, help="working/cache directory (default: <out>/work)")
    parser.add_argument(
        "--gba-file",
        default=None,
        help="local GBA GeoJSON/vector file (requires --bag-file)",
    )
    parser.add_argument(
        "--bag-file",
        "--tdbag-file",
        dest="bag_file",
        default=None,
        help="local 3DBAG GeoJSON/vector file (requires --gba-file)",
    )
    parser.add_argument("--gba-tile-step", type=float, default=0.03, help="GBA fetch tile size in degrees")
    parser.add_argument("--threads", type=int, default=8, help="3DBAG tile download threads")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="CPU workers for matching (1 = sequential)",
    )
    parser.add_argument(
        "--engine",
        choices=("fast", "reference"),
        default="fast",
        help="matching engine; 'reference' is the original implementation",
    )
    parser.add_argument(
        "--parse-jobs",
        type=int,
        default=1,
        help="CPU workers for CityJSON tile parsing (1 = sequential)",
    )
    parser.add_argument(
        "--parse-backend",
        choices=("threads", "processes"),
        default="threads",
        help="parallel backend for CityJSON tile parsing",
    )
    parser.add_argument("--no-progress", action="store_true", help="disable tqdm progress bars")
    parser.add_argument(
        "--figures",
        action="store_true",
        help="generate the complete figures/ folder after the pipeline",
    )
    parser.add_argument("--h3", action="store_true", help="run the optional H3 analysis")
    parser.add_argument("--h3-resolution", type=int, default=8)
    args = parser.parse_args()

    from pipeline_stages import RunConfig, run_all

    config = RunConfig(
        out=args.out,
        work=args.work,
        gba_file=args.gba_file,
        bag_file=args.bag_file,
        gba_tile_step=args.gba_tile_step,
        threads=args.threads,
        figures=args.figures,
        n_jobs=args.jobs,
        backend="threads",
        parse_jobs=args.parse_jobs,
        parse_backend=args.parse_backend,
        show_progress=not args.no_progress,
        engine=args.engine,
        h3=args.h3,
        h3_resolution=args.h3_resolution,
    )
    run_all(config)


def _software_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    packages = (
        "geopandas",
        "pyogrio",
        "pyproj",
        "shapely",
        "pandas",
        "numpy",
        "matplotlib",
        "requests",
        "tqdm",
        "numba",
    )
    versions = {"python": sys.version.split()[0]}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


if __name__ == "__main__":
    main()




