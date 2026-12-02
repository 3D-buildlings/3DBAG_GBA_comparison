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
import gc
import gzip
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import pipeline_lib as p  # noqa: E402
import input_sources as inputs  # noqa: E402
from density_analysis import (  # noqa: E402
    GRID_SIZES_M,
    PRIMARY_GRID_SIZE_M,
    run_density_analysis,
)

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


def download_tiles(tiles: pd.DataFrame, work: Path, threads: int = 8) -> list[Path]:
    tile_dir = work / "3dbag_tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in tiles.itertuples(index=False):
        dest = tile_dir / Path(row.cj_download).name
        jobs.append((row.cj_download, dest))
    done = 0
    failed = []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(download, url, dest): dest for url, dest in jobs}
        for fut in as_completed(futures):
            dest = futures[fut]
            ok = fut.result()
            done += 1
            if not ok:
                failed.append(str(dest))
            if done % 50 == 0:
                log(f"  downloaded {done}/{len(jobs)} tiles")
    if failed:
        raise RuntimeError(f"failed to download {len(failed)} 3DBAG tiles")
    log(f"3DBAG tiles downloaded: {len(jobs)}")
    return [dest for _, dest in jobs]


def parse_3dbag(tile_files: list[Path], city_boxes) -> gpd.GeoDataFrame:
    rows = []
    for n, path in enumerate(tile_files, 1):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        transform = data.get("transform") or {}
        try:
            sx, sy, sz = transform["scale"]
            tx, ty, tz = transform["translate"]
        except Exception:
            continue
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
        if n % 25 == 0 or n == len(tile_files):
            log(f"  parsed {n}/{len(tile_files)} tiles, buildings={len(rows)}")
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


def fetch_3dbag_wfs_raw(out_raw: Path) -> Path:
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
    tmp_path = raw_path.with_name(raw_path.name + ".part")
    try:
        with open(tmp_path, "w", encoding="utf-8") as out:
            out.write('{"type":"FeatureCollection","features":[\n')
            for city, geom in city_boxes_rd().items():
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


def parse_3dbag_parts(tile_files: list[Path], city_boxes) -> pd.DataFrame:
    rows = {}
    for n, path in enumerate(tile_files, 1):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            data = json.load(handle)
        transform = data.get("transform") or {}
        try:
            sx, sy, sz = transform["scale"]
            tx, ty, tz = transform["translate"]
        except Exception:
            continue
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
                rows[child_id] = {
                    "id": child_id,
                    "parent_id": parent_id,
                    "height_nap_m": _r(zmax, 3),
                    "site_ground_nap_m": _r(zmin, 3),
                    "area_m2": _r(float(poly.area), 2, True),
                }
        if n % 25 == 0 or n == len(tile_files):
            log(f"  parsed parts {n}/{len(tile_files)}, parts={len(rows):,}")
    frame = pd.DataFrame(rows.values())
    frame = frame.drop_duplicates("id").reset_index(drop=True)
    log(f"3DBAG CityJSON BuildingPart 3D rows: {len(frame):,}")
    return frame


def _pand_api_3d_heights(raw: gpd.GeoDataFrame, part_map: dict) -> dict:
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

    for index, cell in enumerate(sorted(cells), 1):
        fetch_cell(cell)
        if index % 50 == 0 or index == len(cells):
            log(
                f"  pand API cells done {index}/{len(cells)}; "
                f"recovered 3D heights={len(found)}"
            )
    log(f"3DBAG pand API 3D heights recovered: {len(found):,}/{len(missing):,}")
    return found


def build_3dbag_wfs_input(
    tile_files: list[Path], city_boxes, out_raw: Path
) -> Path:
    parts = parse_3dbag_parts(tile_files, city_boxes)
    part_map = {str(row["id"]): row for _, row in parts.iterrows()}
    raw_path = fetch_3dbag_wfs_raw(out_raw)
    log("reading downloaded 3DBAG WFS features ...")
    raw = pyogrio.read_dataframe(raw_path)
    raw = raw[raw.geometry.notna() & ~raw.geometry.is_empty].reset_index(drop=True)
    raw = raw.drop_duplicates("wfs_fid").reset_index(drop=True)
    raw = raw.drop_duplicates("id").reset_index(drop=True)
    log(f"3DBAG WFS features after dedupe/empty removal: {len(raw):,}")

    api3d = _pand_api_3d_heights(raw, part_map)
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


def fetch_gba_tiled(work: Path, step: float) -> gpd.GeoDataFrame:
    p.MAX_GBA_FEATURES = 3_000_000
    tile_dir = work / "gba_tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for city, bbox in CITIES.items():
        tiles = _tile_bboxes(bbox, step)
        log(f"GBA {city}: {len(tiles)} tiles (step={step} deg)")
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
            if (i + 1) % 10 == 0 or i + 1 == len(tiles):
                log(f"  {city}: {i + 1}/{len(tiles)} tiles, rows={sum(len(x) for x in frames)}")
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
        "--figures",
        action="store_true",
        help="generate the complete figures/ folder after the pipeline",
    )
    args = parser.parse_args()

    requested_gba = (
        Path(args.gba_file).expanduser() if args.gba_file else inputs.DEFAULT_GBA_FILE
    )
    requested_bag = (
        Path(args.bag_file).expanduser() if args.bag_file else inputs.DEFAULT_BAG_FILE
    )
    dataset_dirs = sorted({str(requested_gba.parent), str(requested_bag.parent)})
    environment = inputs.verify_environment(ROOT, dataset_dirs=dataset_dirs)
    selection = inputs.select_inputs(args.gba_file, args.bag_file)
    input_summary = inputs.environment_and_input_summary(selection, environment)

    out = Path(args.out).resolve()
    work = Path(args.work).resolve() if args.work else out / "work"
    raw_dir = out / "raw"

    if selection.mode == "local":
        planned_outputs = [
            raw_dir / "3DBAG_Amsterdam_Utrecht_lod12_clean.geojson",
            raw_dir / "GBA_Amsterdam_Utrecht_lod12_clean.geojson",
            raw_dir / "GBA_Amsterdam_Utrecht_raw.geojson",
            out / "GBA_vs_3DBAG.geojson",
            out / "GBA_vs_3DBAG_false_positives.geojson",
            out / "GBA_vs_3DBAG_structural_groups.csv",
            out / "comparison_summary.csv",
            out / "comparison_category_breakdown.csv",
            out / "run_metadata.json",
            out / "comparison_outputs.zip",
            raw_dir / "lod12_clean.zip",
            out / "density_accuracy_summary.csv",
            out / "grid_size_sensitivity.csv",
            out / "density_distribution_by_grid.csv",
            out / "density_analysis_report.md",
            out / "density_analysis_metadata.json",
            out / "density_map.png",
            out / "geometric_accuracy_by_density.png",
            out / "height_accuracy_by_density.png",
            out / f"density_grid_{int(round(PRIMARY_GRID_SIZE_M))}m.geojson",
            out / "density_analysis_outputs.zip",
        ]
        inputs.ensure_no_input_overwrite(
            [selection.gba_path, selection.bag_path], planned_outputs
        )

    try:
        out.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise inputs.EnvironmentAccessError(
            f"Cannot create the output or work directory: {exc}"
        ) from exc
    os.environ.setdefault("GBA_3DBAG_PROJECT_DIR", str(work))

    city_boxes = city_boxes_rd()
    local_info = {}
    ref_height_definition = REF_DEF

    if selection.mode == "online":
        index_path = work / "tile_index.fgb"
        if not index_path.exists():
            log("downloading 3DBAG tile index ...")
            if not download(TILE_INDEX_URL, index_path):
                raise RuntimeError("could not download the 3DBAG tile index")
        tiles = select_tiles(index_path)
        tile_files = download_tiles(tiles, work, args.threads)

        wfs_input = build_3dbag_wfs_input(tile_files, city_boxes, raw_dir)
        bag_gdf, bag_info = inputs.load_local_3dbag(wfs_input, city_boxes)
        clean_ref, ref, site_map = inputs.build_3dbag_layers_from_local(
            bag_gdf, raw_dir, city_boxes, bag_info
        )
        ref_height_definition = bag_info["height_definition"]
        del bag_gdf, clean_ref
        gc.collect()
        log(
            f"Online 3DBAG WFS input features: {bag_info['feature_count']:,}; "
            f"normalized reference features: {len(ref):,}."
        )
        local_info = {"tdbag": bag_info}

        cmp = fetch_gba_tiled(work, args.gba_tile_step)
        cmp = gpd.GeoDataFrame(cmp, geometry="geometry", crs=p.WORK_CRS)
    else:
        gba_gdf, gba_info = inputs.load_local_gba(selection.gba_path, city_boxes)
        cmp = normalize_gba(
            gba_gdf,
            city_boxes,
            id_col=gba_info["id_column"],
            height_col=gba_info["height_column"],
        )
        del gba_gdf
        gc.collect()
        log(
            f"Local GBA input features: {gba_info['feature_count']:,}; "
            f"normalized comparison features: {len(cmp):,}."
        )

        bag_gdf, bag_info = inputs.load_local_3dbag(selection.bag_path, city_boxes)
        clean_ref, ref, site_map = inputs.build_3dbag_layers_from_local(
            bag_gdf, raw_dir, city_boxes, bag_info
        )
        ref_height_definition = bag_info["height_definition"]
        del bag_gdf, clean_ref
        gc.collect()
        log(
            f"Local 3DBAG input features: {bag_info['feature_count']:,}; "
            f"normalized reference features: {len(ref):,}."
        )
        local_info = {"gba": gba_info, "tdbag": bag_info}

    log("running GBA vs 3DBAG matching ...")
    p.SLIM_OUTPUT = True
    res = p.compare_datasets(ref, cmp, "GBA_vs_3DBAG", height_mode="50p")
    counts = res["counts"]
    groups = res["groups"]
    assigned = assign_cmp_to_ref(groups, ref, cmp)
    for key in ("pairs", "reference", "compared"):
        res.pop(key, None)
    gc.collect()

    main_result = res["main"]
    false_positives_result = res["false_positives"]
    p.write_geojson(main_result, out / "GBA_vs_3DBAG.geojson")
    p.write_geojson(false_positives_result, out / "GBA_vs_3DBAG_false_positives.geojson")
    if groups is not None and not groups.empty:
        structural = groups[
            (pd.to_numeric(groups["n_3dbag_in_group"], errors="coerce") > 1)
            | (pd.to_numeric(groups["n_compared_in_group"], errors="coerce") > 1)
        ].copy()
    else:
        structural = groups
    structural.to_csv(out / "GBA_vs_3DBAG_structural_groups.csv", index=False, encoding="utf-8-sig")
    del structural, ref
    gc.collect()

    if selection.mode == "local":
        log(
            f"Comparison feature filters: reference {local_info['tdbag']['feature_count']:,} "
            f"-> {counts['reference_count']:,}; GBA {local_info['gba']['feature_count']:,} "
            f"-> {counts['compared_count']:,}."
        )

    union_bbox = (
        min(v[0] for v in CITIES.values()), min(v[1] for v in CITIES.values()),
        max(v[2] for v in CITIES.values()), max(v[3] for v in CITIES.values()),
    )
    area_km2 = sum(p.bbox_area_km2(v) for v in CITIES.values())
    wide, long = p.build_summary_tables([{"comparison": "GBA_vs_3DBAG", "counts": counts}], union_bbox, area_km2)
    wide["height_3dbag_definition"] = ref_height_definition
    wide["height_compared_definition"] = CMP_DEF
    wide["height_mode_used"] = "site_lod12_reference"
    wide["notes"] = NOTES
    summary_path = out / "comparison_summary.csv"
    breakdown_path = out / "comparison_category_breakdown.csv"
    wide.to_csv(summary_path, index=False, encoding="utf-8-sig")
    long.to_csv(breakdown_path, index=False, encoding="utf-8-sig")

    build_gba_outputs(cmp, site_map, assigned, raw_dir)

    provenance = {
        "input_mode": selection.mode,
        "gba_source": (
            str(selection.gba_path)
            if selection.gba_path
            else f"GBA viewer WFS ({p.GBA_WFS})"
        ),
        "tdbag_source": (
            str(selection.bag_path)
            if selection.bag_path
            else (
                f"3DBAG WFS {WFS_LAYER} all BuildingParts ({WFS_URL}) "
                f"+ CityJSON {TDBAG_RELEASE} 3D heights"
            )
        ),
        "remote_dataset_retrieval": selection.remote_dataset_retrieval,
        "gba": local_info.get("gba", {}),
        "tdbag": local_info.get("tdbag", {}),
    }
    density_result = run_density_analysis(
        out_dir=out,
        main=main_result,
        false_positives=false_positives_result,
        groups=groups,
        counts=counts,
        provenance=provenance,
        grid_sizes_m=GRID_SIZES_M,
        primary_grid_size_m=PRIMARY_GRID_SIZE_M,
        reference_height_definition=ref_height_definition,
        compared_height_definition=CMP_DEF,
    )

    meta = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "input_mode": selection.mode,
        "input_selection_reason": selection.reason,
        "input_selection": input_summary,
        "gba_source": provenance["gba_source"],
        "tdbag_source": provenance["tdbag_source"],
        "remote_dataset_retrieval": selection.remote_dataset_retrieval,
        "environment_verification": environment,
        "local_inputs": local_info,
        "tdbag_version": TDBAG_RELEASE if selection.mode == "online" else None,
        "tdbag_version_note": (
            "3DBAG WFS BAG3D:lod12 all BuildingParts; 3D heights from pinned "
            "CityJSON release v2025.09.03. The live WFS may change over time."
            if selection.mode == "online"
            else "Not verifiable from the local file contents; no release metadata is embedded."
        ),
        "cities": {k: list(v) for k, v in CITIES.items()},
        "reference_height_definition": ref_height_definition,
        "compared_height_definition": CMP_DEF,
        "results": {"GBA_vs_3DBAG": counts},
        "density_analysis": {
            "primary_grid_size_m": PRIMARY_GRID_SIZE_M,
            "grid_sizes_m": list(GRID_SIZES_M),
            "thresholds": density_result["thresholds"],
            "outputs": density_result["outputs"],
        },
        "outputs": {
            "GBA_vs_3DBAG": str(out / "GBA_vs_3DBAG.geojson"),
            "GBA_vs_3DBAG_false_positives": str(out / "GBA_vs_3DBAG_false_positives.geojson"),
            "GBA_vs_3DBAG_structural_groups_csv": str(out / "GBA_vs_3DBAG_structural_groups.csv"),
            "comparison_summary_csv": str(summary_path),
            "comparison_category_breakdown_csv": str(breakdown_path),
            "density_accuracy_summary_csv": density_result["outputs"]["summary_csv"],
            "density_analysis_report_md": density_result["outputs"]["report_md"],
            "grid_size_sensitivity_csv": density_result["outputs"]["sensitivity_csv"],
        },
        "software_versions": _software_versions(),
        "notes": NOTES,
    }
    meta_path = out / "run_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    res.pop("main", None)
    res.pop("false_positives", None)
    res.pop("groups", None)
    del main_result, false_positives_result, groups, density_result, res
    gc.collect()

    with zipfile.ZipFile(out / "comparison_outputs.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in (
            "GBA_vs_3DBAG.geojson",
            "GBA_vs_3DBAG_false_positives.geojson",
            "GBA_vs_3DBAG_structural_groups.csv",
            "comparison_summary.csv",
            "comparison_category_breakdown.csv",
            "run_metadata.json",
        ):
            zf.write(out / name, arcname=name)
    with zipfile.ZipFile(raw_dir / "lod12_clean.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ("3DBAG_Amsterdam_Utrecht_lod12_clean.geojson", "GBA_Amsterdam_Utrecht_lod12_clean.geojson"):
            zf.write(raw_dir / name, arcname=name)
    with zipfile.ZipFile(
        out / "density_analysis_outputs.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as zf:
        for name in (
            "density_accuracy_summary.csv",
            "density_map.png",
            "geometric_accuracy_by_density.png",
            "height_accuracy_by_density.png",
            "density_analysis_report.md",
            "grid_size_sensitivity.csv",
            "density_distribution_by_grid.csv",
            f"density_grid_{int(round(PRIMARY_GRID_SIZE_M))}m.geojson",
            "density_analysis_metadata.json",
        ):
            zf.write(out / name, arcname=name)

    if args.figures:
        from make_figures_folder import generate_figures

        generate_figures(out)

    log(f"input mode: {selection.mode}")
    log(f"remote dataset retrieval used: {selection.remote_dataset_retrieval}")
    log(f"matched reference: {counts['matched_reference_count']}")
    log(f"false negatives: {counts['false_negative_count']}, false positives: {counts['false_positive_count']}")
    log(f"height MAE: {counts['height_mae_m']}, RMSE: {counts['height_rmse_m']}, MAPE: {counts['height_mape_pct']}")
    log(f"outputs written to {out}")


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




