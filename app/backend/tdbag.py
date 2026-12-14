"""3DBAG LoD1.2 retrieval.

Uses the official 3DBAG WFS layer ``BAG3D:lod12``: the 2D projection of the
LoD1.2 model (one polygon per building part) together with the NAP roof and
ground elevations ``b3_h_70p`` / ``b3_h_maaiveld``.  Requests use
``srsName=EPSG:28992`` so coordinates are already in RD New.  Results are
paginated with ``count``/``startIndex`` and de-duplicated by ``fid``.
"""

from __future__ import annotations

import time

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape as geometry_from_mapping

from . import config
from .geojson_utils import clean_polygonal, to_float


class SourceError(RuntimeError):
    """A data source could not deliver a complete response."""


def _query(tile, start_index: int, count: int) -> dict:
    x0, y0, x1, y1 = tile.geometry.bounds
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": config.TDBAG_LAYER,
        "outputFormat": "application/json",
        "srsName": config.WORK_CRS,
        "bbox": f"{x0 - 1:.3f},{y0 - 1:.3f},{x1 + 1:.3f},{y1 + 1:.3f},EPSG:28992",
        "count": str(count),
        "startIndex": str(start_index),
    }
    last_error: Exception | None = None
    for attempt in range(1, config.HTTP_RETRIES + 1):
        try:
            response = requests.get(
                config.TDBAG_WFS,
                params=params,
                timeout=config.HTTP_TIMEOUT_S,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0.0.0 Safari/537.36"
                    ),
                    "Accept": "application/json",
                },
            )
            if response.status_code != 200:
                raise SourceError(
                    f"3DBAG WFS returned HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )
            try:
                return response.json()
            except ValueError as exc:
                raise SourceError(
                    "3DBAG WFS did not return JSON: " + response.text[:300]
                ) from exc
        except Exception as exc:  # noqa: BLE001 - reported as SourceError
            last_error = exc
            if attempt < config.HTTP_RETRIES:
                time.sleep(config.HTTP_BACKOFF_S * attempt)
    raise SourceError(f"3DBAG request failed for tile {tile.id}: {last_error}")


def _fetch_features(tile) -> list:
    collected: list = []
    start = 0
    for _page in range(config.TDBAG_MAX_PAGES):
        data = _query(tile, start, config.TDBAG_PAGE_SIZE)
        features = data.get("features") or []
        matched = data.get("numberMatched")
        collected.extend(features)
        if len(collected) > config.MAX_FEATURES_PER_SOURCE:
            raise SourceError(
                f"3DBAG returned more than {config.MAX_FEATURES_PER_SOURCE} "
                f"buildings for tile {tile.id}. Select a smaller area."
            )
        if not features:
            break
        if isinstance(matched, int) and len(collected) >= matched:
            break
        if matched is None and len(features) < config.TDBAG_PAGE_SIZE:
            break
        start += len(features)
    else:
        raise SourceError(
            f"3DBAG pagination did not finish for tile {tile.id} "
            f"after {config.TDBAG_MAX_PAGES} pages."
        )
    return collected


def _empty() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "fid": pd.Series(dtype=str),
            "identificatie": pd.Series(dtype=str),
            "deel_id": pd.Series(dtype=object),
            "roof_nap": pd.Series(dtype=float),
            "ground_nap": pd.Series(dtype=float),
            "source_area_m2": pd.Series(dtype=float),
            "dak_type": pd.Series(dtype=object),
            "bouwlagen": pd.Series(dtype=float),
            "year_built": pd.Series(dtype=float),
        },
        geometry=gpd.GeoSeries([], crs=config.WORK_CRS),
    )


def _parse_features(features) -> gpd.GeoDataFrame:
    rows = []
    for feature in features:
        properties = feature.get("properties") or {}
        ident = properties.get("identificatie")
        fid = properties.get("fid")
        if ident is None or fid is None:
            continue
        geometry = feature.get("geometry")
        if not geometry:
            continue
        try:
            parsed = geometry_from_mapping(geometry)
        except Exception:
            continue
        parsed = clean_polygonal(parsed)
        if parsed is None:
            continue
        rows.append(
            {
                "fid": str(fid),
                "identificatie": str(ident),
                "deel_id": properties.get("b3_pand_deel_id"),
                "roof_nap": to_float(properties.get("b3_h_70p")),
                "ground_nap": to_float(properties.get("b3_h_maaiveld")),
                "source_area_m2": to_float(properties.get("b3_opp_grond")),
                "dak_type": properties.get("b3_dak_type"),
                "bouwlagen": to_float(properties.get("b3_bouwlagen")),
                "year_built": to_float(properties.get("oorspronkelijkbouwjaar")),
                "geometry": parsed,
            }
        )
    if not rows:
        return _empty()
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=config.WORK_CRS)


def fetch(tiles, progress=None) -> tuple[gpd.GeoDataFrame, dict]:
    """Fetch 3DBAG LoD1.2 footprints for the selected tiles.

    ``progress(done, total, tile_id, features)`` is called after every tile.
    """
    frames = []
    stats = {
        "requests": 0,
        "features_returned": 0,
        "features_kept": 0,
        "duplicates_removed": 0,
        "outside_tile_removed": 0,
    }
    total = len(tiles)
    for index, tile in enumerate(tiles, start=1):
        features = _fetch_features(tile)
        stats["requests"] += 1
        stats["features_returned"] += len(features)
        gdf = _parse_features(features) if features else _empty()
        if len(gdf):
            before = len(gdf)
            gdf = gdf[gdf.geometry.intersects(tile.geometry)]
            stats["outside_tile_removed"] += before - len(gdf)
            if len(gdf):
                gdf = gdf.drop_duplicates("fid")
                frames.append(gdf)
        if progress is not None:
            progress(index, total, tile.id, len(features))
    if not frames:
        return _empty(), stats
    combined = pd.concat(frames, ignore_index=True)
    before = len(combined)
    combined = combined.drop_duplicates("fid").reset_index(drop=True)
    stats["duplicates_removed"] = before - len(combined)
    combined = gpd.GeoDataFrame(combined, geometry="geometry", crs=config.WORK_CRS)
    stats["features_kept"] = len(combined)
    if len(combined) > config.MAX_FEATURES_PER_SOURCE:
        raise SourceError(
            f"3DBAG returned {len(combined)} buildings, above the "
            f"{config.MAX_FEATURES_PER_SOURCE} limit. Select a smaller area."
        )
    return combined, stats
