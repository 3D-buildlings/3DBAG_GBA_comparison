"""GlobalBuildingAtlas (GBA) LoD1 retrieval.

The official GBA viewer WFS (``global3D:lod1_global``) only answers requests
that carry a short-lived ``viewerSession`` token, so a session is created via
``/viewer-session`` and refreshed automatically (the token allows 200 WFS
requests per session).  Features are requested per tile in EPSG:4326 and
reprojected to EPSG:28992, then filtered against the Netherlands-clipped tile
so no foreign buildings enter the output.
"""

from __future__ import annotations

import time

import geopandas as gpd
import pandas as pd
import requests
from pyproj import Transformer
from shapely.geometry import shape as geometry_from_mapping

from . import config
from .geojson_utils import clean_polygonal, to_float

_TO_WGS84 = Transformer.from_crs(config.WORK_CRS, config.WGS84, always_xy=True)


class SourceError(RuntimeError):
    """A data source could not deliver a complete response."""


_session: requests.Session | None = None
_token: str = ""
_token_time: float = 0.0
_request_count: int = 0


def _start_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": config.GBA_BASE + "/",
            "Origin": config.GBA_BASE,
        }
    )
    try:
        response = session.get(
            config.GBA_BASE + "/viewer-session", timeout=60
        )
        response.raise_for_status()
        token = (response.json() or {}).get("viewerSession")
    except Exception as exc:
        raise SourceError(f"Could not start a GBA viewer session: {exc}") from exc
    if not token:
        raise SourceError("GBA viewer session did not return a token.")
    global _session, _token, _token_time, _request_count
    _session, _token, _token_time, _request_count = session, token, time.time(), 0
    return session


def _current_session(force: bool = False) -> requests.Session:
    global _request_count
    expired = time.time() - _token_time > config.GBA_SESSION_TTL_S - 60
    exhausted = _request_count >= config.GBA_REQUEST_BUDGET
    if force or _session is None or expired or exhausted:
        return _start_session()
    return _session


def _query_tile(tile) -> dict:
    global _request_count
    x0, y0, x1, y1 = tile.geometry.bounds
    west, south, east, north = _TO_WGS84.transform_bounds(
        x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0, densify_pts=21
    )
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": config.GBA_LAYER,
        "outputFormat": "application/json",
        "srsName": config.WGS84,
        "bbox": f"{west:.8f},{south:.8f},{east:.8f},{north:.8f},EPSG:4326",
        "viewerSession": _token,
    }
    last_error: Exception | None = None
    for attempt in range(1, config.HTTP_RETRIES + 1):
        session = _current_session()
        params["viewerSession"] = _token
        try:
            response = session.get(
                config.GBA_WFS, params=params, timeout=config.HTTP_TIMEOUT_S
            )
            _request_count += 1
            if response.status_code == 403:
                last_error = SourceError(
                    "GBA WFS returned HTTP 403 (viewer session rejected)."
                )
                _current_session(force=True)
                continue
            if response.status_code != 200:
                raise SourceError(
                    f"GBA WFS returned HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )
            try:
                data = response.json()
            except ValueError as exc:
                raise SourceError(
                    "GBA WFS did not return JSON: " + response.text[:300]
                ) from exc
            matched = data.get("numberMatched")
            returned = len(data.get("features") or [])
            if isinstance(matched, int) and matched > returned:
                raise SourceError(
                    f"GBA truncated the response for tile {tile.id} "
                    f"({returned} of {matched} features). Select a smaller area."
                )
            return data
        except Exception as exc:  # noqa: BLE001 - reported as SourceError
            last_error = exc
            if attempt < config.HTTP_RETRIES:
                time.sleep(config.HTTP_BACKOFF_S * attempt)
    raise SourceError(f"GBA request failed for tile {tile.id}: {last_error}")


def _empty() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "fid": pd.Series(dtype=str),
            "gba_id": pd.Series(dtype=str),
            "height": pd.Series(dtype=float),
            "var": pd.Series(dtype=float),
            "gba_source": pd.Series(dtype=object),
            "region": pd.Series(dtype=object),
        },
        geometry=gpd.GeoSeries([], crs=config.WORK_CRS),
    )


def _parse_features(features) -> gpd.GeoDataFrame:
    rows = []
    for feature in features:
        properties = feature.get("properties") or {}
        raw_id = properties.get("ogc_fid")
        if raw_id is None:
            raw_id = feature.get("id")
        if raw_id is None:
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
                "fid": str(raw_id),
                "gba_id": None if properties.get("id") is None else str(properties.get("id")),
                "height": to_float(properties.get("height")),
                "var": to_float(properties.get("var")),
                "gba_source": properties.get("source"),
                "region": properties.get("region"),
                "geometry": parsed,
            }
        )
    if not rows:
        return _empty()
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=config.WGS84)
    return gdf.to_crs(config.WORK_CRS)


def fetch(tiles, progress=None) -> tuple[gpd.GeoDataFrame, dict]:
    """Fetch GBA footprints for the selected tiles.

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
        data = _query_tile(tile)
        features = data.get("features") or []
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
            f"GBA returned {len(combined)} buildings, above the "
            f"{config.MAX_FEATURES_PER_SOURCE} limit. Select a smaller area."
        )
    return combined, stats
