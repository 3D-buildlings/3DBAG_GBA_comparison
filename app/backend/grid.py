"""Netherlands-only, nested metric tile grid.

The grid is anchored at the RD origin and clipped to the official Netherlands
land boundary (PDOK / Kadaster "Bestuurlijke Gebieden").  A tile exists only
when at least ``MIN_TILE_LAND_FRACTION`` of its grid cell is Dutch land, so no
tile outside the country can be requested, and border tiles are clipped to the
national boundary instead of spilling into Belgium or Germany.
"""

from __future__ import annotations

import math
import re
import threading
from functools import lru_cache
from typing import NamedTuple

import geopandas as gpd
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform as shapely_transform
from shapely.prepared import prep

from . import config

TILE_ID_RE = re.compile(r"^L(\d+)_(-?\d+)_(-?\d+)$")
_TO_RD = Transformer.from_crs(config.WGS84, config.WORK_CRS, always_xy=True)
_TO_WGS84 = Transformer.from_crs(config.WORK_CRS, config.WGS84, always_xy=True)


class GridError(ValueError):
    """Raised when a tile request is invalid or too large to render."""


class Tile(NamedTuple):
    id: str
    level: int
    ix: int
    iy: int
    geometry: object  # shapely geometry in EPSG:28992, clipped to NL
    area_km2: float


_boundary_lock = threading.Lock()
_boundary_rd: object | None = None
_boundary_prepared = None
_boundary_wgs84: dict | None = None


def _polygonal(geom):
    if geom is None or geom.is_empty:
        return None
    geom = shapely.make_valid(geom)
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [
        part
        for part in shapely.get_parts(geom)
        if part.geom_type in ("Polygon", "MultiPolygon") and not part.is_empty
    ]
    if not parts:
        return None
    return shapely.union_all(parts)


def _load_boundary():
    """Read the PDOK land boundary and prepare it in RD New (EPSG:28992)."""
    global _boundary_rd, _boundary_prepared, _boundary_wgs84
    with _boundary_lock:
        if _boundary_rd is not None:
            return
        if not config.BOUNDARY_PATH.exists():
            raise RuntimeError(
                "Netherlands boundary file is missing: "
                f"{config.BOUNDARY_PATH}. Download it from the PDOK "
                "'bestuurlijkegebieden:Landgebied' WFS (see README)."
            )
        gdf = gpd.read_file(config.BOUNDARY_PATH)
        if gdf.empty:
            raise RuntimeError(f"Netherlands boundary file has no features: {config.BOUNDARY_PATH}")
        geom = _polygonal(gdf.to_crs(config.WORK_CRS).geometry.union_all())
        if geom is None:
            raise RuntimeError("Netherlands boundary file is not polygonal.")
        # 10 m simplification keeps the coastline recognisable while making
        # thousands of tile intersections cheap; it cannot pull in foreign land.
        geom = _polygonal(geom.simplify(10.0, preserve_topology=True))
        _boundary_rd = geom
        _boundary_prepared = prep(geom)
        display = _polygonal(geom.simplify(150.0, preserve_topology=True))
        _boundary_wgs84 = {
            "type": "FeatureCollection",
            "name": "netherlands_boundary",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "name": "Netherlands",
                        "source": "PDOK / Kadaster - Bestuurlijke Gebieden (Landgebied), CC BY 4.0",
                    },
                    "geometry": mapping(shapely_transform(_TO_WGS84.transform, display)),
                }
            ],
        }


def prepare() -> None:
    """Load the boundary eagerly so startup fails fast when data is missing."""
    _load_boundary()


def boundary_geojson() -> dict:
    _load_boundary()
    return _boundary_wgs84


def boundary_rd():
    _load_boundary()
    return _boundary_rd


def _tile_id(level: int, ix: int, iy: int) -> str:
    return f"L{level}_{ix}_{iy}"


@lru_cache(maxsize=20000)
def _make_tile(
    level: int, ix: int, iy: int, include_slivers: bool = False
) -> Tile | None:
    _load_boundary()
    size = config.level_size(level)
    x0 = float(ix) * size
    y0 = float(iy) * size
    cell = shapely.box(x0, y0, x0 + size, y0 + size)
    if not _boundary_prepared.intersects(cell):
        return None
    if _boundary_prepared.contains(cell):
        geom = cell
    else:
        geom = _polygonal(cell.intersection(_boundary_rd))
        if geom is None:
            return None
        if (
            not include_slivers
            and geom.area < cell.area * config.MIN_TILE_LAND_FRACTION
        ):
            return None
    return Tile(
        id=_tile_id(level, ix, iy),
        level=level,
        ix=ix,
        iy=iy,
        geometry=geom,
        area_km2=round(geom.area / 1_000_000.0, 4),
    )


def tile_from_id(tile_id: str, include_slivers: bool = False) -> Tile | None:
    match = TILE_ID_RE.match(str(tile_id).strip())
    if not match:
        return None
    level, ix, iy = (int(value) for value in match.groups())
    if level not in {item["level"] for item in config.TILE_LEVELS}:
        return None
    return _make_tile(level, ix, iy, include_slivers)


def tile_extent(level: int, bounds_rd, include_slivers: bool = False) -> list[Tile]:
    """Build every existing tile of ``level`` intersecting an RD bbox."""
    x0, y0, x1, y1 = bounds_rd
    nl_x0, nl_y0, nl_x1, nl_y1 = boundary_rd().bounds
    x0 = max(x0, nl_x0)
    y0 = max(y0, nl_y0)
    x1 = min(x1, nl_x1)
    y1 = min(y1, nl_y1)
    if x0 > x1 or y0 > y1:
        return []
    size = config.level_size(level)
    ix0 = math.floor(x0 / size)
    iy0 = math.floor(y0 / size)
    ix1 = math.floor(x1 / size)
    iy1 = math.floor(y1 / size)
    candidates = (ix1 - ix0 + 1) * (iy1 - iy0 + 1)
    if candidates > config.MAX_GRID_CANDIDATES:
        raise GridError(
            f"{candidates} grid cells would be generated; zoom in or choose a "
            "coarser granularity."
        )
    tiles = []
    for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
            tile = _make_tile(level, ix, iy, include_slivers)
            if tile is not None:
                tiles.append(tile)
    return tiles


def tiles_in_bbox(level: int, bbox_wgs84) -> list[Tile]:
    west, south, east, north = bbox_wgs84
    x0, y0, x1, y1 = _TO_RD.transform_bounds(
        west, south, east, north, densify_pts=21
    )
    # Expand by one cell so tiles cut by the viewport edge are still returned.
    pad = config.level_size(level)
    tiles = tile_extent(level, (x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    tiles.sort(key=lambda tile: (tile.iy, tile.ix))
    return tiles


def tiles_intersecting(level: int, geom, include_slivers: bool = False) -> list[Tile]:
    x0, y0, x1, y1 = geom.bounds
    tiles = tile_extent(level, (x0, y0, x1, y1), include_slivers)
    # ``touches`` excludes neighbours that only share an edge, so retargeting a
    # selection to a coarser level does not pick up the tiles above/below it.
    return [
        tile
        for tile in tiles
        if tile.geometry.intersects(geom) and not tile.geometry.touches(geom)
    ]


def _input_crs(geojson: dict) -> CRS:
    """Return the GeoJSON CRS, defaulting to RFC 7946 longitude/latitude."""
    value = geojson.get("crs")
    if value is None:
        return CRS.from_user_input(config.WGS84)
    if isinstance(value, str):
        name = value
    elif isinstance(value, dict):
        properties = value.get("properties") or {}
        name = properties.get("name") or properties.get("href")
    else:
        name = None
    if not name:
        raise GridError("The GeoJSON has an unrecognized CRS. Use WGS84 or EPSG:28992.")
    try:
        return CRS.from_user_input(name)
    except Exception as exc:
        raise GridError(f"The GeoJSON CRS could not be read: {name}") from exc


def boundary_geometry(geojson: dict):
    """Parse a GeoJSON polygon and clip it to Dutch land in RD New."""
    if not isinstance(geojson, dict):
        raise GridError("Upload a GeoJSON object containing a Polygon or MultiPolygon.")

    kind = geojson.get("type")
    if kind == "FeatureCollection":
        items = geojson.get("features") or []
    elif kind == "Feature":
        items = [geojson]
    elif kind in ("Polygon", "MultiPolygon", "GeometryCollection"):
        items = [{"geometry": geojson}]
    else:
        raise GridError("GeoJSON must be a Polygon, MultiPolygon, Feature, or FeatureCollection.")

    geometries = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_geometry = (
            item.get("geometry")
            if item.get("type") == "Feature"
            else item.get("geometry", item)
        )
        if not isinstance(raw_geometry, dict):
            continue
        try:
            geometry = _polygonal(shapely.force_2d(shape(raw_geometry)))
        except Exception:
            continue
        if geometry is not None:
            geometries.append(geometry)
    if not geometries:
        raise GridError("The GeoJSON contains no valid polygon geometry.")

    geometry = _polygonal(shapely.union_all(geometries))
    try:
        transformer = Transformer.from_crs(
            _input_crs(geojson), config.WORK_CRS, always_xy=True
        )
        geometry = _polygonal(
            shapely_transform(transformer.transform, geometry)
        )
    except GridError:
        raise
    except Exception as exc:
        raise GridError(f"The boundary could not be transformed to {config.WORK_CRS}.") from exc
    if geometry is None:
        raise GridError("The GeoJSON boundary is empty after coordinate conversion.")

    geometry = _polygonal(geometry.intersection(boundary_rd()))
    if geometry is None:
        raise GridError("The GeoJSON boundary does not overlap Netherlands land.")
    return geometry


def geometry_feature(geometry, name: str = "Uploaded boundary") -> dict:
    """Return a simplified WGS84 GeoJSON feature for map display."""
    display = _polygonal(geometry.simplify(5.0, preserve_topology=True))
    if display is None:
        display = geometry
    return {
        "type": "Feature",
        "properties": {
            "name": name,
            "area_km2": round(geometry.area / 1_000_000.0, 3),
        },
        "geometry": mapping(shapely_transform(_TO_WGS84.transform, display)),
    }


def tiles_for_boundary(level: int, geojson: dict) -> tuple[list[Tile], object]:
    """Split a user boundary into grid tiles clipped to the boundary."""
    boundary = boundary_geometry(geojson)
    tiles = tile_extent(level, boundary.bounds, include_slivers=True)
    clipped = []
    for tile in tiles:
        if not tile.geometry.intersects(boundary):
            continue
        geometry = _polygonal(tile.geometry.intersection(boundary))
        if geometry is None:
            continue
        clipped.append(
            tile._replace(
                geometry=geometry,
                area_km2=round(geometry.area / 1_000_000.0, 4),
            )
        )
    return clipped, boundary


def clip_tiles_to_boundary(tiles: list[Tile], geojson: dict) -> list[Tile]:
    """Clip selected grid tiles to an uploaded GeoJSON boundary."""
    boundary = boundary_geometry(geojson)
    clipped = []
    for tile in tiles:
        geometry = _polygonal(tile.geometry.intersection(boundary))
        if geometry is None:
            continue
        clipped.append(
            tile._replace(
                geometry=geometry,
                area_km2=round(geometry.area / 1_000_000.0, 4),
            )
        )
    return clipped


def _tile_at_point(level: int, point) -> Tile | None:
    size = config.level_size(level)
    ix = math.floor(point.x / size)
    iy = math.floor(point.y / size)
    tile = _make_tile(level, ix, iy)
    if tile is not None and tile.geometry.contains(point):
        return tile
    return None


def convert_tiles(level: int, tile_ids) -> tuple[list[Tile], bool]:
    """Retarget a selection to another granularity.

    The faithful conversion keeps every new tile that overlaps the old
    selection.  When that would exceed the download limit, each old tile is
    reduced to the new tile that overlaps it most, so the selection keeps its
    location and stays within the limit.  The second return value tells which
    of the two happened.
    """
    old_tiles = [tile_from_id(tile_id) for tile_id in tile_ids]
    old_tiles = [tile for tile in old_tiles if tile is not None]
    if not old_tiles:
        return [], False
    per_tile = [
        (tile, tiles_intersecting(level, tile.geometry)) for tile in old_tiles
    ]
    found: dict[str, Tile] = {}
    for _tile, candidates in per_tile:
        for candidate in candidates:
            found[candidate.id] = candidate
    if len(found) <= config.MAX_TILES_PER_DOWNLOAD:
        return sorted(found.values(), key=lambda t: (t.iy, t.ix)), False

    reduced: dict[str, Tile] = {}
    for tile, candidates in per_tile:
        best = None
        best_area = -1.0
        for candidate in candidates:
            area = candidate.geometry.intersection(tile.geometry).area
            if area > best_area:
                best_area = area
                best = candidate
        if best is None:
            best = _tile_at_point(level, tile.geometry.representative_point())
        if best is not None:
            reduced[best.id] = best
    return sorted(reduced.values(), key=lambda t: (t.iy, t.ix)), True


def _round_coordinates(coords):
    if isinstance(coords[0], (int, float)):
        return [round(float(coords[0]), 6), round(float(coords[1]), 6)]
    return [_round_coordinates(part) for part in coords]


def tile_feature(tile: Tile) -> dict:
    geom = shapely_transform(_TO_WGS84.transform, tile.geometry)
    minx, miny, maxx, maxy = geom.bounds
    return {
        "id": tile.id,
        "level": tile.level,
        "area_km2": tile.area_km2,
        "bbox": [round(minx, 6), round(miny, 6), round(maxx, 6), round(maxy, 6)],
        "geometry": {
            "type": geom.geom_type,
            "coordinates": _round_coordinates(list(mapping(geom)["coordinates"])),
        },
    }


def selection_summary(tiles) -> dict:
    if not tiles:
        return {"tile_count": 0, "area_km2": 0.0, "bbox": None}
    union = shapely.union_all([tile.geometry for tile in tiles])
    west, south, east, north = shapely_transform(
        _TO_WGS84.transform, union
    ).bounds
    return {
        "tile_count": len(tiles),
        "area_km2": round(union.area / 1_000_000.0, 3),
        "bbox": [round(west, 6), round(south, 6), round(east, 6), round(north, 6)],
    }
