"""Schema standardization and GeoJSON export.

Both sources are normalized to the same property schema, modelled on the
existing reference files in ``data/``:

``id, source, source_id, bag_id, height_m, height_nap_m,
site_ground_nap_m, height_method, area_m2, source_area_m2, region,
gba_var, gba_source, b3_dak_type, b3_bouwlagen, b3_year_built``

Source-specific properties are ``null`` in the other file, so the two
GeoJSON files can be concatenated or processed by the same code.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import CRS

PROPERTY_ORDER = [
    "id",
    "source",
    "source_id",
    "bag_id",
    "height_m",
    "height_nap_m",
    "site_ground_nap_m",
    "height_method",
    "area_m2",
    "source_area_m2",
    "region",
    "gba_var",
    "gba_source",
    "b3_dak_type",
    "b3_bouwlagen",
    "b3_year_built",
]

GBA_HEIGHT_METHOD = "GBA LoD1 'height' attribute (height above ground, m)"
TDBAG_HEIGHT_METHOD = (
    "b3_h_70p - b3_h_maaiveld (LoD1.2 roof elevation minus ground elevation, m)"
)

_CRS_URN = {
    "EPSG:28992": "urn:ogc:def:crs:EPSG::28992",
    "EPSG:4326": "urn:ogc:def:crs:OGC:1.3:CRS84",
}


def clean_polygonal(geom):
    """Return a valid 2D Polygon/MultiPolygon, or ``None``."""
    if geom is None or geom.is_empty:
        return None
    geom = shapely.force_2d(geom)
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom if not geom.is_empty and geom.area > 0 else None
    parts = [
        part
        for part in shapely.get_parts(geom)
        if part.geom_type in ("Polygon", "MultiPolygon") and not part.is_empty
    ]
    parts = [part for part in parts if part.area > 0]
    if not parts:
        return None
    merged = shapely.union_all(parts)
    return merged if not merged.is_empty and merged.area > 0 else None


def to_float(value):
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _round(value, ndigits=3):
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, ndigits)


def _prepare(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.apply(clean_polygonal)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf["area_m2"] = gdf.geometry.area.round(3)
    return gdf


def standardize_gba(gdf: gpd.GeoDataFrame, output_crs: str) -> gpd.GeoDataFrame:
    gdf = _prepare(gdf)
    out = pd.DataFrame(index=gdf.index)
    out["id"] = "GBA_" + gdf["fid"].astype(str)
    out["source"] = "GBA"
    out["source_id"] = gdf["fid"].astype(str)
    out["bag_id"] = None
    out["height_m"] = gdf["height"].apply(lambda value: _round(value, 3))
    out["height_nap_m"] = None
    out["site_ground_nap_m"] = None
    out["height_method"] = GBA_HEIGHT_METHOD
    out["area_m2"] = gdf["area_m2"]
    out["source_area_m2"] = None
    out["region"] = gdf["region"]
    out["gba_var"] = gdf["var"].apply(lambda value: _round(value, 3))
    out["gba_source"] = gdf["gba_source"]
    out["b3_dak_type"] = None
    out["b3_bouwlagen"] = None
    out["b3_year_built"] = None
    return _finish(out, gdf.geometry, output_crs)


def standardize_3dbag(gdf: gpd.GeoDataFrame, output_crs: str) -> gpd.GeoDataFrame:
    gdf = _prepare(gdf)
    ident = gdf["identificatie"].astype(str)
    ids = pd.Series(
        [
            f"{ident_value}-{int(part_value)}"
            if not pd.isna(part_value)
            else str(ident_value)
            for ident_value, part_value in zip(
                gdf["identificatie"], gdf["deel_id"]
            )
        ],
        index=gdf.index,
        dtype=object,
    )
    # A building part can (in principle) be split into several LoD1.2 polygons.
    duplicated = ids.duplicated(keep=False)
    if duplicated.any():
        ids = ids.where(~duplicated, ids + "-" + gdf["fid"].astype(str))

    out = pd.DataFrame(index=gdf.index)
    out["id"] = ids
    out["source"] = "3DBAG"
    out["source_id"] = gdf["fid"].astype(str)
    out["bag_id"] = ident
    roof = gdf["roof_nap"].apply(to_float)
    ground = gdf["ground_nap"].apply(to_float)
    height = [
        _round(roof_value - ground_value, 3)
        if roof_value is not None and ground_value is not None
        else None
        for roof_value, ground_value in zip(roof, ground)
    ]
    out["height_m"] = height
    out["height_nap_m"] = roof.apply(lambda value: _round(value, 3))
    out["site_ground_nap_m"] = ground.apply(lambda value: _round(value, 3))
    out["height_method"] = TDBAG_HEIGHT_METHOD
    out["area_m2"] = gdf["area_m2"]
    out["source_area_m2"] = gdf["source_area_m2"].apply(lambda value: _round(value, 3))
    out["region"] = None
    out["gba_var"] = None
    out["gba_source"] = None
    out["b3_dak_type"] = gdf["dak_type"]
    out["b3_bouwlagen"] = gdf["bouwlagen"].apply(
        lambda value: None if pd.isna(value) else int(value)
    )
    out["b3_year_built"] = gdf["year_built"].apply(
        lambda value: None if pd.isna(value) else int(value)
    )
    return _finish(out, gdf.geometry, output_crs)


def _finish(
    frame: pd.DataFrame, geometry: gpd.GeoSeries, output_crs: str
) -> gpd.GeoDataFrame:
    out = gpd.GeoDataFrame(frame, geometry=geometry.values, crs=geometry.crs)
    out = out[PROPERTY_ORDER + ["geometry"]]
    for column in PROPERTY_ORDER:
        if out[column].dtype == object:
            out[column] = out[column].where(out[column].notna(), None)
    out = out.sort_values("id", kind="mergesort").reset_index(drop=True)
    return out.to_crs(output_crs)


def _empty_document(name: str, crs: str) -> dict:
    precision = 6 if CRS.from_user_input(crs).is_geographic else 2
    return {
        "type": "FeatureCollection",
        "name": name,
        "crs": {"type": "name", "properties": {"name": _CRS_URN.get(crs, crs)}},
        "xy_coordinate_resolution": 10 ** (-precision),
        "features": [],
    }


def write_geojson(gdf: gpd.GeoDataFrame, path: Path, crs: str, name: str) -> int:
    """Write a GeoJSON file and return the feature count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    crs_obj = CRS.from_user_input(crs)
    if len(gdf) == 0:
        path.write_text(json.dumps(_empty_document(name, crs)), encoding="utf-8")
        return 0
    precision = 6 if crs_obj.is_geographic else 2
    pyogrio.write_dataframe(
        gdf,
        path,
        driver="GeoJSON",
        layer_options={"COORDINATE_PRECISION": precision},
    )
    return int(len(gdf))
