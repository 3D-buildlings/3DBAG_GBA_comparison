"""Offline tests for the interactive downloader's grid, API and schema.

Network retrieval is exercised separately (see README); these tests only need
the bundled Netherlands boundary file.
"""

from __future__ import annotations

import json

import geopandas as gpd
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Polygon

from app.backend import geojson_utils, gba, grid, tdbag
from app.backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_boundary_covers_netherlands():
    boundary = grid.boundary_rd()
    area_km2 = boundary.area / 1_000_000.0
    assert boundary.is_valid
    assert 35_000 < area_km2 < 50_000


def test_grid_only_inside_netherlands():
    # RD cell around y = 300 km is in Belgium.
    assert grid.tile_from_id("L2_50_150") is None
    assert grid.tiles_in_bbox(2, (4.0, 51.0, 4.05, 51.05)) == []
    tile = grid.tile_from_id("L3_121_487")
    assert tile is not None
    assert tile.area_km2 == pytest.approx(1.0)
    assert tile.geometry.difference(grid.boundary_rd()).area == 0.0


def test_grid_level_conversion():
    tile = grid.tile_from_id("L3_121_487")
    parents, reduced = grid.convert_tiles(1, [tile.id])
    assert [parent.id for parent in parents] == ["L1_30_121"]
    assert reduced is False
    children, reduced = grid.convert_tiles(4, [tile.id])
    assert len(children) == 4
    assert reduced is False
    assert all(child.geometry.intersects(tile.geometry) for child in children)


def test_tiles_api_outside_netherlands_and_bad_bbox(client):
    response = client.get("/api/tiles", params={"level": 2, "bbox": "4.0,51.0,4.05,51.05"})
    assert response.status_code == 200
    assert response.json()["count"] == 0
    response = client.get("/api/tiles", params={"level": 2, "bbox": "not-a-bbox"})
    assert response.status_code == 400


def test_download_api_validation(client):
    response = client.post("/api/downloads", json={"source": "gba", "tiles": ["L2_50_150"]})
    assert response.status_code == 400
    assert "Unknown tile" in response.json()["detail"]
    response = client.post("/api/downloads", json={"source": "gba", "tiles": []})
    assert response.status_code == 422
    response = client.post(
        "/api/downloads",
        json={"source": "gba", "tiles": ["L3_121_487"], "crs": "EPSG:3857"},
    )
    assert response.status_code == 400


def _raw_3dbag() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "fid": ["1"],
            "identificatie": ["NL.IMBAG.Pand.0001"],
            "deel_id": [0],
            "roof_nap": [12.5],
            "ground_nap": [1.5],
            "source_area_m2": [100.0],
            "dak_type": ["horizontal"],
            "bouwlagen": [3.0],
            "year_built": [1990.0],
        },
        geometry=[
            Polygon(
                [
                    (120000, 486000),
                    (120010, 486000),
                    (120010, 486010),
                    (120000, 486000),
                ]
            )
        ],
        crs="EPSG:28992",
    )


def test_schema_and_height_standardization(tmp_path):
    frame = geojson_utils.standardize_3dbag(_raw_3dbag(), "EPSG:28992")
    assert list(frame.columns[:-1]) == geojson_utils.PROPERTY_ORDER
    row = frame.iloc[0]
    assert row["id"] == "NL.IMBAG.Pand.0001-0"
    assert row["bag_id"] == "NL.IMBAG.Pand.0001"
    assert row["height_m"] == pytest.approx(11.0)
    assert row["height_nap_m"] == pytest.approx(12.5)
    assert row["site_ground_nap_m"] == pytest.approx(1.5)
    assert row["area_m2"] == pytest.approx(50.0)

    path = tmp_path / "3dbag.geojson"
    assert geojson_utils.write_geojson(frame, path, "EPSG:28992", "3dbag") == 1
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["type"] == "FeatureCollection"
    assert "28992" in document["crs"]["properties"]["name"]
    assert list(document["features"][0]["properties"]) == geojson_utils.PROPERTY_ORDER


def test_gba_and_3dbag_empty_schema_match(tmp_path):
    empty_gba = geojson_utils.standardize_gba(gba._empty(), "EPSG:28992")
    empty_3dbag = geojson_utils.standardize_3dbag(tdbag._empty(), "EPSG:28992")
    assert list(empty_gba.columns) == list(empty_3dbag.columns)
    for name, frame in (("gba", empty_gba), ("3dbag", empty_3dbag)):
        path = tmp_path / f"{name}.geojson"
        assert geojson_utils.write_geojson(frame, path, "EPSG:28992", name) == 0
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["type"] == "FeatureCollection"
        assert document["features"] == []
