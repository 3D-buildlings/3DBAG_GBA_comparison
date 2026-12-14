"""Configuration for the interactive GBA / 3DBAG building downloader.

The reference datasets in ``data/`` and the analysis pipeline use EPSG:28992
(Amersfoort / RD New) as their metric working CRS and EPSG:4326 (WGS84) for
exchange.  The downloader therefore processes everything in EPSG:28992 and,
by default, writes the download files in EPSG:28992 as well.  Set
``BUILDING_OUTPUT_CRS=EPSG:4326`` to write RFC 7946-style WGS84 files instead.
"""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
APP_DIR = BACKEND_DIR.parent
FRONTEND_DIR = APP_DIR / "frontend"
OUTPUT_DIR = APP_DIR / "output"
DATA_DIR = BACKEND_DIR / "data"
BOUNDARY_PATH = DATA_DIR / "netherlands_boundary.geojson"

WGS84 = "EPSG:4326"
WORK_CRS = "EPSG:28992"
OUTPUT_CRS = os.environ.get("BUILDING_OUTPUT_CRS", "EPSG:28992").strip()
SUPPORTED_OUTPUT_CRS = {"EPSG:28992", "EPSG:4326"}

# Nested metric grid: every level halves the previous one, so tile indices
# convert to parents/children with a shift.  Sizes are in metres and anchored
# at the RD origin (0, 0) so a tile id is reproducible forever.
TILE_LEVELS = (
    {"level": 0, "name": "Coarse", "size_m": 8000},
    {"level": 1, "name": "Medium", "size_m": 4000},
    {"level": 2, "name": "Fine", "size_m": 2000},
    {"level": 3, "name": "Very fine", "size_m": 1000},
    {"level": 4, "name": "Detailed", "size_m": 500},
)
DEFAULT_LEVEL = 0

# A tile is offered only if at least this fraction of the grid cell is
# Netherlands land; this drops slivers that merely touch the border.
MIN_TILE_LAND_FRACTION = 0.01
MAX_GRID_CANDIDATES = 12000
MAX_TILES_IN_RESPONSE = 3000

# Selection / download limits.  The area cap matches 100 coarsest-grid tiles;
# the tile and feature caps still bound each request.
MAX_TILES_PER_DOWNLOAD = 100
MAX_SELECTED_AREA_KM2 = (
    MAX_TILES_PER_DOWNLOAD * TILE_LEVELS[0]["size_m"] ** 2 / 1_000_000.0
)
MAX_FEATURES_PER_SOURCE = 500000

# HTTP behaviour.
HTTP_TIMEOUT_S = 180
HTTP_RETRIES = 3
HTTP_BACKOFF_S = 1.5

# GlobalBuildingAtlas viewer WFS.  The WFS refuses requests without a viewer
# session token, so a session is created and refreshed automatically.
GBA_BASE = "https://tubvsig-so2sat-vm1.srv.mwn.de"
GBA_WFS = GBA_BASE + "/geoserver/ows"
GBA_LAYER = "global3D:lod1_global"
GBA_SESSION_TTL_S = 900
GBA_MAX_SESSION_REQUESTS = 200
GBA_REQUEST_BUDGET = 190

# 3DBAG WFS (LoD1.2 2D layer: one polygon per building part, roof heights in
# NAP).  Requests are made with srsName=EPSG:28992 so no reprojection is
# needed for the 3DBAG side.
TDBAG_WFS = "https://data.3dbag.nl/api/BAG3D/wfs"
TDBAG_LAYER = "BAG3D:lod12"
TDBAG_PAGE_SIZE = 2500
TDBAG_MAX_PAGES = 40


def output_crs() -> str:
    """Return the configured output CRS, falling back to EPSG:28992."""
    if OUTPUT_CRS.upper() in SUPPORTED_OUTPUT_CRS:
        return OUTPUT_CRS.upper()
    return WORK_CRS


def level_size(level: int) -> int:
    for item in TILE_LEVELS:
        if item["level"] == level:
            return int(item["size_m"])
    raise ValueError(f"Unknown grid level: {level}")


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
