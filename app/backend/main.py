"""FastAPI backend for the interactive GBA / 3DBAG building downloader.

Run from the repository root:

    python -m uvicorn app.backend.main:app --port 8000

The app serves the Leaflet frontend in ``app/frontend`` and exposes:

* ``GET  /api/config``            grid levels and limits
* ``GET  /api/boundary``          simplified Netherlands outline
* ``GET  /api/tiles``             tiles of one level inside a viewport
* ``POST /api/tiles/convert``     retarget a selection to another level
* ``POST /api/tiles/from-boundary`` preview tiles intersecting uploaded GeoJSON
* ``POST /api/downloads``         start a download job
* ``GET  /api/downloads/{id}``    job status / progress
* ``GET  /api/downloads/{id}/file`` download the finished GeoJSON or ZIP
"""

from __future__ import annotations

import shutil
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, gba, grid, tdbag
from .geojson_utils import standardize_3dbag, standardize_gba, write_geojson

SOURCE_LABELS = {"gba": "GBA", "3dbag": "3DBAG"}


@dataclass
class Job:
    id: str
    source: str
    tile_ids: list[str]
    boundary_geojson: dict | None = None
    status: str = "queued"
    progress: int = 0
    message: str = "Queued"
    error: str | None = None
    result: dict | None = None
    files: dict[str, Path] = field(default_factory=dict)
    directory: Path | None = None
    created_at: float = field(default_factory=time.time)


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="download")


class DownloadRequest(BaseModel):
    source: Literal["gba", "3dbag", "both"]
    tiles: list[str] = Field(min_length=1, max_length=config.MAX_TILES_PER_DOWNLOAD)
    boundary_geojson: dict | None = None
    crs: str | None = None


class BoundaryTilesRequest(BaseModel):
    level: int = Field(ge=0, le=len(config.TILE_LEVELS) - 1)
    geojson: dict


class ConvertRequest(BaseModel):
    level: int
    tiles: list[str] = Field(min_length=1, max_length=config.MAX_TILES_PER_DOWNLOAD)


def _log(message: str) -> None:
    print(f"[downloader] {message}", flush=True)


def _update(job_id: str, **changes) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        for key, value in changes.items():
            setattr(job, key, value)


def _public(job: Job) -> dict:
    payload = {
        "id": job.id,
        "source": job.source,
        "tiles": len(job.tile_ids),
        "status": job.status,
        "progress": job.progress,
        "message": job.message,
        "error": job.error,
        "result": job.result,
    }
    if job.status == "done" and job.result is not None:
        payload["result"] = dict(job.result)
        payload["result"]["files"] = {
            key: f"/api/downloads/{job.id}/file?source={key}"
            for key in job.files
        }
    return payload


def _cleanup_old_jobs() -> None:
    cutoff = time.time() - 6 * 3600
    with JOBS_LOCK:
        stale = [
            job_id
            for job_id, job in JOBS.items()
            if job.created_at < cutoff and job.status in ("done", "error")
        ]
        for job_id in stale:
            job = JOBS.pop(job_id)
            if job.directory is not None:
                shutil.rmtree(job.directory, ignore_errors=True)


def _validate_selection(tile_ids: list[str], boundary_geojson: dict | None = None) -> list:
    unique_ids = list(dict.fromkeys(tile_ids))
    tiles = []
    unknown = []
    for tile_id in unique_ids:
        tile = grid.tile_from_id(
            tile_id, include_slivers=boundary_geojson is not None
        )
        if tile is None:
            unknown.append(tile_id)
        else:
            tiles.append(tile)
    if unknown:
        raise HTTPException(
            status_code=400,
            detail="Unknown tile id(s): " + ", ".join(unknown[:10]),
        )
    if boundary_geojson is not None:
        try:
            tiles = grid.clip_tiles_to_boundary(tiles, boundary_geojson)
        except grid.GridError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not tiles:
            raise HTTPException(
                status_code=400,
                detail="The GeoJSON boundary does not overlap the selected tiles.",
            )
    area = sum(tile.area_km2 for tile in tiles)
    if area > config.MAX_SELECTED_AREA_KM2:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Selected area is {area:.1f} km2, above the "
                f"{config.MAX_SELECTED_AREA_KM2:.0f} km2 limit. Select fewer "
                "tiles or a finer granularity."
            ),
        )
    return tiles


def _run_job(job_id: str) -> None:
    job = JOBS[job_id]
    source = job.source
    crs = (job.result or {}).get("crs", config.output_crs())
    tiles = _validate_selection(job.tile_ids, job.boundary_geojson)
    directory = job.directory
    try:
        assert directory is not None
        directory.mkdir(parents=True, exist_ok=True)
        _update(job_id, status="running", progress=5, message="Preparing selection")
        names = ["gba", "3dbag"] if source == "both" else [source]
        total_steps = max(1, len(tiles) * len(names))
        completed = 0

        for name in names:
            label = SOURCE_LABELS[name]
            _update(job_id, message=f"Fetching {label} ({len(tiles)} tile(s))")
            if name == "gba":
                raw, stats = gba.fetch(
                    tiles,
                    progress=lambda done, total, tile_id, features: _tile_progress(
                        job_id, label, done, total, features, completed, total_steps
                    ),
                )
            else:
                raw, stats = tdbag.fetch(
                    tiles,
                    progress=lambda done, total, tile_id, features: _tile_progress(
                        job_id, label, done, total, features, completed, total_steps
                    ),
                )
            completed += len(tiles)
            _update(
                job_id,
                progress=min(88, 5 + int(75 * completed / total_steps)),
                message=f"Standardizing {label} ({len(raw)} buildings)",
            )
            if name == "gba":
                standardized = standardize_gba(raw, crs)
            else:
                standardized = standardize_3dbag(raw, crs)
            path = directory / f"{name}.geojson"
            count = write_geojson(standardized, path, crs, name)
            job.files[name] = path
            job.result = dict(job.result or {})
            counts = dict(job.result.get("counts", {}))
            counts[name] = count
            job.result["counts"] = counts
            stats_map = dict(job.result.get("stats", {}))
            stats_map[name] = stats
            job.result["stats"] = stats_map
            _log(f"job {job.id}: {name} -> {count} features -> {path}")

        if source == "both":
            zip_path = directory / "buildings.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.write(job.files["gba"], "gba.geojson")
                archive.write(job.files["3dbag"], "3dbag.geojson")
            job.files["zip"] = zip_path

        # Publish the latest complete result next to the app; only do this once
        # every requested source succeeded, so a failed job never replaces the
        # canonical files with a partial result.
        for name in ("gba", "3dbag"):
            if name in job.files:
                shutil.copyfile(job.files[name], config.OUTPUT_DIR / f"{name}.geojson")

        job.result = dict(job.result or {})
        job.result.update(
            {
                "crs": crs,
                "tile_count": len(tiles),
                "area_km2": round(sum(tile.area_km2 for tile in tiles), 3),
                "counts": job.result.get("counts", {}),
            }
        )
        _update(
            job_id,
            status="done",
            progress=100,
            message=(
                "Download ready: "
                + ", ".join(
                    f"{SOURCE_LABELS[key]} {job.result['counts'].get(key, 0)} buildings"
                    for key in job.result["counts"]
                )
            ),
        )
        _log(f"job {job.id} finished")
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        message = str(exc) if str(exc) else type(exc).__name__
        _update(job_id, status="error", message=message, error=message, progress=100)
        _log(f"job {job_id} failed: {message}")


def _tile_progress(job_id, label, done, total, features, completed_offset, total_steps):
    step = completed_offset + done
    percent = 5 + int(75 * step / max(1, total_steps))
    _update(
        job_id,
        progress=min(90, percent),
        message=f"{label}: tile {done}/{total} ({features} features)",
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    grid.prepare()
    _log(f"grid ready: {len(grid.boundary_geojson()['features'])} boundary feature(s)")
    _log(f"frontend: {config.FRONTEND_DIR}")
    _log(f"output: {config.OUTPUT_DIR} (CRS {config.output_crs()})")
    yield
    EXECUTOR.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Netherlands building downloader (GBA + 3DBAG)", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(config.FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(config.FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    with JOBS_LOCK:
        active = sum(1 for job in JOBS.values() if job.status in ("queued", "running"))
    return {"status": "ok", "active_jobs": active, "crs": config.output_crs()}


@app.get("/api/config")
def api_config() -> dict:
    return {
        "levels": [
            {
                "level": item["level"],
                "name": item["name"],
                "size_m": item["size_m"],
            }
            for item in config.TILE_LEVELS
        ],
        "default_level": config.DEFAULT_LEVEL,
        "output_crs": config.output_crs(),
        "max_tiles": config.MAX_TILES_PER_DOWNLOAD,
        "max_area_km2": config.MAX_SELECTED_AREA_KM2,
        "max_features": config.MAX_FEATURES_PER_SOURCE,
        "center": [5.35, 52.18],
        "zoom": 8,
        "sources": {
            "gba": {
                "label": "GBA LoD1",
                "service": config.GBA_BASE,
                "license": "CC BY-NC 4.0 (GlobalBuildingAtlas)",
            },
            "3dbag": {
                "label": "3DBAG LoD1.2",
                "service": config.TDBAG_WFS,
                "license": "CC BY 4.0 (3DBAG / TU Delft)",
            },
        },
    }


@app.get("/api/boundary")
def api_boundary() -> JSONResponse:
    return JSONResponse(grid.boundary_geojson())


@app.get("/api/tiles")
def api_tiles(
    level: int = Query(..., ge=0, le=len(config.TILE_LEVELS) - 1),
    bbox: str = Query(..., description="west,south,east,north in EPSG:4326"),
) -> dict:
    try:
        west, south, east, north = (float(value) for value in bbox.split(","))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="bbox must be 'west,south,east,north'")
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise HTTPException(status_code=400, detail="Invalid bbox coordinates")
    try:
        tiles = grid.tiles_in_bbox(level, (west, south, east, north))
    except grid.GridError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if len(tiles) > config.MAX_TILES_IN_RESPONSE:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{len(tiles)} tiles would be displayed at this granularity. "
                "Zoom in or choose a coarser granularity."
            ),
        )
    return {
        "level": level,
        "size_m": config.level_size(level),
        "count": len(tiles),
        "tiles": [grid.tile_feature(tile) for tile in tiles],
    }


@app.post("/api/tiles/convert")
def api_convert(payload: ConvertRequest) -> dict:
    if payload.level not in {item["level"] for item in config.TILE_LEVELS}:
        raise HTTPException(status_code=400, detail=f"Unknown grid level: {payload.level}")
    try:
        tiles, reduced = grid.convert_tiles(payload.level, payload.tiles)
    except grid.GridError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "level": payload.level,
        "reduced": reduced,
        "count": len(tiles),
        "tiles": [grid.tile_feature(tile) for tile in tiles],
    }


@app.post("/api/tiles/from-boundary")
def api_tiles_from_boundary(payload: BoundaryTilesRequest) -> dict:
    try:
        tiles, boundary = grid.tiles_for_boundary(payload.level, payload.geojson)
    except grid.GridError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not tiles:
        raise HTTPException(
            status_code=400,
            detail="The GeoJSON boundary contains no downloadable area in the Netherlands.",
        )
    if len(tiles) > config.MAX_TILES_PER_DOWNLOAD:
        raise HTTPException(
            status_code=400,
            detail=(
                f"The boundary intersects {len(tiles)} tiles at this granularity; "
                f"the per-download limit is {config.MAX_TILES_PER_DOWNLOAD}. "
                "Choose a coarser granularity or a smaller boundary."
            ),
        )
    area = round(sum(tile.area_km2 for tile in tiles), 3)
    if area > config.MAX_SELECTED_AREA_KM2:
        raise HTTPException(
            status_code=400,
            detail=(
                f"The boundary covers {area:.1f} km2, above the "
                f"{config.MAX_SELECTED_AREA_KM2:.0f} km2 limit."
            ),
        )
    return {
        "level": payload.level,
        "count": len(tiles),
        "area_km2": area,
        "boundary": grid.geometry_feature(boundary),
        "tiles": [grid.tile_feature(tile) for tile in tiles],
    }


@app.post("/api/downloads", status_code=202)
def api_create_download(payload: DownloadRequest) -> dict:
    _cleanup_old_jobs()
    crs = (payload.crs or config.output_crs()).upper()
    if crs not in config.SUPPORTED_OUTPUT_CRS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported output CRS {crs}; use one of "
            + ", ".join(sorted(config.SUPPORTED_OUTPUT_CRS)),
        )
    tiles = _validate_selection(payload.tiles, payload.boundary_geojson)
    job_id = uuid.uuid4().hex[:12]
    job = Job(
        id=job_id,
        source=payload.source,
        tile_ids=[tile.id for tile in tiles],
        boundary_geojson=payload.boundary_geojson,
        result={"crs": crs},
        directory=config.OUTPUT_DIR / job_id,
    )
    with JOBS_LOCK:
        JOBS[job_id] = job
    EXECUTOR.submit(_run_job, job_id)
    _log(
        f"job {job_id} queued: source={payload.source} tiles={len(tiles)} "
        f"area={sum(tile.area_km2 for tile in tiles):.2f} km2 crs={crs}"
    )
    return _public(job)


@app.get("/api/downloads/{job_id}")
def api_job(job_id: str) -> dict:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown download job")
    return _public(job)


@app.get("/api/downloads/{job_id}/file")
def api_job_file(job_id: str, source: str = Query(...)) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        path = job.files.get(source) if job is not None else None
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown download job")
    if job.status != "done" or path is None:
        raise HTTPException(status_code=409, detail="Download is not ready")
    if not Path(path).exists():
        raise HTTPException(status_code=410, detail="Download file is no longer available")
    if source == "zip":
        return FileResponse(
            path,
            media_type="application/zip",
            filename=f"buildings_{job_id[:8]}.zip",
        )
    return FileResponse(
        path,
        media_type="application/geo+json",
        filename=f"{source}.geojson",
    )
