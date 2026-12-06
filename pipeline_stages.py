"""Stage orchestration for the 3DBAG-GBA comparison pipeline.

The original ``run_pipeline.main`` was a single long function.  This module
keeps the *same* sequence of operations, the same filenames, and the same
scientific definitions, but exposes each processing stage separately so the
notebook can execute, time, and inspect it interactively.

``run_pipeline.main`` delegates to :func:`run_all`, so the command-line
pipeline and the notebook share one execution path.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import pandas as pd

import input_sources as inputs
import pipeline_lib as p
import run_pipeline as rp
from density_analysis import GRID_SIZES_M, PRIMARY_GRID_SIZE_M, run_density_analysis


# ---------------------------------------------------------------------------
# Configuration and state
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    """All user-facing pipeline settings in one place."""

    out: str | Path
    work: str | Path | None = None
    gba_file: str | None = None
    bag_file: str | None = None
    allow_downloads: bool = True
    gba_tile_step: float = 0.03
    threads: int = 8
    figures: bool = False
    figures_strict: bool = True
    n_jobs: int = 1
    backend: str = "threads"
    parse_jobs: int = 1
    parse_backend: str = "threads"
    show_progress: bool = True
    engine: str = "fast"
    pair_engine: str = "auto"
    h3: bool = False
    h3_resolution: int = 8
    open_paper_figures: bool = False
    open_study_area: bool = False
    open_matching_examples: bool = False

    def validate(self) -> None:
        if int(self.threads) < 1:
            raise ValueError("threads must be >= 1")
        if int(self.n_jobs) < 1:
            raise ValueError("n_jobs must be >= 1")
        if int(self.parse_jobs) < 1:
            raise ValueError("parse_jobs must be >= 1")
        if self.backend not in ("threads", "processes"):
            raise ValueError("backend must be 'threads' or 'processes'")
        if self.parse_backend not in ("threads", "processes"):
            raise ValueError("parse_backend must be 'threads' or 'processes'")
        if self.engine not in ("fast", "reference"):
            raise ValueError("engine must be 'fast' or 'reference'")
        if self.pair_engine not in ("auto", "scalar", "vectorized"):
            raise ValueError("pair_engine must be 'auto', 'scalar', or 'vectorized'")
        if float(self.gba_tile_step) <= 0:
            raise ValueError("gba_tile_step must be positive")
        if int(self.h3_resolution) < 0 or int(self.h3_resolution) > 15:
            raise ValueError("h3_resolution must be in [0, 15]")


@dataclass
class RunState:
    """Mutable state passed between stages (also used for notebook inspection)."""

    config: RunConfig
    out: Path | None = None
    work: Path | None = None
    raw_dir: Path | None = None
    selection: object | None = None
    environment: dict = field(default_factory=dict)
    input_summary: dict = field(default_factory=dict)
    city_boxes: dict = field(default_factory=dict)
    local_info: dict = field(default_factory=dict)
    ref_height_definition: str = rp.REF_DEF
    ref: gpd.GeoDataFrame | None = None
    cmp: gpd.GeoDataFrame | None = None
    site_map: dict = field(default_factory=dict)
    assigned: dict = field(default_factory=dict)
    res: dict | None = None
    counts: dict = field(default_factory=dict)
    groups: pd.DataFrame | None = None
    main_result: gpd.GeoDataFrame | None = None
    false_positives_result: gpd.GeoDataFrame | None = None
    density_result: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    stages_done: list = field(default_factory=list)
    figure_error: str | None = None


@contextmanager
def _stage(state: RunState, name: str, message: str | None = None):
    """Time a stage and record it on the state (also on failure)."""
    if message:
        p.log(message)
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        state.timings[name] = elapsed
        state.stages_done.append(name)
        p.log(f"[time] {name}: {_format_seconds(elapsed)}")


def _format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)} min {sec:.1f} s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours} h {minutes} min {sec:.0f} s"


def _require(state: RunState, *names: str) -> None:
    missing = []
    for name in names:
        value = getattr(state, name, None)
        if value is None:
            missing.append(name)
        elif isinstance(value, (dict, list, tuple, set)) and len(value) == 0:
            missing.append(name)
    if missing:
        raise RuntimeError(
            "Pipeline stage order error: missing " + ", ".join(missing)
            + ". Run the earlier notebook stages in order."
        )


# ---------------------------------------------------------------------------
# Stage 1: environment, input selection, directories
# ---------------------------------------------------------------------------


def prepare_run(config: RunConfig) -> RunState:
    """Validate the environment, select local/online inputs, create paths."""
    config.validate()
    state = RunState(config=config)
    requested_gba = (
        Path(config.gba_file).expanduser()
        if config.gba_file
        else inputs.DEFAULT_GBA_FILE
    )
    requested_bag = (
        Path(config.bag_file).expanduser()
        if config.bag_file
        else inputs.DEFAULT_BAG_FILE
    )
    dataset_dirs = sorted({str(requested_gba.parent), str(requested_bag.parent)})
    environment = inputs.verify_environment(rp.ROOT, dataset_dirs=dataset_dirs)
    if not config.allow_downloads:
        missing_inputs = [
            str(path)
            for path in (requested_gba, requested_bag)
            if not path.is_file()
        ]
        if missing_inputs:
            raise inputs.InputSelectionError(
                "Dataset downloads are disabled for this run (allow_downloads=False). "
                "Missing local input file(s): "
                + ", ".join(missing_inputs)
                + ". Provide both GBA_FILE and BAG_FILE as readable local vector "
                "files; the notebook will not switch to Online Mode."
            )
    selection = inputs.select_inputs(config.gba_file, config.bag_file)
    if not config.allow_downloads and selection.mode != "local":
        raise inputs.InputSelectionError(
            "Dataset downloads are disabled for this run (allow_downloads=False). "
            "Provide both GBA_FILE and BAG_FILE as readable local vector files; "
            "the notebook will not switch to Online Mode."
        )
    input_summary = inputs.environment_and_input_summary(selection, environment)

    out = Path(config.out).resolve()
    work = Path(config.work).resolve() if config.work else out / "work"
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

    state.out = out
    state.work = work
    state.raw_dir = raw_dir
    state.selection = selection
    state.environment = environment
    state.input_summary = input_summary
    state.city_boxes = rp.city_boxes_rd()
    p.log(f"Input mode: {selection.mode}")
    return state


# ---------------------------------------------------------------------------
# Stage 2: GBA input
# ---------------------------------------------------------------------------


def load_gba_input(state: RunState) -> RunState:
    """Load/normalize the GBA layer (local file or live WFS)."""
    _require(state, "out")
    with _stage(state, "gba_input", "Preparing the GBA comparison layer ..."):
        if state.selection.mode == "online":
            if not state.config.allow_downloads:
                raise RuntimeError(
                    "GBA download blocked: allow_downloads=False. "
                    "Provide a local GBA file."
                )
            cmp = rp.fetch_gba_tiled(
                state.work,
                state.config.gba_tile_step,
                show_progress=state.config.show_progress,
            )
            state.cmp = gpd.GeoDataFrame(cmp, geometry="geometry", crs=p.WORK_CRS)
        else:
            gba_gdf, gba_info = inputs.load_local_gba(
                state.selection.gba_path, state.city_boxes
            )
            state.cmp = rp.normalize_gba(
                gba_gdf,
                state.city_boxes,
                id_col=gba_info["id_column"],
                height_col=gba_info["height_column"],
            )
            del gba_gdf
            gc.collect()
            p.log(
                f"Local GBA input features: {gba_info['feature_count']:,}; "
                f"normalized comparison features: {len(state.cmp):,}."
            )
            state.local_info["gba"] = gba_info
    return state


# ---------------------------------------------------------------------------
# Stage 3: 3DBAG input
# ---------------------------------------------------------------------------


def load_3dbag_input(state: RunState) -> RunState:
    """Load/download and normalize the 3DBAG reference layer."""
    _require(state, "out")
    with _stage(state, "tdbag_input", "Preparing the 3DBAG reference layer ..."):
        if state.selection.mode == "online":
            if not state.config.allow_downloads:
                raise RuntimeError(
                    "3DBAG download blocked: allow_downloads=False. "
                    "Provide a local 3DBAG file."
                )
            index_path = state.work / "tile_index.fgb"
            if not index_path.exists():
                p.log("downloading 3DBAG tile index ...")
                if not rp.download(rp.TILE_INDEX_URL, index_path):
                    raise RuntimeError("could not download the 3DBAG tile index")
            tiles = rp.select_tiles(index_path)
            tile_files = rp.download_tiles(
                tiles,
                state.work,
                state.config.threads,
                show_progress=state.config.show_progress,
            )
            wfs_input = rp.build_3dbag_wfs_input(
                tile_files,
                state.city_boxes,
                state.raw_dir,
                n_jobs=state.config.parse_jobs,
                backend=state.config.parse_backend,
                show_progress=state.config.show_progress,
            )
            bag_gdf, bag_info = inputs.load_local_3dbag(
                wfs_input, state.city_boxes
            )
        else:
            bag_gdf, bag_info = inputs.load_local_3dbag(
                state.selection.bag_path, state.city_boxes
            )
        clean_ref, ref, site_map = inputs.build_3dbag_layers_from_local(
            bag_gdf, state.raw_dir, state.city_boxes, bag_info
        )
        state.ref_height_definition = bag_info["height_definition"]
        del bag_gdf, clean_ref
        gc.collect()
        p.log(
            f"3DBAG input features: {bag_info['feature_count']:,}; "
            f"normalized reference features: {len(ref):,}."
        )
        state.local_info["tdbag"] = bag_info
        state.ref = ref
        state.site_map = site_map
    return state


# ---------------------------------------------------------------------------
# Stage 4: matching and comparison outputs
# ---------------------------------------------------------------------------


def run_matching(state: RunState) -> RunState:
    """Run the overlap-graph matching and write the primary comparison files."""
    _require(state, "ref", "cmp")
    with _stage(state, "matching", "Running GBA vs 3DBAG matching ..."):
        p.SLIM_OUTPUT = True
        res = p.compare_datasets(
            state.ref,
            state.cmp,
            "GBA_vs_3DBAG",
            height_mode="50p",
            n_jobs=state.config.n_jobs,
            backend=state.config.backend,
            show_progress=state.config.show_progress,
            engine=state.config.engine,
            pair_engine=state.config.pair_engine,
        )
        state.res = res
        state.counts = res["counts"]
        state.groups = res["groups"]
        state.assigned = rp.assign_cmp_to_ref(res["groups"], state.ref, state.cmp)
        for key in ("pairs", "reference", "compared"):
            res.pop(key, None)
        gc.collect()

        state.main_result = res["main"]
        state.false_positives_result = res["false_positives"]
        p.write_geojson(state.main_result, state.out / "GBA_vs_3DBAG.geojson")
        p.write_geojson(
            state.false_positives_result,
            state.out / "GBA_vs_3DBAG_false_positives.geojson",
        )
        groups = state.groups
        if groups is not None and not groups.empty:
            structural = groups[
                (pd.to_numeric(groups["n_3dbag_in_group"], errors="coerce") > 1)
                | (pd.to_numeric(groups["n_compared_in_group"], errors="coerce") > 1)
            ].copy()
        else:
            structural = groups
        structural.to_csv(
            state.out / "GBA_vs_3DBAG_structural_groups.csv",
            index=False,
            encoding="utf-8-sig",
        )
        del structural
        state.ref = None
        gc.collect()

        if state.selection.mode == "local":
            p.log(
                f"Comparison feature filters: reference "
                f"{state.local_info['tdbag']['feature_count']:,} "
                f"-> {state.counts['reference_count']:,}; GBA "
                f"{state.local_info['gba']['feature_count']:,} "
                f"-> {state.counts['compared_count']:,}."
            )
    return state


# ---------------------------------------------------------------------------
# Stage 5: summary tables and raw layers
# ---------------------------------------------------------------------------


def write_comparison_tables(state: RunState) -> RunState:
    """Write summary CSVs and the clean/raw GBA and 3DBAG layers."""
    _require(state, "counts", "cmp")
    with _stage(state, "comparison_tables", "Writing summary tables and raw layers ..."):
        union_bbox = (
            min(v[0] for v in rp.CITIES.values()),
            min(v[1] for v in rp.CITIES.values()),
            max(v[2] for v in rp.CITIES.values()),
            max(v[3] for v in rp.CITIES.values()),
        )
        area_km2 = sum(p.bbox_area_km2(v) for v in rp.CITIES.values())
        wide, long = p.build_summary_tables(
            [{"comparison": "GBA_vs_3DBAG", "counts": state.counts}],
            union_bbox,
            area_km2,
        )
        wide["height_3dbag_definition"] = state.ref_height_definition
        wide["height_compared_definition"] = rp.CMP_DEF
        wide["height_mode_used"] = "site_lod12_reference"
        wide["notes"] = rp.NOTES
        wide.to_csv(state.out / "comparison_summary.csv", index=False, encoding="utf-8-sig")
        long.to_csv(
            state.out / "comparison_category_breakdown.csv",
            index=False,
            encoding="utf-8-sig",
        )
        rp.build_gba_outputs(
            state.cmp, state.site_map, state.assigned, state.raw_dir
        )
        state.cmp = None
        gc.collect()
    return state


# ---------------------------------------------------------------------------
# Stage 6: density analysis
# ---------------------------------------------------------------------------


def run_density_stage(state: RunState) -> RunState:
    """Run the 100/250/500 m density-stratified accuracy analysis."""
    _require(state, "main_result", "groups", "counts")
    with _stage(state, "density_analysis", "Running density-stratified analysis ..."):
        state.provenance = {
            "input_mode": state.selection.mode,
            "gba_source": (
                str(state.selection.gba_path)
                if state.selection.gba_path
                else f"GBA viewer WFS ({p.GBA_WFS})"
            ),
            "tdbag_source": (
                str(state.selection.bag_path)
                if state.selection.bag_path
                else (
                    f"3DBAG WFS {rp.WFS_LAYER} all BuildingParts ({rp.WFS_URL}) "
                    f"+ CityJSON {rp.TDBAG_RELEASE} 3D heights"
                )
            ),
            "remote_dataset_retrieval": state.selection.remote_dataset_retrieval,
            "gba": state.local_info.get("gba", {}),
            "tdbag": state.local_info.get("tdbag", {}),
        }
        state.density_result = run_density_analysis(
            out_dir=state.out,
            main=state.main_result,
            false_positives=state.false_positives_result,
            groups=state.groups,
            counts=state.counts,
            provenance=state.provenance,
            grid_sizes_m=GRID_SIZES_M,
            primary_grid_size_m=PRIMARY_GRID_SIZE_M,
            reference_height_definition=state.ref_height_definition,
            compared_height_definition=rp.CMP_DEF,
        )
    return state


# ---------------------------------------------------------------------------
# Stage 7: metadata, archives, figures
# ---------------------------------------------------------------------------


def write_metadata(state: RunState) -> RunState:
    """Write run_metadata.json (same keys and values as the original run)."""
    _require(state, "res", "provenance", "density_result", "counts")
    with _stage(state, "metadata", "Writing run metadata ..."):
        meta = {
            "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "input_mode": state.selection.mode,
            "input_selection_reason": state.selection.reason,
            "input_selection": state.input_summary,
            "gba_source": state.provenance["gba_source"],
            "tdbag_source": state.provenance["tdbag_source"],
            "remote_dataset_retrieval": state.selection.remote_dataset_retrieval,
            "environment_verification": state.environment,
            "local_inputs": state.local_info,
            "tdbag_version": rp.TDBAG_RELEASE if state.selection.mode == "online" else None,
            "tdbag_version_note": (
                "3DBAG WFS BAG3D:lod12 all BuildingParts; 3D heights from pinned "
                "CityJSON release v2025.09.03. The live WFS may change over time."
                if state.selection.mode == "online"
                else "Not verifiable from the local file contents; no release metadata is embedded."
            ),
            "cities": {k: list(v) for k, v in rp.CITIES.items()},
            "reference_height_definition": state.ref_height_definition,
            "compared_height_definition": rp.CMP_DEF,
            "results": {"GBA_vs_3DBAG": state.counts},
            "density_analysis": {
                "primary_grid_size_m": PRIMARY_GRID_SIZE_M,
                "grid_sizes_m": list(GRID_SIZES_M),
                "thresholds": state.density_result["thresholds"],
                "outputs": state.density_result["outputs"],
            },
            "outputs": {
                "GBA_vs_3DBAG": str(state.out / "GBA_vs_3DBAG.geojson"),
                "GBA_vs_3DBAG_false_positives": str(
                    state.out / "GBA_vs_3DBAG_false_positives.geojson"
                ),
                "GBA_vs_3DBAG_structural_groups_csv": str(
                    state.out / "GBA_vs_3DBAG_structural_groups.csv"
                ),
                "comparison_summary_csv": str(state.out / "comparison_summary.csv"),
                "comparison_category_breakdown_csv": str(
                    state.out / "comparison_category_breakdown.csv"
                ),
                "density_accuracy_summary_csv": state.density_result["outputs"][
                    "summary_csv"
                ],
                "density_analysis_report_md": state.density_result["outputs"][
                    "report_md"
                ],
                "grid_size_sensitivity_csv": state.density_result["outputs"][
                    "sensitivity_csv"
                ],
            },
            "software_versions": rp._software_versions(),
            "notes": rp.NOTES,
        }
        meta_path = state.out / "run_metadata.json"
        meta_path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        state.res.pop("main", None)
        state.res.pop("false_positives", None)
        state.res.pop("groups", None)
        state.main_result = None
        state.false_positives_result = None
        state.groups = None
        gc.collect()
    return state


def write_archives(state: RunState) -> RunState:
    """Create the three ZIP archives exactly as the original pipeline does."""
    with _stage(state, "archives", "Creating ZIP archives ..."):
        with zipfile.ZipFile(
            state.out / "comparison_outputs.zip", "w", compression=zipfile.ZIP_DEFLATED
        ) as zf:
            for name in (
                "GBA_vs_3DBAG.geojson",
                "GBA_vs_3DBAG_false_positives.geojson",
                "GBA_vs_3DBAG_structural_groups.csv",
                "comparison_summary.csv",
                "comparison_category_breakdown.csv",
                "run_metadata.json",
            ):
                zf.write(state.out / name, arcname=name)
        with zipfile.ZipFile(
            state.raw_dir / "lod12_clean.zip", "w", compression=zipfile.ZIP_DEFLATED
        ) as zf:
            for name in (
                "3DBAG_Amsterdam_Utrecht_lod12_clean.geojson",
                "GBA_Amsterdam_Utrecht_lod12_clean.geojson",
            ):
                zf.write(state.raw_dir / name, arcname=name)
        with zipfile.ZipFile(
            state.out / "density_analysis_outputs.zip",
            "w",
            compression=zipfile.ZIP_DEFLATED,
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
                zf.write(state.out / name, arcname=name)
    return state


def run_figures(state: RunState) -> RunState:
    """Generate the complete figures/ folder when requested."""
    if not state.config.figures:
        return state
    with _stage(state, "figures", "Generating figures ..."):
        import make_figures_folder

        try:
            make_figures_folder.generate_figures(state.out)
        except Exception as exc:
            if state.config.figures_strict:
                raise
            state.figure_error = str(exc)
            p.log(
                "WARNING: optional figure generation failed: "
                f"{exc}. The comparison and density outputs are unaffected."
            )
    return state


def run_h3(state: RunState) -> RunState:
    """Run the optional H3 density analysis in-process."""
    if not state.config.h3:
        return state
    with _stage(state, "h3_analysis", "Running H3 density analysis ..."):
        import h3_analysis

        old_argv = sys.argv
        try:
            sys.argv = [
                "h3_analysis.py",
                "--out",
                str(state.out),
                "--resolution",
                str(state.config.h3_resolution),
            ]
            h3_analysis.main()
        finally:
            sys.argv = old_argv
    return state


def log_summary(state: RunState) -> None:
    """Print the same end-of-run summary as the reference pipeline."""
    counts = state.counts
    p.log(f"input mode: {state.selection.mode}")
    p.log(f"remote dataset retrieval used: {state.selection.remote_dataset_retrieval}")
    p.log(f"matched reference: {counts['matched_reference_count']}")
    p.log(
        f"false negatives: {counts['false_negative_count']}, "
        f"false positives: {counts['false_positive_count']}"
    )
    p.log(
        f"height MAE: {counts['height_mae_m']}, RMSE: {counts['height_rmse_m']}, "
        f"MAPE: {counts['height_mape_pct']}"
    )
    p.log(f"outputs written to {state.out}")


# ---------------------------------------------------------------------------
# Full run (CLI)
# ---------------------------------------------------------------------------


def run_all(config: RunConfig) -> RunState:
    """Execute every stage in the original order."""
    state = prepare_run(config)
    load_gba_input(state)
    load_3dbag_input(state)
    run_matching(state)
    write_comparison_tables(state)
    run_density_stage(state)
    write_metadata(state)
    write_archives(state)
    run_h3(state)
    run_figures(state)
    log_summary(state)
    return state
