from __future__ import annotations

import pytest

import pipeline_lib as p
from pipeline_stages import RunConfig
from validation.validate_optimizations import compare_results, grid_frames, mixed_frames


def test_mixed_structural_cases_match_reference_exactly():
    ref, cmp = mixed_frames()
    reference = p.compare_datasets(ref, cmp, "MIX_TEST", engine="reference")
    for engine in ("scalar", "vectorized"):
        optimized = p.compare_datasets(
            ref, cmp, "MIX_TEST", engine="fast", pair_engine=engine
        )
        failures = []
        assert compare_results(reference, optimized, engine, failures), failures


def test_vectorized_and_parallel_grid_match_reference_exactly():
    ref, cmp = grid_frames(30, 30)
    reference = p.compare_datasets(ref, cmp, "GRID_TEST", engine="reference")
    sequential = p.compare_datasets(
        ref, cmp, "GRID_TEST", engine="fast", pair_engine="vectorized", n_jobs=1
    )
    failures = []
    assert compare_results(reference, sequential, "sequential", failures), failures
    parallel = p.compare_datasets(
        ref, cmp, "GRID_TEST", engine="fast", pair_engine="vectorized", n_jobs=4
    )
    failures = []
    assert compare_results(reference, parallel, "parallel", failures), failures


def test_max_height_mode_matches_reference():
    ref, cmp = mixed_frames()
    reference = p.compare_datasets(
        ref, cmp, "MAX_TEST", height_mode="max", engine="reference"
    )
    optimized = p.compare_datasets(
        ref, cmp, "MAX_TEST", height_mode="max", engine="fast", pair_engine="scalar"
    )
    failures = []
    assert compare_results(reference, optimized, "max", failures), failures


def test_run_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        RunConfig(out="out", n_jobs=0).validate()
    with pytest.raises(ValueError):
        RunConfig(out="out", backend="gpu").validate()
    with pytest.raises(ValueError):
        RunConfig(out="out", engine="cuda").validate()
    with pytest.raises(ValueError):
        RunConfig(out="out", pair_engine="unknown").validate()
    with pytest.raises(ValueError):
        RunConfig(out="out", gba_tile_step=0).validate()


def test_downloads_disabled_rejects_missing_local_files(tmp_path):
    import input_sources as ins
    from pipeline_stages import prepare_run

    with pytest.raises(ins.InputSelectionError, match="downloads are disabled"):
        prepare_run(
            RunConfig(
                out=tmp_path / "out",
                gba_file=str(tmp_path / "missing_gba.geojson"),
                bag_file=str(tmp_path / "missing_bag.geojson"),
                allow_downloads=False,
            )
        )
