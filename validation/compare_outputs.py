from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pyogrio
import shapely


def read_geo(path):
    return pyogrio.read_dataframe(path)


def compare_frames(label, a, b):
    if list(a.columns) != list(b.columns):
        print(label, "COLUMN DIFF", set(a.columns) ^ set(b.columns))
        return False
    pd.testing.assert_frame_equal(
        pd.DataFrame(a.drop(columns="geometry", errors="ignore")),
        pd.DataFrame(b.drop(columns="geometry", errors="ignore")),
        check_dtype=False,
        check_exact=True,
    )
    if "geometry" in a.columns:
        if not bool(shapely.equals(a.geometry.values, b.geometry.values).all()):
            print(label, "GEOMETRY DIFF")
            return False
    print(label, "OK", a.shape)
    return True


def main(ref_dir, fast_dir):
    ref_dir, fast_dir = Path(ref_dir), Path(fast_dir)
    ok = True
    for name in (
        "GBA_vs_3DBAG.geojson",
        "GBA_vs_3DBAG_false_positives.geojson",
        "raw/GBA_Amsterdam_Utrecht_raw.geojson",
        "raw/GBA_Amsterdam_Utrecht_lod12_clean.geojson",
        "raw/3DBAG_Amsterdam_Utrecht_lod12_clean.geojson",
    ):
        a = read_geo(ref_dir / name)
        b = read_geo(fast_dir / name)
        ok &= compare_frames(name, a, b)
    for name in (
        "comparison_summary.csv",
        "comparison_category_breakdown.csv",
        "GBA_vs_3DBAG_structural_groups.csv",
        "density_accuracy_summary.csv",
        "grid_size_sensitivity.csv",
        "density_distribution_by_grid.csv",
    ):
        a = pd.read_csv(ref_dir / name, encoding="utf-8-sig")
        b = pd.read_csv(fast_dir / name, encoding="utf-8-sig")
        pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)
        print(name, "OK", a.shape)
    ma = json.loads((ref_dir / "run_metadata.json").read_text(encoding="utf-8"))
    mb = json.loads((fast_dir / "run_metadata.json").read_text(encoding="utf-8"))
    for key in ("input_mode", "results", "cities", "reference_height_definition",
                "compared_height_definition", "notes"):
        if ma[key] != mb[key]:
            ok = False
            print("metadata diff", key)
    for key in ("thresholds",):
        if ma["density_analysis"][key] != mb["density_analysis"][key]:
            ok = False
            print("metadata density diff", key)
    print("metadata core OK" if ok else "metadata DIFF")
    print("ALL OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
