"""Create a small deterministic local dataset for notebook/validation runs.

The geometry is synthetic (not real 3DBAG/GBA data) and lives inside the
Amsterdam study box in EPSG:28992.  It exercises 1:1 matches, a few
many-to-one merges, a few splits, false negatives, false positives, and
multiple density classes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from shapely.geometry import box

WORK_CRS = "EPSG:28992"


def build(seed: int = 20261205) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    rng = np.random.default_rng(seed)
    tr = Transformer.from_crs("EPSG:4326", WORK_CRS, always_xy=True)
    cx, cy = tr.transform(4.90, 52.37)

    ref_rows = []
    cmp_rows = []
    counter = 0
    # 10 clusters with different spacing -> different 250 m densities.
    for cluster in range(10):
        angle = 2 * np.pi * cluster / 10
        radius = 900.0 if cluster % 2 else 1500.0
        ox = cx + radius * np.cos(angle)
        oy = cy + radius * np.sin(angle)
        spacing = 12.0 + 3.0 * (cluster % 4)
        side = 6 + cluster % 3  # 6..8 buildings per side
        for i in range(side):
            for j in range(side):
                x = ox + i * spacing
                y = oy + j * spacing
                h = float(np.round(rng.uniform(6.0, 28.0), 1))
                ref_id = f"NL.IMBAG.Pand.SYN{counter:06d}"
                ref_rows.append(
                    {
                        "id": ref_id,
                        "height_m": h,
                        "height_nap_m": 5.0 + h,
                        "area_m2": 100.0,
                        "city": "Amsterdam",
                        "orig_height_m": h,
                        "orig_height_nap_m": 5.0 + h,
                        "orig_area_m2": 100.0,
                        "site_ground_nap_m": 5.0,
                        "site_3dbag_id": ref_id,
                        "site_match": "matched",
                        "geometry": box(x, y, x + 10.0, y + 10.0),
                    }
                )
                gba_h = float(np.round(h + rng.normal(0.0, 1.2), 2))
                gba_id = f"GBA_SYN{counter:06d}"
                # Deterministic structural / error cases.
                if counter % 41 == 0:
                    # False negative: no GBA footprint for this reference.
                    pass
                elif counter % 53 == 0 and i + 1 < side:
                    # Overlapping many-to-one style GBA polygon; the neighbour
                    # keeps its own footprint, producing a structural group.
                    cmp_rows.append(
                        {
                            "id": gba_id,
                            "height_m": gba_h,
                            "city": "Amsterdam",
                            "geometry": box(
                                x + 0.6, y + 0.6, x + spacing + 9.4, y + 9.0
                            ),
                        }
                    )
                elif counter % 67 == 0:
                    # One-to-many: two GBA polygons split the reference.
                    cmp_rows.append(
                        {
                            "id": gba_id + "_A",
                            "height_m": gba_h,
                            "city": "Amsterdam",
                            "geometry": box(x + 0.6, y + 0.6, x + 5.2, y + 10.0),
                        }
                    )
                    cmp_rows.append(
                        {
                            "id": gba_id + "_B",
                            "height_m": gba_h + 0.5,
                            "city": "Amsterdam",
                            "geometry": box(x + 4.8, y + 0.6, x + 10.4, y + 10.0),
                        }
                    )
                else:
                    cmp_rows.append(
                        {
                            "id": gba_id,
                            "height_m": gba_h,
                            "city": "Amsterdam",
                            "geometry": box(
                                x + 0.8, y + 0.8, x + 10.8, y + 10.8
                            ),
                        }
                    )
                if counter % 71 == 0:
                    # False positive: an extra GBA footprint beside the cluster.
                    cmp_rows.append(
                        {
                            "id": f"GBA_EXTRA{counter:06d}",
                            "height_m": 8.0,
                            "city": "Amsterdam",
                            "geometry": box(
                                x + 4.0, y + 14.0, x + 12.0, y + 22.0
                            ),
                        }
                    )
                counter += 1

    ref = gpd.GeoDataFrame(ref_rows, geometry="geometry", crs=WORK_CRS)
    cmp = gpd.GeoDataFrame(cmp_rows, geometry="geometry", crs=WORK_CRS)
    return ref, cmp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="validation/data")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref, cmp = build()
    ref.to_file(out / "3DBAG_synthetic.geojson", driver="GeoJSON")
    cmp.to_file(out / "GBA_synthetic.geojson", driver="GeoJSON")
    print(f"wrote {len(ref)} reference and {len(cmp)} compared buildings to {out}")


if __name__ == "__main__":
    main()
