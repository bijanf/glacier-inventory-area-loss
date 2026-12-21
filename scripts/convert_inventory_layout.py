"""Write the outlines of an inventory from a public repository in the layout of the glacier database files.

The overlay reads one GeoJSON file per inventory with the attributes of the
glacier database. Inventories that are published outside the database come as
shapefiles or GeoPackage files; this script writes them in that layout under a
number chosen by the user (numbers from 9000 mark inventories from outside the
database). Every polygon becomes one outline with its own identifier, a date
and its area. The date is the nominal year of the inventory, or the date read
from a column that holds the identifier of the satellite scene.

Usage:  python convert_inventory_layout.py OUT_DIR NUMBER YEAR SCENE_COLUMN FILE [FILE ...]     (SCENE_COLUMN "-" for none)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

DATE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-/.]?(0[1-9]|1[0-2])[-/.]?([0-3]\d)(?!\d)")


def scene_date(text: object, year: int) -> str:
    """Date of a satellite scene from its identifier, if it lies within two years of the nominal year."""
    for m in DATE.finditer(str(text)):
        if abs(int(m.group(1)) - year) <= 2:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}T00:00:00"
    return f"{year}-08-15T00:00:00"


def main(out_dir: Path, number: int, year: int, column: str, files: list[Path]) -> None:
    frames = []
    for f in files:
        g = gpd.read_file(f)
        g["source_file"] = f.name
        frames.append(g.to_crs("EPSG:4326"))
    g = pd.concat(frames, ignore_index=True)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].reset_index(drop=True)
    g["geometry"] = shapely.make_valid(g.geometry.to_numpy())
    g = g.explode(index_parts=False).reset_index(drop=True)
    g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
    area = g.geometry.to_crs("ESRI:54034").area / 1e6  # cylindrical equal-area, km2
    feats = []
    for i, (geom, a) in enumerate(zip(g.geometry, area)):
        date = scene_date(g[column].iloc[i], year) if column != "-" and column in g else f"{year}-08-15T00:00:00"
        feats.append(
            {
                "type": "Feature",
                "geometry": shapely.geometry.mapping(geom),
                "properties": {
                    "anlys_id": number * 100000 + i,
                    "glac_id": f"X{number}_{i}",
                    "subm_id": number,
                    "line_type": "glac_bound",
                    "src_date": date,
                    "db_area": round(float(a), 6),
                    "glac_name": None,
                },
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"glims_subm_{number}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    years = pd.Series([f["properties"]["src_date"][:4] for f in feats]).value_counts().to_dict()
    print(number, len(feats), "polygons |", round(float(area.sum()), 1), "km2 | years", years, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], [Path(v) for v in sys.argv[5:]])
