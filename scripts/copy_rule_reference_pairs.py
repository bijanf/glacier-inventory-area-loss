"""Rule on copied polygons for the three pairs of the comparisons on shared
glaciers that are no samples: Austria, the Russian-centre pair of the Caucasus, the second
Alpine pair. A polygon of the second inventory counts as a copy where a polygon of the first differs from it by less
than 0.1% in area and by less than 0.2% of its area in symmetric difference (one equal-area projection)."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from paths import WORK

R = WORK
G = R / "data_external/polygons/glims"


def load(ns):
    geoms = []
    for n in ns:
        fc = json.loads((G / f"glims_subm_{n}.geojson").read_text())["features"]
        geoms += [
            shapely.make_valid(shapely.geometry.shape(f["geometry"]))
            for f in fc
            if f["properties"]["line_type"] == "glac_bound"
        ]
    g = gpd.GeoSeries(geoms, crs="EPSG:4326")
    c = shapely.geometry.Point(
        float(np.mean([p.centroid.x for p in geoms[::20]])), float(np.mean([p.centroid.y for p in geoms[::20]]))
    )
    return g, c


PAIRS = (
    ("Austria (602 to 603)", [602], [603]),
    ("Caucasus, Russian centre (424, 426, 427 to 782)", [424, 426, 427], [782]),
    ("Alps, second group (731 to 710)", [731], [710]),
)
rows = []
for name, first, second in PAIRS:
    a, c = load(first)
    b, _ = load(second)
    crs = f"+proj=laea +lat_0={c.y:.3f} +lon_0={c.x:.3f} +datum=WGS84 +units=m"
    a, b = a.to_crs(crs), b.to_crs(crs)
    ga, gb = a.to_numpy(), b.to_numpy()
    aa, ab = a.area.to_numpy(), b.area.to_numpy()
    tree = shapely.STRtree(ga)
    # the second inventory may cover more ground than the first: shares are given over the polygons that meet a polygon of the first
    un = 0.0
    n = 0
    near = 0.0
    met = 0.0
    for g, ar in zip(gb, ab):
        if ar <= 0:
            continue
        cand = tree.query(g, predicate="intersects")
        if len(cand):
            met += ar
        hit = False
        for j in cand:
            if abs(aa[j] - ar) <= 0.001 * ar and g.symmetric_difference(ga[j]).area <= 0.002 * ar:
                un += ar
                n += 1
                hit = True
                break
        if not hit:
            for j in cand:
                if abs(aa[j] - ar) <= 0.01 * ar and g.symmetric_difference(ga[j]).area <= 0.02 * ar:
                    near += ar
                    break
    rows.append(
        {
            "pair": name,
            "polygons_first": len(ga),
            "polygons_second": len(gb),
            "unchanged_polygons": n,
            "unchanged_share_of_second_epoch_ice_pct": round(100 * un / ab.sum(), 1),
            "unchanged_share_of_ice_that_meets_the_first_inventory_pct": round(100 * un / met, 1) if met else np.nan,
            "changed_by_less_than_1pct_share": round(100 * (un + near) / ab.sum(), 1),
        }
    )
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "evidence/frozen/rule_u_reference_pairs.csv", index=False)
