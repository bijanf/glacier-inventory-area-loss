"""Rule U on further pairs, and by part for the western China pair."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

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
    ("Chandra-Bhaga basin", [9111], [9112]),
    ("Ladakh Range", [608], [609]),
    ("Kamchatka", [761], [775, 776, 780, 781, 783, 792]),
    ("Mongolian Altai", [571], [804]),
    ("Mongolian Altai (2010 to 2011)", [571], [572]),
    ("Chersky Range", [382], [784]),
    ("Russian Altai", [408], [776]),
    ("Northern Norway", [738, 739], [742]),
    ("Kenai Peninsula (802)", [802], [799]),
    ("Prince William Sound", [705], [706]),
    ("Qilian basins", [9121], [9122]),
    ("Three-River Headwaters", [9131], [9132]),
    ("Qaidam Basin", [9141], [9142]),
    ("Patagonian Andes", [764], [702]),
)
rows = []
for name, first, second in PAIRS:
    try:
        a, c = load(first)
        b, _ = load(second)
    except FileNotFoundError as e:
        print(name, "file missing:", e.filename, flush=True)
        continue
    crs = f"+proj=laea +lat_0={c.y:.3f} +lon_0={c.x:.3f} +datum=WGS84 +units=m"
    a, b = a.to_crs(crs), b.to_crs(crs)
    ga, gb = a.to_numpy(), b.to_numpy()
    aa, ab = a.area.to_numpy(), b.area.to_numpy()
    tree = shapely.STRtree(ga)
    un = 0.0
    n = 0
    near = 0.0
    for g, ar in zip(gb, ab):
        if ar <= 0:
            continue
        hit = False
        for j in tree.query(g, predicate="intersects"):
            if abs(aa[j] - ar) <= 0.001 * ar and g.symmetric_difference(ga[j]).area <= 0.002 * ar:
                un += ar
                n += 1
                hit = True
                break
        if not hit:
            for j in tree.query(g, predicate="intersects"):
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
            "changed_by_less_than_1pct_share": round(100 * (un + near) / ab.sum(), 1),
        }
    )
    print(rows[-1], flush=True)
# western China by part: polygons of the second inventory assigned to the part of the nearest glacier unit
u = pd.read_csv(R / "evidence/frozen/wchina_unchanged.csv")
b, _ = load([9152])
assert len(b) == len(u), (len(b), len(u))
cen = np.array([[p.centroid.x, p.centroid.y] for p in b.to_numpy()])
units = pd.concat(
    [
        pd.read_csv(R / f"evidence/polygon_pairs_added/wchina_r{k}.csv", usecols=["lon", "lat"]).assign(part=lab)
        for k, lab in ((13, "Central Asia"), (14, "South Asia West"), (15, "South Asia East"))
    ],
    ignore_index=True,
)
_, idx = cKDTree(units[["lon", "lat"]].to_numpy()).query(cen)
u["part"] = units.part.to_numpy()[idx]
for part, d in u.groupby("part"):
    rows.append(
        {
            "pair": f"Western China, {part} part",
            "polygons_first": np.nan,
            "polygons_second": len(d),
            "unchanged_polygons": int(d.unch.sum()),
            "unchanged_share_of_second_epoch_ice_pct": round(100 * d.area[d.unch].sum() / d.area.sum(), 1),
            "changed_by_less_than_1pct_share": round(100 * d.area[d.unch | d.near].sum() / d.area.sum(), 1),
        }
    )
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "evidence/frozen/rule_u_further_pairs.csv", index=False)
