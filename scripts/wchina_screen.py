"""Rule U for western China: second-epoch polygons (2017 to 2018) that are unchanged against the second Chinese inventory (submission 583)."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely

from paths import WORK

G = Path(WORK / "data_external/polygons/glims")


def load(n):
    fc = json.loads((G / f"glims_subm_{n}.geojson").read_text())["features"]
    fc = [f for f in fc if f["properties"]["line_type"] == "glac_bound"]
    g = gpd.GeoDataFrame(
        {"year": [int(f["properties"]["src_date"][:4]) for f in fc]},
        geometry=[shapely.make_valid(shapely.geometry.shape(f["geometry"])) for f in fc],
        crs="EPSG:4326",
    )
    return g.to_crs("+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=95 +datum=WGS84 +units=m")


a = load(583)
b = load(9152)
a["area"] = a.geometry.area
b["area"] = b.geometry.area
tree = shapely.STRtree(a.geometry.to_numpy())
unch = np.zeros(len(b), bool)
y1 = np.full(len(b), np.nan)
near = np.zeros(len(b), bool)
ga = a.geometry.to_numpy()
aa = a["area"].to_numpy()
ya = a["year"].to_numpy()
for i, (g, ar) in enumerate(zip(b.geometry.to_numpy(), b["area"].to_numpy())):
    cand = tree.query(g.centroid if not g.is_empty else g, predicate="intersects")
    best = None
    for j in cand:
        if best is None or aa[j] > aa[best]:
            best = j
    if best is None:
        continue
    y1[i] = ya[best]
    if abs(aa[best] - ar) <= 0.001 * ar:
        sd = g.symmetric_difference(ga[best]).area
        if sd <= 0.002 * ar:
            unch[i] = True
    if abs(aa[best] - ar) <= 0.01 * ar:
        near[i] = True
b["unch"], b["y1"], b["near"] = unch, y1, near
tot = b["area"].sum()
print(
    f"polygons: first inventory {len(a)}, second {len(b)}; second-epoch polygons with a first-epoch polygon under their centre: {int(b.y1.notna().sum())}"
)
print(
    f"unchanged by rule U: {int(unch.sum())} polygons, {100 * b.loc[unch, 'area'].sum() / tot:.1f}% of the second-epoch ice | area within 1% of the first-epoch polygon: {int(near.sum())} polygons, {100 * b.loc[near, 'area'].sum() / tot:.1f}% of the ice"
)
for lab, m in (
    ("first outline 2005 to 2008", b.y1 <= 2008),
    ("first outline 2009", b.y1 == 2009),
    ("first outline 2010 to 2011", b.y1 >= 2010),
):
    d = b[m]
    if len(d):
        print(
            f"   {lab}: {len(d)} polygons, {d['area'].sum() / 1e6:.0f} km2 | unchanged {100 * d.loc[d.unch, 'area'].sum() / d['area'].sum():.1f}% of the ice | within 1% in area {100 * d.loc[d.near, 'area'].sum() / d['area'].sum():.1f}%"
        )
b[["unch", "near", "y1", "area"]].to_csv(WORK / "evidence" / "frozen" / "wchina_unchanged.csv", index=False)
