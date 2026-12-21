"""Rule U for the Kamchatka sample: unchanged polygons of the second inventory inside the sample (polygons whose centre lies within 3 km of the centre of a unit of the sample, or that hold the centre of a unit), by second submission."""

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
    geoms, sub = [], []
    for n in ns:
        for f in json.loads((G / f"glims_subm_{n}.geojson").read_text())["features"]:
            if f["properties"]["line_type"] == "glac_bound":
                geoms.append(shapely.make_valid(shapely.geometry.shape(f["geometry"])))
                sub.append(n)
    return gpd.GeoDataFrame({"subm": sub}, geometry=geoms, crs="EPSG:4326")


a, b = load([761]), load([775, 776, 780, 781, 783, 792])
u = pd.read_csv(R / "evidence/polygon_pairs_added/added_r10.csv", low_memory=False)
u = u[(u.A1 > 0) & (u.A2 > 0)]
crs = f"+proj=laea +lat_0={u.lat.mean():.3f} +lon_0={u.lon.mean():.3f} +datum=WGS84 +units=m"
a, b = a.to_crs(crs), b.to_crs(crs)
up = gpd.GeoSeries(gpd.points_from_xy(u.lon, u.lat), crs="EPSG:4326").to_crs(crs)
tree_u = cKDTree(np.c_[up.x, up.y])
cb = np.c_[b.geometry.centroid.x, b.geometry.centroid.y]
dist, idx = tree_u.query(cb)
b["in_sample"] = dist <= 3000
tp = shapely.STRtree(b.geometry.to_numpy())
hold = np.zeros(len(b), bool)
for p in up.buffer(300).to_numpy():
    hold[tp.query(p, predicate="intersects")] = True
b["in_sample"] = b["in_sample"].to_numpy() | hold
b["unit"] = u.uid.to_numpy()[idx]
ga, aa = a.geometry.to_numpy(), a.geometry.area.to_numpy()
tree = shapely.STRtree(ga)
unch = []
for g, ar in zip(b.geometry.to_numpy(), b.geometry.area.to_numpy()):
    hit = False
    if ar > 0:
        for j in tree.query(g, predicate="intersects"):
            if abs(aa[j] - ar) <= 0.001 * ar and g.symmetric_difference(ga[j]).area <= 0.002 * ar:
                hit = True
                break
    unch.append(hit)
b["unch"] = unch
b["km2"] = b.geometry.area / 1e6
print(
    "units of the sample with ice at both dates:",
    len(u),
    "| second-epoch polygons:",
    len(b),
    "| inside the sample:",
    int(b.in_sample.sum()),
)
print(
    b.groupby(["subm", "in_sample"])
    .apply(
        lambda d: pd.Series(
            {
                "polygons": len(d),
                "km2": round(d.km2.sum(), 1),
                "unchanged": int(d.unch.sum()),
                "unchanged_km2": round(d.km2[d.unch].sum(), 1),
            }
        ),
        include_groups=False,
    )
    .to_string()
)
s = b[b.in_sample]
print(
    f"inside the sample: unchanged polygons hold {100 * s.km2[s.unch].sum() / s.km2.sum():.1f}% of the second-epoch ice ({int(s.unch.sum())} polygons, {s.km2[s.unch].sum():.1f} of {s.km2.sum():.1f} km2)"
)
pd.DataFrame({"uid": sorted(set(s.unit[s.unch]))}).to_csv(
    R / "evidence/frozen/kamchatka_units_with_unchanged_polygons.csv", index=False
)
print(
    "units of the sample that hold an unchanged polygon:",
    s.unit[s.unch].nunique(),
    "| sources of the sample table:",
    u.source.value_counts().to_dict() if "source" in u else "",
)
