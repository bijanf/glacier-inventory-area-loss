"""Replicate comparison: two inventories of nearly the same year measured on the same glacier units (outlines of the
geodetic product), with the overlay used for the other replicates.

Usage:  python replicate_overlay.py NAME REGION X_IDS Y_IDS OUT_DIR      (ids separated by ;)
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import shapely

import build_polygon_pair_dataset as b
from overlay_outline_epochs import laea_crs, read_glims, within_footprint
from paths import HUGONNET, WORK

R = WORK
POLY, INV, GEO = R / "data_external/polygons/glims", R / "data_external/polygons/rgi62", HUGONNET
name, region = sys.argv[1], int(sys.argv[2])
ids = lambda s: [int(v) for v in s.split(";")]
gx, rx = b.pick(*read_glims([POLY / f"glims_subm_{i}.geojson" for i in ids(sys.argv[3])]), "last")
gy, ry = b.pick(*read_glims([POLY / f"glims_subm_{i}.geojson" for i in ids(sys.argv[4])]), "last")
key = lambda g: hashlib.md5(shapely.to_wkb(shapely.set_precision(g, 1e-6))).hexdigest()
kx = {key(g) for g in gx.geometry}
same = sum(key(g) in kx for g in gy.geometry)
geo = b.geodetic_table(GEO)
units = b.product_units(region, POLY, INV, geo)
crs = laea_crs(gx, gy)
x0, y0, x1, y1 = (
    np.minimum(gx.total_bounds[:2], gy.total_bounds[:2]).tolist()
    + np.maximum(gx.total_bounds[2:], gy.total_bounds[2:]).tolist()
)
u = units.cx[x0 - 0.5 : x1 + 0.5, y0 - 0.5 : y1 + 0.5].to_crs(crs)
gx, rx, gy, ry = (f.to_crs(crs) for f in (gx, rx, gy, ry))
u = u[within_footprint(u, gx, 2000.0).to_numpy() & within_footprint(u, gy, 2000.0).to_numpy()].reset_index(drop=True)
t = b.measure(u, {"e1": (gx, rx), "e2": (gy, ry)})
t.to_csv(Path(sys.argv[5]) / f"{name}.csv", index=False)
print(
    f"{name}: polygons {len(gx)} and {len(gy)}, identical geometry {same}; units inside both footprints {len(t)}",
    flush=True,
)
