"""Area change of glacier units from the polygons of repeat inventories, linked to geodetic change.

For every documented pair of inventories of one area (polygon_pairs.csv next to
this script) the ice of the first and of the second inventory is measured on
fixed glacier units by polygon overlay (overlay_outline_epochs). The unit is
the outline over which the geodetic product integrates its volume change. Where
that outline is more than two years younger than the first inventory for most
glaciers of a pair, the units are the outlines of the first inventory, and the
volume change of the product outlines inside each unit is summed.

The output has one row per unit with the areas of the epochs on the unit
(clipped, and with the nearby outside ice assigned), the outline years, the
submissions, the attributes of the inventory and the geodetic change, in the
column layout that the analysis reads.

In a pair table the word "product" in place of a submission number stands for
the outlines of the geodetic product themselves, used as the first or as the
second inventory of a pair (outlines dated 1998 or later as a first inventory).

Usage:  python build_polygon_pair_dataset.py POLYGON_DIR INVENTORY_DIR GEODETIC_DIR OUT_CSV [REGIONS [PAIR_TABLE]]

REGIONS is an optional comma-separated list of first-order regions ("all" or omitted: all regions of the pair table).
PAIR_TABLE is an optional pair table (default: polygon_pairs.csv next to this script).
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from overlay_outline_epochs import (
    epoch_on_units,
    laea_crs,
    read_glims,
    read_units,
    within_footprint,
)

FIRST_YEAR = 1998  # first outline: earliest dated 1998 or later
EARLY_FROM = 1985  # earlier outline: earliest dated 1985 to 1997
MAX_LATE = 2  # years by which the product outline may postdate the first inventory
FOOTPRINT = 2000.0  # metres: a unit lies inside an inventory if it is this near to one of its outlines
MIN_SPAN = 8  # years between the two outlines of a unit
PERIODS = {"2000-01-01_2020-01-01": "0019", "2000-01-01_2010-01-01": "0009", "2010-01-01_2020-01-01": "1019"}
ATTRS = [
    "RGIId",
    "GLIMSId",
    "O1Region",
    "O2Region",
    "Zmin",
    "Zmax",
    "Zmed",
    "Slope",
    "Lmax",
    "Form",
    "TermType",
    "Surging",
    "CenLon",
    "CenLat",
]
INVENTORY = {
    1: "01_rgi62_Alaska",
    2: "02_rgi62_WesternCanadaUS",
    3: "03_rgi62_ArcticCanadaNorth",
    4: "04_rgi62_ArcticCanadaSouth",
    5: "05_rgi62_GreenlandPeriphery",
    6: "06_rgi62_Iceland",
    7: "07_product_Svalbard",  # Svalbard: the outlines of the geodetic product, updated for surges
    8: "08_rgi62_Scandinavia",
    9: "09_rgi62_RussianArctic",
    10: "10_rgi62_NorthAsia",
    11: "11_rgi62_CentralEurope",
    13: "13_rgi62_CentralAsia",
    14: "14_rgi62_SouthAsiaWest",
    15: "15_rgi62_SouthAsiaEast",
    16: "16_rgi62_LowLatitudes",
    17: "17_rgi62_SouthernAndes",
    18: "18_rgi62_NewZealand",
    19: "19_rgi62_AntarcticSubantarctic",
}
PRODUCT_SUBMISSION_REGION_12 = 642  # outlines that the geodetic product uses in the Caucasus and Middle East


def pick(glac: gpd.GeoDataFrame, rock: gpd.GeoDataFrame, which: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """One analysis per glacier identifier: the earliest inside the window (first, early) or the latest (last).

    An analysis of the database can hold several boundary polygons (parts of one glacier) and its internal rock;
    all polygons of the chosen analysis are kept.
    """
    g = glac[glac["year"].notna()]
    a = g.groupby("anlys_id", as_index=False).agg(
        glac_id=("glac_id", "first"), year=("year", "min"), db_area=("db_area", "max")
    )
    if which == "first":
        a = a[a["year"] >= FIRST_YEAR].sort_values(["year", "db_area"], ascending=[True, False])
    elif which == "early":
        a = a[(a["year"] >= EARLY_FROM) & (a["year"] < FIRST_YEAR)].sort_values(
            ["year", "db_area"], ascending=[True, False]
        )
    else:
        a = a.sort_values(["year", "db_area"], ascending=[False, False])
    keep = set(a.drop_duplicates("glac_id")["anlys_id"])
    return g[g["anlys_id"].isin(keep)].reset_index(drop=True), rock[rock["anlys_id"].isin(keep)].reset_index(drop=True)


def geodetic_table(geo_dir: Path) -> pd.DataFrame:
    h = pd.read_csv(geo_dir / "hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide.csv", low_memory=False)
    out = None
    for per, tag in PERIODS.items():
        x = h[h["period"] == per][["rgiid", "area", "dhdt", "err_dhdt", "dvoldt", "err_dvoldt", "perc_area_meas"]]
        x = x.rename(columns={c: f"{c}_{tag}" for c in x.columns if c != "rgiid"})
        out = x if out is None else out.merge(x, on="rgiid", how="outer")
    return out


def product_units(region: int, poly_dir: Path, inv_dir: Path, geo: pd.DataFrame) -> gpd.GeoDataFrame:
    """Outlines over which the geodetic product integrates, with the year of the outline."""
    if region == 12:
        g, _ = read_glims([poly_dir / f"glims_subm_{PRODUCT_SUBMISSION_REGION_12}.geojson"])
        g = g[g["glac_id"].isin(set(geo["rgiid"]))]
        g = (
            g[["glac_id", "year", "geometry"]].dissolve(by="glac_id", aggfunc="first").reset_index()
        )  # all parts of a glacier form one unit
        return g.rename(columns={"glac_id": "uid", "year": "unit_year"})[["uid", "unit_year", "geometry"]]
    name = INVENTORY[region]
    u = read_units(inv_dir / name / f"{name}.shp", "RGIId")
    u["unit_year"] = pd.to_numeric(u["BgnDate"].astype(str).str[:4], errors="coerce").where(lambda v: v > 1900)
    return u[["uid", "unit_year", "geometry"]]


def as_epoch(units: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """The product outlines in the layout of an inventory of the glacier database (no internal rock: the outlines hold their holes)."""
    g = gpd.GeoDataFrame(
        {
            "anlys_id": np.arange(len(units)),
            "glac_id": units["uid"].to_numpy(),
            "subm_id": 0,
            "line_type": "glac_bound",
            "year": units["unit_year"].to_numpy(),
            "db_area": np.nan,
            "glac_name": None,
        },
        geometry=units.geometry.to_numpy(),
        crs=units.crs,
    )
    return g, g.iloc[0:0].copy()


def measure(units: gpd.GeoDataFrame, epochs: dict[str, tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]]) -> pd.DataFrame:
    t = units[["uid"]].copy()
    t["unit_km2"] = units.geometry.area.to_numpy() / 1e6
    pts = units.geometry.representative_point().to_crs("EPSG:4326")
    t["lon"], t["lat"] = pts.x.to_numpy(), pts.y.to_numpy()
    for name, (g, r) in epochs.items():
        if g is None or not len(g):
            continue
        m, _ = epoch_on_units(units, g, r)
        for c in ("clip", "extra", "year", "subm"):
            t[f"{name}_{c}"] = m[c].to_numpy()
        t[f"{name}_foot"] = within_footprint(units, g, FOOTPRINT).to_numpy()
    return t


def largest_overlap(units: gpd.GeoDataFrame, other: gpd.GeoDataFrame) -> pd.Series:
    """Identifier of the polygon of other that covers most of each unit."""
    ov = gpd.overlay(
        units[["uid", "geometry"]],
        other[["uid", "geometry"]].rename(columns={"uid": "oid"}),
        how="intersection",
        keep_geom_type=True,
    )
    ov["a"] = ov.geometry.area
    return ov.sort_values("a", ascending=False).drop_duplicates("uid").set_index("uid")["oid"]


def one_pair(
    pair: pd.Series, units_all: gpd.GeoDataFrame, poly_dir: Path, attr_units: gpd.GeoDataFrame | None = None
) -> tuple[pd.DataFrame, dict]:
    """Measures of one pair of inventories; returns the rows and, for first-epoch units, the map of product units to units."""
    ids = lambda s: [int(v) for v in str(s).split(";") if v and v != "nan"]  # noqa: E731
    load = lambda lst: read_glims([poly_dir / f"glims_subm_{i}.geojson" for i in lst])  # noqa: E731

    def epoch(spec: str, other: str, which: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        if spec != "product":
            return pick(*load(ids(spec)), which)
        bx = load(ids(other))[0].total_bounds  # product outlines within the extent of the other inventory
        return pick(*as_epoch(units_all.cx[bx[0] - 0.5 : bx[2] + 0.5, bx[1] - 0.5 : bx[3] + 0.5]), which)

    g1, r1 = epoch(pair["first"], pair["second"], "first")
    g2, r2 = epoch(pair["second"], pair["first"], "last")
    early = ids(pair["earlier"])
    g0, r0 = pick(*load(early), "early") if early else (None, None)
    crs = laea_crs(g1, g2)
    x0, y0, x1, y1 = g1.total_bounds  # geographic, before the projection
    u = units_all.cx[x0 - 0.5 : x1 + 0.5, y0 - 0.5 : y1 + 0.5].to_crs(crs)
    g1, r1, g2, r2 = (x.to_crs(crs) for x in (g1, r1, g2, r2))
    if g0 is not None:
        g0, r0 = g0.to_crs(crs), r0.to_crs(crs)
    u = u[within_footprint(u, g1, FOOTPRINT).to_numpy() & within_footprint(u, g2, FOOTPRINT).to_numpy()].reset_index(
        drop=True
    )
    epochs = {"e1": (g1, r1), "e2": (g2, r2), "e0": (g0, r0)}
    t = measure(u, epochs) if len(u) else pd.DataFrame()
    late = (u["unit_year"].to_numpy() - t["e1_year"]) if len(t) else pd.Series(dtype=float)
    has = (late.notna() & (t["e1_clip"] > 0)) if len(t) else late
    share_late = float((late[has] > MAX_LATE).mean()) if len(t) and has.any() else 1.0
    info = {
        "source": pair["source"],
        "product_units_in_footprints": int(len(u)),
        "share_product_outline_late": round(share_late, 3),
    }
    if share_late <= 0.5:
        t["unit_system"] = "product"
        t["unit_year"] = u["unit_year"].to_numpy()
        t["product_ids"] = t["uid"]
        t["n_product_units"] = 1
        info["unit_system"] = "product"
        return t, info
    # units are the outlines of the first inventory; the product outlines inside each unit carry the volume change
    f = (
        g1[["anlys_id", "glac_id", "year", "geometry"]]
        .dissolve(by="anlys_id", aggfunc="first")
        .reset_index()
        .rename(columns={"anlys_id": "uid"})
    )
    f["uid"] = "A" + f["uid"].astype(int).astype(str)  # all parts of an analysis form one unit
    f = f[within_footprint(f, g2, FOOTPRINT).to_numpy()].reset_index(drop=True)
    tf = measure(f, epochs)
    tf["unit_system"] = "first_epoch"
    tf["glims_id"] = f["glac_id"].to_numpy()
    if len(u):
        ov = gpd.overlay(
            u[["uid", "geometry"]].rename(columns={"uid": "pid"}),
            f[["uid", "geometry"]],
            how="intersection",
            keep_geom_type=True,
        )
        ov["a"] = ov.geometry.area
        best = ov.sort_values("a", ascending=False).drop_duplicates("pid")
        parea = pd.Series(u.geometry.area.to_numpy(), index=u["uid"].to_numpy())
        best = best[best["a"] >= 0.5 * best["pid"].map(parea)]
        grp = best.groupby("uid")["pid"].agg(list)
        tf["product_ids"] = tf["uid"].map(grp)
        year = pd.Series(u["unit_year"].to_numpy(), index=u["uid"].to_numpy())
        tf["unit_year"] = tf["product_ids"].map(
            lambda v: np.nanmedian([year[i] for i in v]) if isinstance(v, list) else np.nan
        )
        tf["n_product_units"] = tf["product_ids"].map(lambda v: len(v) if isinstance(v, list) else 0)
    else:
        tf["product_ids"], tf["unit_year"], tf["n_product_units"] = None, np.nan, 0
    if attr_units is not None:  # inventory glacier that covers most of the unit, for the attributes
        tf["attr_rgiid"] = tf["uid"].map(
            largest_overlap(f, attr_units.cx[x0 - 0.5 : x1 + 0.5, y0 - 0.5 : y1 + 0.5].to_crs(crs))
        )
    info["unit_system"] = "first_epoch"
    return tf, info


def attach_geodetic(t: pd.DataFrame, geo: pd.DataFrame, rgi: pd.DataFrame) -> pd.DataFrame:
    """Geodetic change and inventory attributes per unit: of the product outline, or summed over the product outlines inside the unit."""
    geo = geo.set_index("rgiid")
    rgi = rgi.set_index("RGIId")
    rows = []
    attr = t["attr_rgiid"] if "attr_rgiid" in t else pd.Series(None, index=t.index, dtype=object)
    for ids, alt in zip(t["product_ids"], attr):
        ids = [ids] if isinstance(ids, str) else (ids if isinstance(ids, list) else [])
        ids = [i for i in ids if i in geo.index]
        if not ids:
            rows.append({})
            continue
        g = geo.loc[ids]
        r: dict = {}
        for tag in PERIODS.values():
            area = g[f"area_{tag}"].sum()
            r[f"area_{tag}"] = area
            r[f"dvoldt_{tag}"] = g[f"dvoldt_{tag}"].sum(min_count=1)
            r[f"err_dvoldt_{tag}"] = float(np.sqrt((g[f"err_dvoldt_{tag}"] ** 2).sum()))
            r[f"dhdt_{tag}"] = r[f"dvoldt_{tag}"] / area if area > 0 else np.nan
            r[f"err_dhdt_{tag}"] = r[f"err_dvoldt_{tag}"] / area if area > 0 else np.nan
            r[f"perc_area_meas_{tag}"] = (
                float((g[f"perc_area_meas_{tag}"] * g[f"area_{tag}"]).sum() / area) if area > 0 else np.nan
            )
        main = g["area_0019"].idxmax()
        r["RGIId"] = main if str(main).startswith("RGI60") else None
        r["geodetic_key"] = main
        src = main if main in rgi.index else (alt if isinstance(alt, str) and alt in rgi.index else None)
        if src is not None:
            r.update({k: rgi.at[src, k] for k in ATTRS if k != "RGIId"})
        rows.append(r)
    return pd.concat([t.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def main(
    poly_dir: Path,
    inv_dir: Path,
    geo_dir: Path,
    out_csv: Path,
    only: set[int] | None = None,
    pair_table: Path | None = None,
) -> None:
    pairs = pd.read_csv(pair_table or Path(__file__).with_name("polygon_pairs.csv"), dtype=str).fillna("")
    if only:
        pairs = pairs[pairs["region"].astype(int).isin(only)]
    geo = geodetic_table(geo_dir)
    rgi = pd.read_csv(geo_dir / "rgi62_stats.csv", low_memory=False)[ATTRS]
    out, log = [], []
    for region, grp in pairs.groupby(pairs["region"].astype(int), sort=True):
        units = product_units(int(region), poly_dir, inv_dir, geo)
        attr_units = (
            read_units(inv_dir / "12_rgi62_CaucasusMiddleEast" / "12_rgi62_CaucasusMiddleEast.shp", "RGIId")
            if int(region) == 12
            else None
        )
        for k, pair in grp.iterrows():
            t, info = one_pair(pair, units, poly_dir, attr_units)
            info.update({"region": int(region), "pair": int(k), "units": int(len(t))})
            log.append(info)
            print(info, flush=True)
            if not len(t):
                continue
            t["o1_glims"], t["rc_id"], t["source"] = int(region), int(k), pair["source"]
            out.append(t)
    p = pd.concat(out, ignore_index=True)
    p = attach_geodetic(p, geo, rgi)
    p["O1Region"] = p["O1Region"].fillna(p["o1_glims"])
    p["CenLon"], p["CenLat"] = p["CenLon"].fillna(p["lon"]), p["CenLat"].fillna(p["lat"])
    # region 12 holds land-terminating glaciers; its product outlines carry no inventory attributes
    in12 = p["o1_glims"] == 12
    p.loc[in12, ["TermType", "Form"]] = p.loc[in12, ["TermType", "Form"]].fillna(0)
    # areas and years in the layout of the analysis: the assigned measure is the area of an epoch on the unit
    for e, tag in (("e1", "1"), ("e2", "2"), ("e0", "0")):
        if f"{e}_clip" in p:
            p[f"A{tag}"] = p[f"{e}_clip"] + p[f"{e}_extra"]
            p[f"y{tag}"] = p[f"{e}_year"].round()
            p[f"subm_id{tag}"] = p[f"{e}_subm"]
    p["vanished"] = (p["A2"] == 0) & p["e2_foot"] & (p["A1"] > 0)
    y2_pair = p.groupby("rc_id")["y2"].transform("median")
    p["y2"] = p["y2"].fillna(y2_pair)
    p["span"] = p["y2"] - p["y1"]
    if "A0" in p:
        p.loc[~(p["A0"] > 0), ["A0", "y0", "subm_id0"]] = np.nan
    else:
        p["A0"], p["y0"], p["subm_id0"] = np.nan, np.nan, np.nan
    p["Area"] = p["area_0019"] / 1e6
    p["area_inventory"] = p["Area"]
    p["late_years"] = p["unit_year"] - p["y1"]
    p["glac_id"] = p["uid"]
    p = p[(p["A1"] > 0) & p["e2_foot"] & p["y1"].notna() & (p["span"] >= MIN_SPAN)].copy()
    # one row per glacier: where a product outline enters several pairs, the pair with the longest interval is kept
    p = p.sort_values(["span", "A1"], ascending=[False, False]).reset_index(drop=True)
    used: set[str] = set()
    keep = []
    for ids in p["product_ids"]:
        ids = [ids] if isinstance(ids, str) else (ids if isinstance(ids, list) else [])
        if ids and any(i in used for i in ids):
            keep.append(False)
            continue
        used.update(ids)
        keep.append(True)
    p = p[np.array(keep)].copy()
    p["product_ids"] = p["product_ids"].map(
        lambda v: ";".join(v) if isinstance(v, list) else (v if isinstance(v, str) else "")
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    p.to_csv(out_csv, index=False)
    pd.DataFrame(log).to_csv(out_csv.with_suffix(".pairs.csv"), index=False)
    print(
        "units kept:",
        len(p),
        "| with geodetic change:",
        int(p["dvoldt_0019"].notna().sum()),
        "| vanished:",
        int(p["vanished"].sum()),
    )
    print(p.groupby(["o1_glims", "source", "unit_system"]).size().to_string())


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        Path(sys.argv[4]),
        {int(v) for v in sys.argv[5].split(",")} if len(sys.argv) > 5 and sys.argv[5] != "all" else None,
        Path(sys.argv[6]) if len(sys.argv) > 6 else None,
    )
