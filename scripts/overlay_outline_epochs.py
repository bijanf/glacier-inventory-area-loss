"""Ice area of an inventory epoch on fixed glacier units, by exact polygon overlay.

For a set of glacier units (the outlines over which a volume change is known)
and the outline polygons of one inventory epoch, the functions return for
every unit

  clip    the ice of the epoch inside the unit, and
  extra   the ice of the epoch that lies outside all units, within a set
          distance of this unit as its nearest unit,

so that the area of two epochs can be compared on the same ground. Internal
rock is stored in the glacier database as separate polygons and is subtracted
from the ice. All areas are computed in a Lambert azimuthal equal-area
projection centred on the data.

Usage as a module:  from overlay_outline_epochs import read_glims, read_units, to_laea, epoch_on_units
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

KM2 = 1e-6


def _polygonal(g: gpd.GeoSeries) -> gpd.GeoSeries:
    """Valid polygonal geometry (lines and points that make_valid can return are dropped)."""
    g = shapely.make_valid(g.to_numpy())
    out = []
    for geom in g:
        if geom is None or geom.is_empty:
            out.append(None)
        elif geom.geom_type in ("Polygon", "MultiPolygon"):
            out.append(geom)
        else:
            parts = [p for p in getattr(geom, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
            out.append(shapely.unary_union(parts) if parts else None)
    return gpd.GeoSeries(out)


def read_glims(paths: list[Path]) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Glacier boundaries and internal rock of one or several submissions (geographic coordinates)."""
    rows = []
    for p in paths:
        for f in json.loads(Path(p).read_text())["features"]:
            a = f["properties"]
            rows.append(
                {
                    "anlys_id": a.get("anlys_id"),
                    "glac_id": a.get("glac_id"),
                    "subm_id": a.get("subm_id"),
                    "line_type": a.get("line_type"),
                    "year": pd.to_datetime(a.get("src_date"), errors="coerce").year,
                    "db_area": a.get("db_area"),
                    "glac_name": a.get("glac_name"),
                    "geometry": shapely.geometry.shape(f["geometry"]),
                }
            )
    g = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    g["geometry"] = _polygonal(g.geometry).set_crs("EPSG:4326").to_numpy()
    g = g[g.geometry.notna()].reset_index(drop=True)
    return g[g.line_type == "glac_bound"].reset_index(drop=True), g[g.line_type == "intrnl_rock"].reset_index(drop=True)


def read_units(path: Path, id_col: str) -> gpd.GeoDataFrame:
    """Glacier units from a vector file, with the identifier in the column uid."""
    u = gpd.read_file(path).to_crs("EPSG:4326")
    u = u.rename(columns={id_col: "uid"})
    u["geometry"] = _polygonal(u.geometry).set_crs("EPSG:4326").to_numpy()
    return u[u.geometry.notna()].reset_index(drop=True)


def laea_crs(*frames: gpd.GeoDataFrame) -> str:
    """Lambert azimuthal equal-area projection centred on the common extent of the frames."""
    b = np.array([f.total_bounds for f in frames if len(f)])
    lon, lat = (b[:, 0].min() + b[:, 2].max()) / 2, (b[:, 1].min() + b[:, 3].max()) / 2
    return f"+proj=laea +lat_0={lat:.4f} +lon_0={lon:.4f} +datum=WGS84 +units=m +no_defs"


def ice_parts(glac: gpd.GeoDataFrame, rock: gpd.GeoDataFrame, subtract_rock: bool = True) -> gpd.GeoDataFrame:
    """The ice of an epoch as separate polygons: union of the boundaries, minus the union of the rock (projected frames)."""
    ice = shapely.unary_union(glac.geometry.to_numpy())
    if subtract_rock and len(rock):
        ice = shapely.difference(ice, shapely.unary_union(rock.geometry.to_numpy()))
    parts = (
        gpd.GeoDataFrame(geometry=gpd.GeoSeries([ice], crs=glac.crs)).explode(index_parts=False).reset_index(drop=True)
    )
    return parts[parts.geometry.area > 0].reset_index(drop=True)


def epoch_on_units(
    units: gpd.GeoDataFrame,
    glac: gpd.GeoDataFrame,
    rock: gpd.GeoDataFrame,
    assign_dist: float = 200.0,
    subtract_rock: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Ice of one epoch per unit (km2): clipped inside the unit, and assigned from outside all units within assign_dist.

    All frames must share one projected, equal-area coordinate system. Returns the table per unit and the totals
    (total ice, ice inside units, assigned from outside, unassigned), which add up by construction.
    """
    parts = ice_parts(glac, rock, subtract_rock)
    u = units[["uid", "geometry"]]
    inside = gpd.overlay(u, parts, how="intersection", keep_geom_type=True)
    clip = inside.geometry.area.groupby(inside["uid"]).sum() * KM2
    # area-weighted year of the outlines of the epoch inside each unit, and the submission that holds most of that ice
    yr = gpd.overlay(u, glac[["year", "subm_id", "geometry"]], how="intersection", keep_geom_type=True)
    yr["w"] = yr.geometry.area
    yr = yr[yr["year"].notna()]
    year = (yr["year"] * yr["w"]).groupby(yr["uid"]).sum() / yr["w"].groupby(yr["uid"]).sum()
    subm = (
        yr.groupby(["uid", "subm_id"])["w"]
        .sum()
        .reset_index()
        .sort_values("w", ascending=False)
        .drop_duplicates("uid")
        .set_index("uid")["subm_id"]
    )
    # ice outside all units, assigned to the nearest unit as far as it lies within assign_dist of that unit
    outside = (
        gpd.overlay(parts, u[["geometry"]], how="difference", keep_geom_type=True)
        .explode(index_parts=False)
        .reset_index(drop=True)
    )
    outside = outside[outside.geometry.area > 0].reset_index(drop=True)
    extra = pd.Series(dtype=float)
    if len(outside):
        near = (
            gpd.sjoin_nearest(outside, u, how="inner", max_distance=assign_dist).reset_index().drop_duplicates("index")
        )
        buf = u.set_index("uid").geometry.buffer(assign_dist)
        piece = gpd.GeoSeries(outside.geometry.loc[near["index"]].to_numpy(), crs=u.crs)
        part = piece.intersection(gpd.GeoSeries(buf.loc[near["uid"]].to_numpy(), crs=u.crs), align=False)
        extra = pd.Series(part.area.to_numpy() * KM2).groupby(near["uid"].to_numpy()).sum()
    out = pd.DataFrame({"uid": units["uid"].to_numpy()})
    out["clip"] = out["uid"].map(clip).fillna(0.0)
    out["extra"] = out["uid"].map(extra).fillna(0.0)
    out["year"] = out["uid"].map(year)
    out["subm"] = out["uid"].map(subm)
    total = float(parts.geometry.area.sum() * KM2)
    totals = {
        "total_ice": total,
        "inside_units": float(out["clip"].sum()),
        "assigned_outside": float(out["extra"].sum()),
        "unassigned": total - float(out["clip"].sum()) - float(out["extra"].sum()),
        "outside_all_units": float(outside.geometry.area.sum() * KM2) if len(outside) else 0.0,
    }
    return out, totals


def within_footprint(units: gpd.GeoDataFrame, glac: gpd.GeoDataFrame, dist: float = 2000.0) -> pd.Series:
    """True for units that lie within dist of any outline of the epoch (projected frames)."""
    hit = gpd.sjoin_nearest(units[["uid", "geometry"]], glac[["geometry"]], how="inner", max_distance=dist)
    return units["uid"].isin(hit["uid"])
