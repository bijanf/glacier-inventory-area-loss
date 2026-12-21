"""Figures of the test of inferred against mapped glacier area change.

Figure 3, the measurement: samples on a world map, the samples of High Mountain Asia on their own map, the years of
the inventories, and the difference between two inventories of nearly the same year. Figure 4, the test: implied
against mapped rate of area change, the ratio of every sample with its interval, size classes, and predictions without
the volume change of a sample. Figure 5: the error of the relation beside the difference between mappings. Figure 6,
the inference for all land-terminating glaciers beside the rates that the mass assessments assume. Supplementary
figures: one glacier unit at two dates, and the four variants of the measurement. Figure 1 is drawn by
make_figure_concept and Figure 2 by make_figure_massif.

Usage:  python make_figures_frozen_samples.py FINAL_DIR POLYGON_DIR GEODETIC_DIR OUT_DIR [measurement test benchmark inference years unit variants]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely

import infer_global_area_change as glob
import validate_area_from_volume as v
from overlay_outline_epochs import read_glims

FINAL, POLY, GEO, OUT = (Path(a) for a in sys.argv[1:5])
MM = 1 / 25.4
INK, MUTED, GRID, LAND = "#1a1a1a", "#6b6b6b", "#e6e6e6", "#eeeeee"
BLUE, BLUE_MID, BLUE_LIGHT = "#1f5fa8", "#4f8fcb", "#c9dcf0"  # mapped
ORANGE, ORANGE_LIGHT = "#d1670f", "#f6d9bd"  # implied from the volume change
GREY, GREY_LIGHT = "#8a8a8a", "#cfcfcf"  # prescribed rates, samples set aside, predictions without the volume change
PURPLE, PURPLE_LIGHT = "#7b2d8e", "#d9c3e0"  # a second mapping: the inventory of another team
SIZE_TICKS = ["≤0.5", "0.5–1", "1–2", "2–5", "5–20", ">20"]
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "font.size": 6,
        "axes.labelsize": 6.5,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.linewidth": 0.5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.minor.size": 1.2,
        "ytick.minor.size": 1.2,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

S = pd.read_csv(FINAL / "samples.csv")
S = S[S.reason != "shown apart"].reset_index(drop=True)
EV = json.loads((FINAL / "evaluation.json").read_text())
Y = pd.read_csv(FINAL / "mapping_comparisons.csv")
SHORT = {
    "Kenai Peninsula": "Kenai Peninsula",
    "Arctic Canada North": "Arctic Canada North",
    "Greater Caucasus": "Greater Caucasus",
    "European Alps": "European Alps",
    "Scandinavia": "Scandinavia",
    "Juneau Icefield": "Juneau Icefield",
    "Chandra-Bhaga basin": "Chandra-Bhaga basin",
    "Ladakh Range": "Ladakh Range",
    "Southern Andes": "Southern Andes",
    "Altai Mountains": "Altai Mountains",
    "Western China, South Asia West": "Western China (west)",
    "Western China, South Asia East": "Western China (south-east)",
    "Svalbard": "Svalbard",
    "Three-River Headwaters": "Three-River Headwaters",
    "Qilian basins": "Qilian basins",
    "Qaidam Basin": "Qaidam Basin",
    "Western China, Central Asia": "Western China (north)",
    "New Zealand, one group": "New Zealand",
    "Peru and Bolivia": "Peru and Bolivia",
    "European Alps, second group": "European Alps (second group)",
    "West Greenland": "West Greenland",
    "New Zealand, two teams": "New Zealand (two teams)",
    "Ladakh region": "Ladakh region",
    "Hunza basin": "Hunza basin",
    "Kamchatka": "Kamchatka",
}
# groups of samples: circles everywhere. Filled: the samples of the sums; open: left out of the sums because a second mapping differs by more than 10%; cross: set aside for reasons in the inventories
S["group"] = np.where(
    S.status.isin(["strict", "wide"]), "sum", np.where(S.reason == "replicate offset above 10%", "second", "other")
)
STYLE = {
    "sum": {"marker": "o", "ms": 4.6, "mfc": BLUE, "mec": "white", "mew": 0.5},
    "second": {"marker": "o", "ms": 4.2, "mfc": "white", "mec": BLUE, "mew": 0.9},
    "other": {"marker": "X", "ms": 3.6, "mfc": GREY_LIGHT, "mec": GREY, "mew": 0.4},
}
GROUP_LABEL = (
    ("sum", "Samples of the sums"),
    ("second", "Left out of the sums: second mapping beyond 10%"),
    ("other", "Set aside: reasons in the inventories"),
)
GROUP_SHORT = (("sum", "Samples of the sums"), ("second", "Left out of the sums"), ("other", "Set aside"))
ZORDER = {"other": 3, "second": 4, "sum": 5}
# one marker for each quantity in every figure: circle, mapped; diamond, implied by the volume loss; square, second mapping. Markers show the ice assigned to the glacier, ticks the ice inside its outline
IMPLIED = {"marker": "D", "ms": 3.7, "mfc": ORANGE, "mec": "white", "mew": 0.5}
SECOND = {"marker": "s", "ms": 3.6, "mfc": PURPLE, "mec": "white", "mew": 0.5}
MAPPED = {"marker": "o", "ms": 4.2, "mfc": BLUE, "mec": "white", "mew": 0.5}
PS = json.loads((FINAL / "paired_summary.json").read_text())
PT = pd.read_csv(FINAL / "paired_comparison.csv")
PU = pd.read_csv(FINAL / "paired_identical_units.csv")
PC = pd.read_csv(FINAL / "paired_classes.csv")


def letter(ax, s, x=-0.02, y=1.03):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=7, fontweight="bold", ha="right", va="bottom")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def status_legend(ax, short=False, **kw):
    for g, lab in GROUP_SHORT if short else GROUP_LABEL:
        ax.plot([], [], ls="none", label=lab, **STYLE[g])
    return ax.legend(frameon=False, handletextpad=0.2, labelspacing=0.3, borderaxespad=0.2, **kw)


def glacier_panel(ax, g1, r1, g2, r2, uid_col, uid, bar_km, margin=0.9):
    unit = g1[g1[uid_col] == uid].sort_values("db_area", ascending=False).iloc[[0]]
    c = unit.geometry.iloc[0].centroid
    crs = f"+proj=laea +lat_0={c.y:.4f} +lon_0={c.x:.4f} +datum=WGS84 +units=km"
    box = unit.to_crs(crs).buffer(margin).total_bounds
    fw, fh = ax.figure.get_size_inches()
    pos = ax.get_position()
    want = (pos.width * fw) / (pos.height * fh)
    cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
    w, h = (max(w, h * want), max(h, w / want))
    box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    sel = lambda g: g.to_crs(crs).cx[box[0] : box[2], box[1] : box[3]]  # noqa: E731
    a1, k1, a2, k2 = sel(g1), sel(r1), sel(g2), sel(r2)
    u = unit.to_crs(crs).geometry.iloc[0]
    rock1 = shapely.unary_union(k1.geometry.to_numpy()) if len(k1) else shapely.Polygon()
    rock2 = shapely.unary_union(k2.geometry.to_numpy()) if len(k2) else shapely.Polygon()
    ice1 = shapely.difference(u, rock1)
    ice2 = shapely.intersection(shapely.difference(shapely.unary_union(a2.geometry.to_numpy()), rock2), u)
    others1 = shapely.difference(shapely.difference(shapely.unary_union(a1.geometry.to_numpy()), rock1), u)
    gpd.GeoSeries([others1]).plot(ax=ax, color="#ececec", lw=0)
    gpd.GeoSeries([ice1]).plot(ax=ax, color=ORANGE_LIGHT, lw=0)
    parts = gpd.GeoSeries([ice2]).explode(index_parts=False)
    parts.plot(ax=ax, color=BLUE_MID, edgecolor="white", lw=0.35)
    gpd.GeoSeries([u.exterior]).plot(ax=ax, color=INK, lw=0.6)
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_aspect("equal")
    ax.axis("off")
    x0, y0 = box[0] + 0.06 * (box[2] - box[0]), box[1] + 0.05 * (box[3] - box[1])
    ax.plot([x0, x0 + bar_km], [y0, y0], color=INK, lw=1.0, solid_capstyle="butt")
    ax.text(x0 + bar_km / 2, y0 + 0.012 * (box[3] - box[1]), f"{bar_km:g} km", ha="center", va="bottom", fontsize=5.5)
    return ice1.area, ice2.area, int((parts.area >= 0.02).sum())


OCEAN, LAND_WARM, ICE = "#eef3f7", "#e2dfd9", "#3f8fd2"  # the two maps of the measurement figure


def measurement():
    fig = plt.figure(figsize=(180 * MM, 150 * MM))
    ax_m = fig.add_axes([0.01, 0.395, 0.98, 0.60], projection=ccrs.EqualEarth(central_longitude=8))
    ax_z = fig.add_axes([0.055, 0.045, 0.47, 0.325], projection=ccrs.Mercator(central_longitude=85))
    ax_r = fig.add_axes([0.775, 0.085, 0.21, 0.275])
    pc = ccrs.PlateCarree()
    # glacier-covered ground, from the positions and areas of the glaciers of the global inventory
    gl = pd.read_csv(GEO / "rgi62_stats.csv", low_memory=False, usecols=["CenLon", "CenLat", "Area", "O1Region"])
    gl = gl[gl.O1Region != 19]
    # a: the samples on the whole globe
    ax_m.set_global()
    ax_m.patch.set_facecolor(OCEAN)
    ax_m.spines["geo"].set_edgecolor("#c3ccd3")
    ax_m.spines["geo"].set_linewidth(0.5)
    ax_m.add_feature(cfeature.LAND.with_scale("110m"), facecolor=LAND_WARM, edgecolor="none", zorder=0)
    ax_m.gridlines(
        crs=pc, xlocs=range(-180, 181, 60), ylocs=range(-60, 91, 30), linewidth=0.3, color="white", zorder=0.5
    )
    where = {
        "Kenai Peninsula": (-10, -8, "right"),
        "Juneau Icefield": (7, -8, "left"),
        "Arctic Canada North": (-7, -5, "right"),
        "Greater Caucasus": (-4, -8, "center"),
        "European Alps": (-6, -6, "right"),
        "Scandinavia": (7, 1, "left"),
        "Southern Andes": (-7, 0, "right"),
        "Altai Mountains": (0, 8, "center"),
        "Svalbard": (7, -2, "left"),
        "Peru and Bolivia": (7, 0, "left"),
        "New Zealand, one group": (0, 8, "center"),
        "West Greenland": (-6, -6, "right"),
        "Kamchatka": (-2, 8, "center"),
    }
    box = [62.0, 104.5, 25.6, 44.4]  # High Mountain Asia, drawn as panel b
    ax_m.scatter(
        gl.CenLon,
        gl.CenLat,
        s=np.clip(gl.Area, 0.02, 200) ** 0.55 * 0.09,
        color=ICE,
        alpha=0.5,
        lw=0,
        transform=pc,
        rasterized=True,
        zorder=1,
    )
    inside = S.lon.between(box[0], box[1]) & S.lat.between(box[2], box[3])
    for g in ("other", "second", "sum"):
        d = S[(S.group == g) & S.lon.notna()]
        ax_m.plot(d.lon, d.lat, ls="none", transform=pc, zorder=ZORDER[g], **STYLE[g])
    halo = [pe.withStroke(linewidth=1.4, foreground="white", alpha=0.85)]
    for r in S[S.lon.notna() & ~inside].itertuples():
        if r.sample in where:
            dx, dy, ha = where[r.sample]
            ax_m.annotate(
                SHORT[r.sample],
                (r.lon, r.lat),
                xycoords=pc._as_mpl_transform(ax_m),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6,
                ha=ha,
                va="center",
                color=INK if r.group == "sum" else MUTED,
                zorder=6,
                path_effects=halo,
            )
    ax_m.annotate(
        "High Mountain Asia\n(panel b)",
        (88, 27.5),
        xycoords=pc._as_mpl_transform(ax_m),
        xytext=(0, -9),
        textcoords="offset points",
        fontsize=6,
        ha="center",
        va="top",
        color=MUTED,
        style="italic",
        linespacing=1.05,
        zorder=6,
        path_effects=halo,
    )
    for g, lab in GROUP_LABEL:
        ax_m.plot([], [], ls="none", label=lab, **STYLE[g])
    ax_m.scatter([], [], s=14, color=ICE, alpha=0.8, lw=0, label="Glaciers of the global inventory")
    ax_m.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.455, 0.09),
        handletextpad=0.2,
        labelspacing=0.35,
        borderaxespad=0.2,
    )
    # b: the samples of High Mountain Asia at their places; three samples of one area carry their symbols beside it
    ax_z.set_extent(box, crs=pc)
    ax_z.patch.set_facecolor(LAND_WARM)
    ax_z.add_feature(cfeature.LAKES.with_scale("50m"), facecolor=OCEAN, edgecolor="none", zorder=1)
    ax_z.spines["geo"].set_visible(False)
    grid = ax_z.gridlines(
        crs=pc,
        draw_labels={"bottom": "x", "left": "y"},
        xlocs=[70, 80, 90, 100],
        ylocs=[30, 35, 40],
        linewidth=0.4,
        color="white",
        zorder=0.5,
    )
    grid.xlabel_style = {"size": 6, "color": MUTED}
    grid.ylabel_style = {"size": 6, "color": MUTED}
    h = gl[gl.CenLon.between(box[0], box[1]) & gl.CenLat.between(box[2], box[3])]
    ax_z.scatter(
        h.CenLon,
        h.CenLat,
        s=np.clip(h.Area, 0.05, 300) ** 0.6 * 0.16,
        color=ICE,
        alpha=0.5,
        lw=0,
        transform=pc,
        rasterized=True,
        zorder=2,
    )
    for text, lon, lat in (
        ("Tien Shan", 80.5, 43.0),
        ("Tibetan Plateau", 89.0, 31.4),
        ("Himalaya", 85.0, 27.4),
        ("Pamir", 72.0, 39.7),
    ):
        ax_z.text(
            lon,
            lat,
            text,
            transform=pc,
            fontsize=6,
            style="italic",
            color="#6c6963",
            ha="center",
            va="center",
            zorder=3,
            path_effects=halo,
        )
    # name: offset of the symbol from the place (degrees), offset of the name from the symbol (points), alignment, text
    place = {
        "Hunza basin": ((0, 0), (-5, 3), "right", "Hunza basin"),
        "Chandra-Bhaga basin": ((0, 0), (-5, -4), "right", "Chandra-Bhaga basin"),
        "Western China, South Asia West": ((2.7, 1.55), (5, 0), "left", "Western China (west)"),
        "Ladakh region": ((3.5, 0.1), (5, 0), "left", "Ladakh region"),
        "Ladakh Range": ((2.9, -1.45), (5, 0), "left", "Ladakh Range"),
        "Western China, Central Asia": ((0, 0), (0, 7), "center", "Western China (north)"),
        "Qilian basins": ((0, 0), (0, 7), "center", "Qilian basins"),
        "Qaidam Basin": ((0, 0), (5, -1), "left", "Qaidam Basin"),
        "Three-River Headwaters": ((0, 0), (5, 0), "left", "Three-River\nHeadwaters"),
        "Western China, South Asia East": ((0, 0), (5, 0), "left", "Western China\n(south-east)"),
    }
    for r in S[inside].itertuples():
        (ox, oy), (dx, dy), ha, text = place[r.sample]
        if ox or oy:  # symbol beside the place, a line to a dot at the place
            ax_z.plot([r.lon, r.lon + ox], [r.lat, r.lat + oy], color=MUTED, lw=0.4, transform=pc, zorder=4)
            ax_z.plot(r.lon, r.lat, ls="none", marker="o", ms=1.6, mfc=INK, mec="none", transform=pc, zorder=6)
        ax_z.plot(r.lon + ox, r.lat + oy, ls="none", transform=pc, zorder=5, **STYLE[r.group])
        ax_z.annotate(
            text,
            (r.lon + ox, r.lat + oy),
            xycoords=pc._as_mpl_transform(ax_z),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6,
            ha=ha,
            va="center",
            linespacing=0.95,
            color=INK if r.group == "sum" else MUTED,
            zorder=7,
            path_effects=halo,
        )
    # c: offset between a sample and a second mapping; squares for the ice assigned to the glacier, ticks for the ice inside its outline
    r = Y[Y.kind == "replicate"].copy()
    r["a"] = r.pct_a
    r["c"] = r.pct_c
    r = r.sort_values("a").reset_index(drop=True)
    names = {
        "R1": "Alps, 2014 and 2015",
        "R2": "Alps, 2000 and 2003",
        "R3": "Greater Caucasus, 2018 and 2020",
        "R4": "Northern Norway, 2018",
        "R5": "Kenai Peninsula, 2006",
        "R6": "New Zealand, 2016 and 2019",
        "R7": "Kamchatka, 2000 and 2003",
        "R8": "Peru and Bolivia, 1998 and 2000",
        "R9": "Three-River Headwaters, 2018",
        "R10": "Qaidam Basin, 2018",
        "R11": "Qilian basins, 2018 to 2021",
        "R13": "Southern Andes, 2000 to 2003",
    }
    in_sums = r["sample"].map(S.set_index("sample").group).eq("sum").to_numpy()
    ax_r.axvline(10, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for i, x in r.iterrows():
        dark = bool(
            in_sums[i]
        )  # second mapping of a sample of the sums: dark; of a sample left out or set aside: light
        col = (PURPLE if dark else PURPLE_LIGHT) if x.independent == 1 else GREY_LIGHT
        if np.isfinite(x.c):
            ax_r.hlines(i, min(x.a, x.c), max(x.a, x.c), color=GRID, lw=1.6, zorder=1)
            ax_r.plot(
                x.c,
                i,
                ls="none",
                marker="|",
                ms=6.5,
                mec=col if dark else (PURPLE if x.independent == 1 else GREY),
                mew=1.1 if dark else 0.7,
                zorder=3,
            )
        ax_r.plot(
            x.a,
            i,
            ls="none",
            marker="s",
            ms=3.7 if dark else 3.3,
            mfc=col,
            mec="white" if dark else (PURPLE if x.independent == 1 else GREY),
            mew=0.5,
            zorder=4,
        )
    ax_r.plot(
        [], [], ls="none", marker="s", ms=3.7, mfc=PURPLE, mec="white", mew=0.5, label="Ice assigned to the glacier"
    )
    ax_r.plot([], [], ls="none", marker="|", ms=6.5, mec=PURPLE, mew=1.1, label="Ice inside its outline")
    ax_r.set_yticks(range(len(r)))
    ax_r.set_yticklabels([names[i] for i in r.id], fontsize=6)
    ax_r.tick_params(axis="y", length=0)
    ax_r.spines["left"].set_visible(False)
    for text, dark in zip(ax_r.get_yticklabels(), in_sums):
        text.set_color(INK if dark else MUTED)
    ax_r.set_ylim(-0.7, len(r) + 1.7)
    ax_r.set_xlim(-1.6, 28)
    ax_r.set_xticks([0, 10, 20])
    ax_r.spines["bottom"].set_bounds(0, 28)
    ax_r.set_xlabel("Offset in ice area between a sample\nand a second mapping (%)")
    ax_r.grid(axis="x", color=GRID, lw=0.4)
    ax_r.set_axisbelow(True)
    ax_r.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        loc="upper right",
        bbox_to_anchor=(1.04, 1.035),
        borderaxespad=0.0,
        borderpad=0.15,
        labelspacing=0.3,
        handletextpad=0.4,
        handlelength=1.2,
    )
    fig.text(0.012, 0.975, "a", fontsize=7, fontweight="bold", ha="left", va="top")
    fig.text(0.012, 0.385, "b", fontsize=7, fontweight="bold", ha="left", va="top")
    fig.text(0.575, 0.385, "c", fontsize=7, fontweight="bold", ha="left", va="top")
    save(fig, "fig3_measurement")


# ---------------------------------------------------------------- supplementary figure: the years of the two inventories of every pair
def years():
    fig = plt.figure(figsize=(120 * MM, 96 * MM))
    ax_t = fig.add_axes([0.36, 0.105, 0.61, 0.875])
    d = S[S.y1.notna()].copy()
    d["rank"] = d.group.map({"sum": 0, "second": 1, "other": 2})
    d = d.sort_values(["rank", "y1", "y2"], ascending=[False, False, False]).reset_index(drop=True)
    ax_t.axvspan(2000, 2020, color=BLUE_LIGHT, alpha=0.45, lw=0, zorder=0)
    for i, r in d.iterrows():
        if r.group == "other":
            ax_t.hlines(i, r.y1, r.y2, color=GREY, lw=0.8)
        else:
            ax_t.hlines(i, r.y1, r.y2, color=BLUE, lw=3.0)
            if r.group == "second":  # open bar, as the open circle of the map
                ax_t.hlines(i, r.y1 + 0.2, r.y2 - 0.2, color="white", lw=1.5)
    ax_t.set_yticks(range(len(d)))
    ax_t.set_yticklabels([SHORT[s] for s in d["sample"]], fontsize=6)
    for text, g in zip(ax_t.get_yticklabels(), d.group):
        text.set_color(INK if g != "other" else MUTED)
    ax_t.tick_params(axis="y", length=0)
    ax_t.spines["left"].set_visible(False)
    ax_t.set_ylim(-0.7, len(d) + 0.9)
    ax_t.set_xlim(1997, 2022.5)
    ax_t.set_xticks([2000, 2005, 2010, 2015, 2020])
    ax_t.set_xlabel("Years of the two inventories")
    ax_t.text(2010, len(d) + 0.75, "Period of the geodetic survey", fontsize=6, ha="center", va="top")
    handles = [
        plt.Line2D([], [], color=BLUE, lw=3.0),
        plt.Line2D(
            [],
            [],
            color=BLUE,
            lw=3.0,
            path_effects=[pe.Stroke(linewidth=3.0, foreground=BLUE), pe.Stroke(linewidth=1.5, foreground="white")],
        ),
        plt.Line2D([], [], color=GREY, lw=0.8),
    ]
    fig.legend(
        handles,
        ["Samples of the sums", "Left out of the sums", "Set aside"],
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.0),
        ncol=1,
        handlelength=1.6,
        handletextpad=0.5,
        labelspacing=0.3,
        borderaxespad=0.3,
    )
    save(fig, "figS1_years")


# ---------------------------------------------------------------- supplementary figure: one glacier unit at two dates
def unit():
    fig = plt.figure(figsize=(88 * MM, 70 * MM))
    ax_g = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    c1, k1 = read_glims([POLY / "glims_subm_762.geojson"])
    c2, k2 = read_glims([POLY / "glims_subm_774.geojson"])
    a1, a2, n = glacier_panel(ax_g, c1, k1, c2, k2, "glac_id", "G042766E43151N", 2)
    ax_g.text(
        0.985,
        0.985,
        f"Lekziri Glacier, Greater Caucasus\n{a1:.1f} km$^2$ in 2000\n{a2:.1f} km$^2$ in 2020, in {n} parts",
        transform=ax_g.transAxes,
        ha="right",
        va="top",
        fontsize=6,
        linespacing=1.25,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.85},
    )
    ax_g.add_patch(
        plt.Rectangle((0.56, 0.02), 0.43, 0.215, transform=ax_g.transAxes, fc="white", ec="none", alpha=0.85, zorder=5)
    )
    for text, col, yy in (
        ("Ice in 2020", BLUE_MID, 0.19),
        ("Ice lost since 2000", ORANGE_LIGHT, 0.125),
        ("Outline of the unit", None, 0.06),
    ):
        if col:
            ax_g.add_patch(
                plt.Rectangle((0.58, yy - 0.016), 0.05, 0.036, transform=ax_g.transAxes, fc=col, ec="none", zorder=6)
            )
        else:
            ax_g.plot([0.58, 0.63], [yy + 0.002, yy + 0.002], transform=ax_g.transAxes, color=INK, lw=0.6, zorder=6)
        ax_g.text(0.65, yy + 0.002, text, transform=ax_g.transAxes, ha="left", va="center", fontsize=6, zorder=6)
    save(fig, "figS2_unit")


def sums():
    """Figure 5: implied against mapped area loss for samples, summed over sets of samples, and by classes inside the samples."""
    fig = plt.figure(figsize=(180 * MM, 90 * MM))
    ax = fig.add_axes([0.065, 0.125, 0.40, 0.86])
    ax_f = fig.add_axes([0.70, 0.635, 0.29, 0.345])
    ax_s = fig.add_axes([0.575, 0.125, 0.19, 0.335])
    ax_l = fig.add_axes([0.80, 0.125, 0.19, 0.335])
    lo, hi = 0.04, 3.0
    xs = np.array([lo, hi])
    ax.fill_between(xs, 0.7 * xs, 1.3 * xs, color="#efefef", lw=0, zorder=0)
    ax.plot(xs, xs, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for g in ("other", "second", "sum"):
        d = S[(S.group == g) & (S.a_screen_mapped < 0) & (S.a_screen_implied < 0)]
        m, i = -d.a_screen_mapped, -d.a_screen_implied
        if g != "other":
            ax.errorbar(
                m,
                i,
                yerr=[i - m * d.a_screen_tot_lo, m * d.a_screen_tot_hi - i],
                fmt="none",
                ecolor=BLUE_MID,
                elinewidth=0.6,
                capsize=1.3,
                capthick=0.6,
                zorder=2,
            )
        ax.plot(m, i, ls="none", zorder=ZORDER[g], **STYLE[g])
    for name, dx, dy, ha in (
        ("Chandra-Bhaga basin", 6, 0, "left"),
        ("Svalbard", 6, -1, "left"),
        ("Kenai Peninsula", -13, 34, "center"),
    ):
        r = S[S["sample"] == name].iloc[0]
        ax.annotate(
            SHORT[name],
            (-r.a_screen_mapped, -r.a_screen_implied),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.5,
            ha=ha,
            va="center",
            zorder=6,
            arrowprops={"arrowstyle": "-", "lw": 0.3, "color": MUTED, "shrinkA": 1, "shrinkB": 2.5}
            if abs(dx) > 10
            else None,
        )
    ax.text(0.062, 0.062 * 1.3 * 1.2, "±30%", fontsize=5.5, color=MUTED, rotation=45, ha="center", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", anchor="SW")
    ticks = [0.05, 0.1, 0.2, 0.5, 1, 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Mapped area loss (% per year)")
    ax.set_ylabel("Area loss implied by the volume loss (% per year)")
    status_legend(ax, short=True, loc="upper left")
    # b: the implied loss relative to the mapped loss, summed over sets of samples
    sr = PS["summed_ratio"]
    st = sr["sets"]
    w, ns = EV["sets"]["wide"]["a_screen"]["pooled"], EV["sets"]["wide_without_svalbard"]["a_screen"]["pooled"]
    rows = [
        (f"The {st['thirteen']['samples']} samples of the sums", w["ratio"], w["ci95"], sr["samples_resampled"]),
        ("The same without Svalbard", ns["ratio"], ns["ci95"], sr["samples_resampled_without_svalbard"]),
        (
            f"{st['with_second_mapping']['samples']} samples with a second mapping",
            st["with_second_mapping"]["ratio"],
            None,
            st["with_second_mapping"]["samples_resampled"],
        ),
        (
            "With the six samples left out",
            st["thirteen_and_set_aside_above_10pct"]["ratio"],
            None,
            st["thirteen_and_set_aside_above_10pct"]["samples_resampled"],
        ),
        (
            f"All {st['all_measured']['samples']} samples",
            st["all_measured"]["ratio"],
            None,
            st["all_measured"]["samples_resampled"],
        ),
    ]
    yy = np.arange(len(rows))[::-1]
    ax_f.plot([1, 1], [-0.6, len(rows) - 0.45], color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)  # ends below the key
    for y0, (lab, ratio, thick, thin) in zip(yy, rows):
        ax_f.hlines(y0, thin[0], thin[1], color=ORANGE, lw=0.7, zorder=2)
        if thick:
            ax_f.hlines(y0, thick[0], thick[1], color=ORANGE, lw=2.6, alpha=0.45, zorder=2)
        ax_f.plot(ratio, y0, ls="none", zorder=3, **IMPLIED)
        ax_f.text(1.345, y0, f"{ratio:.2f}", fontsize=5.5, ha="right", va="center")
    ax_f.set_yticks(yy)
    ax_f.set_yticklabels([r[0] for r in rows])
    ax_f.tick_params(axis="y", length=0)
    ax_f.spines["left"].set_visible(False)
    ax_f.set_ylim(-0.6, len(rows) + 0.75)
    ax_f.set_xlim(0.58, 1.35)
    ax_f.set_xticks([0.6, 0.8, 1.0, 1.2])
    ax_f.set_xlabel("Implied loss relative to mapped loss, summed")
    ax_f.plot([], [], color=ORANGE, lw=2.6, alpha=0.45, label="95% interval within the samples")
    ax_f.plot([], [], color=ORANGE, lw=0.7, label="95% interval, whole samples resampled")
    ax_f.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.03),
        borderaxespad=0.0,
        labelspacing=0.25,
        handletextpad=0.4,
        handlelength=1.6,
    )
    # c: classes inside the samples, relative to the ratio of each sample
    for axc, key, xlabel, ticks in (
        (ax_s, "size", "Glacier area (km$^2$)", ["below 1", "1 to 5", "5 or more"]),
        (ax_l, "slope", "Mean surface slope (degrees)", ["below 15", "15 to 25", "25 or more"]),
    ):
        names = PS["inside_samples"][key]["classes"]
        axc.axhline(1, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
        for _, g in PC[PC.classes == key].groupby("sample"):
            xk = [names.index(c) for c in g["class"]]
            axc.plot(
                xk, g.relative_ratio, color=GREY, lw=0.5, marker="o", ms=1.4, mfc=GREY, mec="none", alpha=0.75, zorder=2
            )
        axc.plot(range(len(names)), PS["inside_samples"][key]["factor"], color=ORANGE, lw=1.0, zorder=3, **IMPLIED)
        axc.set_yscale("log")
        axc.set_ylim(0.38, 3.6)
        axc.set_yticks([0.5, 0.7, 1, 1.5, 2, 3])
        axc.set_yticklabels(["0.5", "0.7", "1", "1.5", "2", "3"])
        axc.minorticks_off()
        axc.set_xticks(range(len(names)))
        axc.set_xticklabels(ticks)
        axc.set_xlim(-0.35, len(names) - 0.65)
        axc.set_xlabel(xlabel)
    ax_s.set_ylabel("Implied relative to mapped loss,\ndivided by the ratio of the sample")
    ax_l.set_yticklabels([])
    ax_l.plot([], [], color=GREY, lw=0.5, marker="o", ms=1.4, mfc=GREY, mec="none", label="One sample")
    ax_l.plot([], [], color=ORANGE, lw=1.0, label="All samples together", **IMPLIED)
    ax_l.legend(
        frameon=False, loc="upper right", borderaxespad=0.1, labelspacing=0.25, handletextpad=0.4, handlelength=1.6
    )
    letter(ax, "a", x=-0.13, y=0.985)
    letter(ax_f, "b", x=-0.78, y=0.985)
    letter(ax_s, "c", x=-0.33, y=1.03)
    save(fig, "fig5_sums")


# ---------------------------------------------------------------- supplementary figure: predictions without the volume change of the sample
def nulls():
    fig = plt.figure(figsize=(120 * MM, 52 * MM))
    ax_n = fig.add_axes([0.37, 0.22, 0.60, 0.74])
    names = [
        "Volume change of\nthe sample",
        "Mean thinning of\nthe other samples",
        "Mapped rates of the other\nsamples by size class",
    ]
    keys = ["relation", "thinning_of_the_others", "size_only"]
    yy = np.arange(3)[::-1]
    for k, key in enumerate(("a_screen", "c_screen")):
        vals = [EV["sets"]["wide"][f"{key}_nulls"][q] for q in keys]
        cols = [ORANGE, GREY, GREY] if k == 0 else [ORANGE_LIGHT, GREY_LIGHT, GREY_LIGHT]
        ax_n.barh(yy + (0.2 if k == 0 else -0.2), vals, height=0.36, color=cols, lw=0)
        for y0, val in zip(yy + (0.2 if k == 0 else -0.2), vals):
            ax_n.text(val + 0.015, y0, f"{val:.2f}", va="center", ha="left", fontsize=5.5)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=GREY, ec="none"), plt.Rectangle((0, 0), 1, 1, fc=GREY_LIGHT, ec="none")]
    ax_n.set_yticks(yy)
    ax_n.set_yticklabels(names)
    ax_n.tick_params(axis="y", length=0)
    ax_n.spines["left"].set_visible(False)
    ax_n.set_ylim(-0.55, 3.25)
    ax_n.set_xlim(0, 1.0)
    ax_n.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_n.set_xlabel("Error of the predicted rate (mean absolute log ratio)")
    ax_n.grid(axis="x", color=GRID, lw=0.4)
    ax_n.set_axisbelow(True)
    ax_n.legend(
        handles,
        ["Ice assigned to the glacier (dark)", "Ice inside its outline (light)"],
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.06),
        ncol=1,
        borderaxespad=0.1,
        borderpad=0.25,
        labelspacing=0.3,
        handlelength=1.0,
        handletextpad=0.3,
    )
    save(fig, "figS5_nulls")


# ---------------------------------------------------------------- strips of values with their median and quartiles
def strip(ax, groups, ymax, fmt="{:.1f}"):
    """groups: list of (label, values of the first measure, values of the second measure or None, colour, hatched box).

    Values above ymax are drawn in a band of their own above the data (a triangle with the value centred above it), so that no value label can meet a data point.
    """
    any_beyond = any(
        np.nanmax(np.asarray(v, dtype=float)) > ymax for g in groups for v in (g[1], g[2]) if v is not None
    )
    top = ymax * (1.19 if any_beyond else 1.0)
    for k, (lab, a, c, col, hatched) in enumerate(groups):
        for vals, dx, filled in ((a, -0.17 if c is not None else 0.0, True), (c, 0.17, False)):
            if vals is None:
                continue
            vals = np.sort(np.asarray(vals, dtype=float))
            vals = vals[np.isfinite(vals)]
            jit = (np.arange(len(vals)) % 3 - 1) * 0.055
            inside = vals <= ymax
            ax.plot(
                k + dx + jit[inside],
                vals[inside],
                ls="none",
                marker="D" if filled else "_",
                ms=2.6 if filled else 4.2,
                mfc=col if filled else "none",
                mec="white" if filled else col,
                mew=0.4 if filled else 1.0,
                zorder=3,
            )
            beyond = vals[~inside]
            for j, vv in enumerate(beyond):
                xb = k + dx + (j - (len(beyond) - 1) / 2) * 0.16
                ax.plot(
                    xb,
                    ymax * 1.045,
                    ls="none",
                    marker="^",
                    ms=3.0,
                    mfc=col if filled else "white",
                    mec=col,
                    mew=0.6,
                    zorder=4,
                    clip_on=False,
                )
                ax.text(xb, ymax * 1.085, fmt.format(vv), fontsize=5, ha="center", va="bottom", color=col, zorder=4)
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            ax.add_patch(plt.Rectangle((k + dx - 0.13, q1), 0.26, q3 - q1, fc=col, ec="none", alpha=0.16, zorder=1))
            if hatched:  # mappings: hatched boxes, so that they read apart from the samples without colour
                ax.add_patch(
                    plt.Rectangle(
                        (k + dx - 0.13, q1),
                        0.26,
                        q3 - q1,
                        fc="none",
                        ec=col,
                        lw=0.0,
                        hatch="////",
                        alpha=0.55,
                        zorder=1,
                    )
                )
            ax.hlines(med, k + dx - 0.13, k + dx + 0.13, color=col, lw=1.2, zorder=2)
    if any_beyond:
        ax.axhline(ymax, color=MUTED, lw=0.4, ls=(0, (1, 2)), zorder=1)
        ax.text(len(groups) - 0.47, ymax * 1.012, "beyond the axis", fontsize=5, ha="right", va="bottom", color=MUTED)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(0, top)
    ax.spines["left"].set_bounds(0, ymax)
    ax.set_yticks([t for t in ax.get_yticks() if t <= ymax + 1e-9])
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)


def paired():
    """Figure 4: the departure of the implied from the mapped change beside the difference between two mappings."""
    fig = plt.figure(figsize=(180 * MM, 126 * MM))
    ax = fig.add_axes([0.20, 0.072, 0.37, 0.915])
    ax_b = fig.add_axes([0.755, 0.585, 0.235, 0.40])
    ax_c = fig.add_axes([0.755, 0.072, 0.235, 0.345])
    rep = Y[(Y.kind == "replicate") & (Y.independent == 1)]
    t = S.set_index("sample")
    off = lambda n: float(rep[rep["sample"] == n].pct_a.mean())  # noqa: E731
    dep = lambda n, k="a_screen": float(abs(t.loc[n, f"{k}_implied"] - t.loc[n, f"{k}_mapped"]) * t.loc[n, "span"])  # noqa: E731
    second = PS["second_mapping"]["samples"]
    g1 = sorted([n for n in second if t.group[n] == "sum"], key=off)
    g2 = sorted([n for n in second if t.group[n] != "sum"], key=off)
    g3 = sorted(PS["without_second_mapping"]["samples"], key=dep)
    rows, heads, y = [], [], 0.0
    for title, names in (
        ("Second mapping within 10%", g1),
        ("Second mapping beyond 10%", g2),
        ("No second mapping", g3),
    ):
        heads.append((y, title))
        y -= 0.95
        for n in names:
            rows.append((y, n))
            y -= 1.0
        y -= 0.45
    for y0, n in rows:
        r = t.loc[n]
        change = -r.a_screen_mapped * r.span
        ends = [change * abs(q - 1) for q in (r.a_screen_tot_lo, r.a_screen_tot_hi)]
        lo = 0.0 if r.a_screen_tot_lo <= 1 <= r.a_screen_tot_hi else min(ends)
        m = rep[rep["sample"] == n]
        yd, yo = (
            (y0 - 0.19, y0 + 0.19) if len(m) else (y0, y0)
        )  # the departure on the lower line of a row, the offsets on the upper line
        ax.hlines(yd, lo, max(ends), color=ORANGE, lw=2.2, alpha=0.32, zorder=2)
        ax.plot(
            [dep(n, k) for k in ("a_none", "c_screen", "c_none")],
            [yd] * 3,
            ls="none",
            marker="|",
            ms=3.4,
            mec=ORANGE,
            mew=0.8,
            zorder=3,
        )
        if len(m):
            c = m.pct_c.dropna()
            ax.plot(c, [yo] * len(c), ls="none", marker="|", ms=5.5, mec=PURPLE, mew=1.1, zorder=4)
            ax.plot(m.pct_a, [yo] * len(m), ls="none", zorder=5, **SECOND)
        ax.plot(dep(n), yd, ls="none", zorder=6, **IMPLIED)
    for y0, title in heads:
        ax.text(0.25, y0, title, fontsize=6, style="italic", ha="left", va="center", color=INK)
    ax.set_yticks([y0 for y0, _ in rows])
    ax.set_yticklabels([SHORT[n] for _, n in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(rows[-1][0] - 0.75, 0.6)
    ax.set_xlim(0, 28)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Per cent of the first-date ice")
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    handles = [
        plt.Line2D([], [], ls="none", **SECOND),
        plt.Line2D([], [], ls="none", marker="|", ms=5.5, mec=PURPLE, mew=1.1),
        plt.Line2D([], [], ls="none", **IMPLIED),
        plt.Line2D([], [], color=ORANGE, lw=2.2, alpha=0.32),
        plt.Line2D([], [], ls="none", marker="|", ms=3.4, mec=ORANGE, mew=0.8),
    ]
    labels = [
        "Offset of a second mapping",
        "Offset, ice inside the outline",
        "Departure",
        "95% interval of the departure",
        "Departure, other variants",
    ]
    ax.legend(
        handles,
        labels,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.985),
        borderaxespad=0.0,
        labelspacing=0.4,
        handletextpad=0.5,
        handlelength=1.4,
    )
    # b: identical glacier units: the change mapped by the team of the sample, with the inventory of the other team, and implied
    u = PU[PU.variant == "a_screen"].set_index("sample")
    un = PU[PU.variant == "a_none"].set_index("sample")
    order = [
        ("European Alps", u, "European Alps"),
        ("Greater Caucasus", u, "Greater Caucasus"),
        ("New Zealand, one group", u, "New Zealand"),
        ("Kenai Peninsula", u, "Kenai Peninsula"),
        ("Southern Andes", un, "Southern Andes\n(no screen)"),
    ]
    for i, (n, table, lab) in enumerate(order[::-1]):
        r = table.loc[n]
        ax_b.hlines(
            i,
            min(-r.mapped_pct, -r.other_team_pct),
            max(-r.mapped_pct, -r.other_team_pct),
            color=GRID,
            lw=1.6,
            zorder=1,
        )
        ax_b.plot(-r.mapped_pct, i, ls="none", zorder=3, **MAPPED)
        ax_b.plot(-r.other_team_pct, i, ls="none", zorder=3, **SECOND)
        ax_b.plot(-r.implied_pct, i - 0.3, ls="none", zorder=4, **IMPLIED)
    ax_b.set_yticks(range(len(order)))
    ax_b.set_yticklabels([o[2] for o in order[::-1]])
    ax_b.tick_params(axis="y", length=0)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_ylim(-0.75, len(order) + 0.95)
    ax_b.set_xlim(0, 27)
    ax_b.set_xticks([0, 5, 10, 15, 20, 25])
    ax_b.set_xlabel("Area lost on identical units (% of the ice)")
    ax_b.grid(axis="x", color=GRID, lw=0.4)
    ax_b.set_axisbelow(True)
    hb = [
        plt.Line2D([], [], ls="none", **MAPPED),
        plt.Line2D([], [], ls="none", **SECOND),
        plt.Line2D([], [], ls="none", **IMPLIED),
    ]
    ax_b.legend(
        hb,
        ["Mapped by the team of the sample", "Mapped with the other team", "Implied by the volume loss"],
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.03),
        borderaxespad=0.0,
        borderpad=0.25,
        labelspacing=0.3,
        handletextpad=0.3,
    )
    # c: two mapped changes of the same glaciers and years, and the implied rates of the years of each team
    sh = Y[(Y.kind == "shared_pairs") & (Y.same_years == 1)].copy()
    lab = {"S2": "Greater Caucasus", "S3": "Alps and Austria", "S4": "Norway", "S6": "Alps, two groups"}
    sh["gap"] = (sh.mapped_first_a - sh.mapped_second_a).abs()
    sh = sh.sort_values("gap").reset_index(drop=True)
    for i, r in sh.iterrows():
        ax_c.hlines(i, -r.mapped_first_a, -r.mapped_second_a, color=GRID, lw=1.6, zorder=1)
        ax_c.plot(-r.mapped_first_a, i, ls="none", zorder=3, **MAPPED)
        ax_c.plot(-r.mapped_second_a, i, ls="none", zorder=3, **SECOND)
        ax_c.plot([-r.implied_first_a, -r.implied_second_a], [i - 0.27, i - 0.27], ls="none", zorder=4, **IMPLIED)
    ax_c.set_yticks(range(len(sh)))
    ax_c.set_yticklabels([f"{lab[r.id]}\n({int(r.units):,})" for r in sh.itertuples()])
    ax_c.tick_params(axis="y", length=0)
    ax_c.spines["left"].set_visible(False)
    ax_c.set_ylim(-0.7, len(sh) - 0.45)
    ax_c.set_xlim(0, 2.1)
    ax_c.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_c.set_xlabel("Area loss of the shared glaciers (% per year)")
    ax_c.grid(axis="x", color=GRID, lw=0.4)
    ax_c.set_axisbelow(True)
    fig.text(0.012, 0.99, "a", fontsize=7, fontweight="bold", ha="left", va="top")
    fig.text(0.60, 0.99, "b", fontsize=7, fontweight="bold", ha="left", va="top")
    fig.text(0.60, 0.43, "c", fontsize=7, fontweight="bold", ha="left", va="top")
    save(fig, "fig4_paired")


# ---------------------------------------------------------------- supplementary figure: criterion on medians and upper quartiles
def firstdesign():
    plt.rcParams["hatch.linewidth"] = 0.35
    fig = plt.figure(figsize=(180 * MM, 78 * MM))
    ax_a = fig.add_axes([0.06, 0.20, 0.385, 0.765])
    ax_b = fig.add_axes([0.605, 0.20, 0.385, 0.765])
    strict, wide = S[S.status == "strict"], S[S.status.isin(["strict", "wide"])]
    rep = Y[(Y.kind == "replicate") & (Y.reference == 1)]
    sh = Y[(Y.kind == "shared_pairs") & (Y.reference == 1)]
    lg = lambda x: np.abs(np.log(x))  # noqa: E731
    pct = lambda d, k: (d[f"{k}_implied"] - d[f"{k}_mapped"]).abs() * d["span"]  # noqa: E731
    labels = [
        f"Samples with\nreproduced\ntotals ({len(strict)})",
        f"Samples of\nthe sums ({len(wide)})",
        f"Second mappings\nof the reference ({len(rep)})",
        f"Two mapped\nchanges ({len(sh)})",
    ]
    strip(
        ax_a,
        [
            (labels[0], lg(strict.a_screen), lg(strict.c_screen), ORANGE, False),
            (labels[1], lg(wide.a_screen), lg(wide.c_screen), ORANGE, False),
            (labels[2], rep.D_a, rep.D_c, PURPLE, True),
            (labels[3], sh.D_a, sh.D_c, PURPLE, True),
        ],
        1.4,
    )
    ax_a.set_ylabel("Difference between two rates (absolute log ratio)")
    strip(
        ax_b,
        [
            (labels[0], pct(strict, "a_screen"), pct(strict, "c_screen"), ORANGE, False),
            (labels[1], pct(wide, "a_screen"), pct(wide, "c_screen"), ORANGE, False),
            (labels[2], rep.pct_a, rep.pct_c, PURPLE, True),
            (labels[3], sh.pct_a, sh.pct_c, PURPLE, True),
        ],
        16.0,
    )
    ax_b.set_ylabel("Difference in units of ice area (% of the ice)")
    handles = [
        plt.Line2D([], [], ls="none", marker="D", ms=2.6, mfc=INK, mec="white", mew=0.4),
        plt.Line2D([], [], ls="none", marker="_", ms=4.2, mec=INK, mew=1.0),
        plt.Line2D([], [], color=INK, lw=1.2),
        plt.Rectangle((0, 0), 1, 1, fc=INK, ec="none", alpha=0.16),
    ]
    fig.legend(
        handles,
        ["Ice assigned to the glacier", "Ice inside its outline", "Median", "Range between the quartiles"],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        columnspacing=2.0,
        handletextpad=0.4,
        handlelength=1.3,
        borderaxespad=0.2,
    )
    letter(ax_a, "a", x=-0.115, y=1.0)
    letter(ax_b, "b", x=-0.115, y=1.0)
    save(fig, "figS3_firstdesign")


# ---------------------------------------------------------------- figure 5: the inference and the assumed rates
def inference():
    plt.rcParams["hatch.linewidth"] = 0.3
    plt.rcParams["hatch.color"] = "white"
    fig = plt.figure(figsize=(180 * MM, 104 * MM))
    ax_a = fig.add_axes([0.175, 0.10, 0.365, 0.765])
    ax_b = fig.add_axes([0.775, 0.50, 0.215, 0.475])
    ax_c = fig.add_axes([0.645, 0.10, 0.345, 0.27])
    reg = (
        pd.read_csv(FINAL / "global_by_region.csv")
        .sort_values("implied_pct_per_yr", ascending=False)
        .reset_index(drop=True)
    )
    G = json.loads((FINAL / "global.json").read_text())
    y = np.arange(len(reg))
    for k in (8, 11, 12):  # the three regions in which mapped and implied rates both exceed the prescribed rate
        i = int(np.where(reg.O1Region.to_numpy() == k)[0][0])
        ax_a.axhspan(i - 0.5, i + 0.5, color="#f3ecdc", lw=0, zorder=0)
    lower, upper = (
        y - 0.17,
        y + 0.2,
    )  # prescribed and implied rates on the lower line of a row, the mapped rates of the samples on the upper line
    ax_a.hlines(lower, -reg.assumed_pct_per_yr, -reg.implied_pct_per_yr, color=GRID, lw=1.6, zorder=1)
    ax_a.plot(
        -reg.assumed_pct_per_yr,
        lower,
        ls="none",
        marker="|",
        ms=6.0,
        mec=GREY,
        mew=1.7,
        zorder=3,
        label="Prescribed in the mass assessments (all glaciers)",
    )
    ax_a.plot(
        -reg.implied_pct_per_yr,
        lower,
        ls="none",
        zorder=4,
        label="Implied by the volume loss (land-terminating)",
        **{**IMPLIED, "ms": 3.4},
    )
    pos = {int(k): i for i, k in enumerate(reg.O1Region)}
    for g in ("second", "sum"):
        d = S[(S.group == g) & S.o1.notna() & S.o1.isin(list(pos))]
        ax_a.plot(-d.a_screen_mapped, [pos[int(k)] + 0.2 for k in d.o1], ls="none", zorder=5, **{**STYLE[g], "ms": 3.3})
    ax_a.plot([], [], ls="none", label="Mapped, samples of the sums", **{**STYLE["sum"], "ms": 3.3})
    ax_a.plot([], [], ls="none", label="Mapped, samples left out of the sums", **{**STYLE["second"], "ms": 3.3})
    for i in y[:-1]:
        ax_a.axhline(i + 0.5, color=GRID, lw=0.3, zorder=0.5)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([{"Central Europe": "Central Europe (Alps)"}.get(r, r) for r in reg.region])
    ax_a.tick_params(axis="y", length=0)
    ax_a.spines["left"].set_visible(False)
    for lab, share in zip(
        ax_a.get_yticklabels(), reg.share_of_region_area
    ):  # bold where land-terminating glaciers hold at least 90% of the regional area
        lab.set_fontweight("bold" if share >= 0.9 else "normal")
        lab.set_color(INK if share >= 0.9 else MUTED)
    ax_a.set_ylim(-0.7, len(reg) - 0.3)
    ax_a.set_xlim(0, 1.85)
    ax_a.set_xlabel("Area loss (% per year)")
    ax_a.grid(axis="x", color=GRID, lw=0.4)
    ax_a.set_axisbelow(True)
    fig.legend(
        *ax_a.get_legend_handles_labels(),
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.995),
        ncol=2,
        labelspacing=0.35,
        handletextpad=0.2,
        columnspacing=1.2,
        borderaxespad=0.0,
    )
    fig.text(
        0.036,
        0.915,
        "Bold: land-terminating glaciers hold at least 90% of the area of the region",
        fontsize=5.5,
        ha="left",
        va="center",
        color=INK,
    )
    fig.text(
        0.036,
        0.888,
        "Shaded: mapped and implied rates both exceed the prescribed rate",
        fontsize=5.5,
        ha="left",
        va="center",
        color=INK,
    )
    # b: the sum over all land-terminating glaciers, and how far it moves
    area = G["area_km2"]
    rs = G["range_from_samples"]
    central = -G["loss_pct"]
    gam = [
        -100 * G["variants_km2"][f"exponent {g}, same {k}"] / area
        for g in (1.25, 1.5)
        for k in ("coefficient", "total volume")
    ]
    cls = [-PS["inside_samples"][k]["central_value_with_class_factors_pct"] for k in ("size", "slope")]
    rows = [
        ("Ratios of the 13 samples,\none for each region", *[-x for x in rs["wide set, assigned measure"]["loss_pct"]]),
        (
            "Without Svalbard and\nthe Chandra-Bhaga basin",
            *[-x for x in rs["wide set without Svalbard and the Chandra-Bhaga basin, assigned measure"]["loss_pct"]],
        ),
        ("Ratios of all 25 samples", *[-x for x in rs["all samples measured, assigned measure"]["loss_pct"]]),
        ("One ratio for all regions", *[-x for x in rs["wide set, one ratio drawn for all regions"]["loss_pct"]]),
        (
            "Scaling coefficient\nvaried by one fifth",
            -100 * G["variants_km2"]["scaling coefficient 0.041"] / area,
            central,
            -100 * G["variants_km2"]["scaling coefficient 0.027"] / area,
        ),
        ("Exponent of 1.25 to 1.5", min(gam), central, max(gam)),
        ("Class factors of\nsize and slope", min(cls + [central]), central, max(cls + [central])),
    ]
    yy = np.arange(len(rows))[::-1]
    xmax = 24.0
    ax_b.axvline(central, color=ORANGE, lw=0.8, zorder=1)
    for y0, (lab, lo, mid, hi) in zip(yy, rows):
        ax_b.hlines(y0, lo, min(hi, xmax - 0.3), color=ORANGE, lw=2.4, alpha=0.45, zorder=2)
        if hi > xmax:  # the bar ends beyond the axis: an arrow at its end and the value in numbers
            ax_b.annotate(
                "",
                (xmax, y0),
                xytext=(xmax - 2.6, y0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "lw": 0.7,
                    "color": ORANGE,
                    "mutation_scale": 5,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
                zorder=3,
            )
            ax_b.text(xmax - 0.2, y0 + 0.32, f"to {hi:.0f}%", fontsize=5.5, color=ORANGE, ha="right", va="bottom")
        ax_b.plot(mid, y0, ls="none", zorder=3, **{**IMPLIED, "ms": 3.3})
    ax_b.set_yticks(yy)
    ax_b.set_yticklabels([r[0] for r in rows])
    ax_b.tick_params(axis="y", length=0)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_ylim(-0.6, len(rows) + 0.3)
    ax_b.set_xlim(0, xmax)
    ax_b.set_xticks([0, 5, 10, 15, 20])
    ax_b.set_xlabel("Area lost from 2000 to 2019 (%)")
    ax_b.text(
        central + 0.4, len(rows) - 0.15, f"Implied {central:.1f}%", fontsize=5.5, color=ORANGE, ha="left", va="center"
    )
    # c: where the implied loss comes from
    g = glob.product_glaciers(GEO)
    g = g[~g.O1Region.isin(glob.OUTSIDE) & g.v0019.notna() & (g.TermType == 0) & (g.Form == 0)].copy()
    g["loss"] = -v.implied_loss(g.A.to_numpy(), g.v0019.to_numpy() / 1e9, np.full(len(g), glob.YEARS)) * glob.YEARS
    g["size"] = pd.cut(g.A, v.SIZE_EDGES, labels=SIZE_TICKS)
    s = g.groupby("size", observed=True).agg(A=("A", "sum"), loss=("loss", "sum"))
    x = np.arange(6)
    w = 0.36
    ax_c.bar(
        x - w / 2,
        100 * s.A / s.A.sum(),
        width=w,
        color=BLUE_LIGHT,
        ec=BLUE_MID,
        lw=0.4,
        hatch="////",
        label="Share of glacier area",
    )
    ax_c.bar(x + w / 2, 100 * s.loss / s.loss.sum(), width=w, color=ORANGE, lw=0, label="Share of implied area loss")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(SIZE_TICKS)
    ax_c.set_xlabel("Glacier area (km$^2$)")
    ax_c.set_ylabel("Share (%)")
    ax_c.set_ylim(0, 50)
    ax_c.grid(axis="y", color=GRID, lw=0.4)
    ax_c.set_axisbelow(True)
    ax_c.legend(frameon=False, loc="upper center", borderaxespad=0.2, labelspacing=0.3)
    fig.text(0.02, 0.985, "a", fontsize=7, fontweight="bold", ha="right", va="top")
    letter(ax_b, "b", x=-0.50, y=0.99)
    letter(ax_c, "c", x=-0.12, y=1.03)
    save(fig, "fig6_inference")


# ---------------------------------------------------------------- supplementary figure: the four variants of the measurement
def variants():
    fig, axs = plt.subplots(2, 2, figsize=(140 * MM, 138 * MM))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.075, top=0.985, wspace=0.22, hspace=0.20)
    lo, hi = 0.04, 3.0
    xs = np.array([lo, hi])
    ticks = [0.05, 0.1, 0.2, 0.5, 1, 2]
    VARIANT = {
        "a_screen": "Ice assigned to the glacier,\nwith the screen",
        "a_none": "Ice assigned to the glacier,\nwithout the screen",
        "c_screen": "Ice inside the outline,\nwith the screen",
        "c_none": "Ice inside the outline,\nwithout the screen",
    }
    for ax, key, lab in zip(axs.flat, ("a_screen", "a_none", "c_screen", "c_none"), "abcd"):
        ax.text(0.97, 0.04, VARIANT[key], transform=ax.transAxes, fontsize=6, ha="right", va="bottom", linespacing=1.15)
        ax.fill_between(xs, 0.7 * xs, 1.3 * xs, color="#efefef", lw=0, zorder=0)
        ax.plot(xs, xs, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
        for g in ("other", "second", "sum"):
            d = S[(S.group == g) & (S[f"{key}_mapped"] < 0) & (S[f"{key}_implied"] < 0)]
            ax.plot(-d[f"{key}_mapped"], -d[f"{key}_implied"], ls="none", zorder=ZORDER[g], **STYLE[g])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        letter(ax, lab, x=-0.13, y=0.97)
    for ax in axs[1]:
        ax.set_xlabel("Mapped area loss (% per year)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Area loss implied by the volume loss (% per year)")
    status_legend(axs[0, 0], short=True, loc="upper left")
    save(fig, "figS4_variants")


if __name__ == "__main__":
    for f in (
        [measurement, paired, sums, inference, years, unit, variants, nulls, firstdesign]
        if len(sys.argv) < 6
        else [globals()[n] for n in sys.argv[5:]]
    ):
        f()
        print(f.__name__, "done", flush=True)
