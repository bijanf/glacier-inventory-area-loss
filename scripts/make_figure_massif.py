"""One mountain massif in perspective: glacier area mapped by two teams at two dates, and the loss that the ice loss implies.

The scene shows the terrain of the massif with the ice that two teams mapped at nearly the same date (ice mapped by
both, ice mapped by one team alone) and the ice of the first date that neither maps any more. Beside it stand the rates
of area loss that each team maps and the rate that volume and area scaling implies from the measured volume change.
The numbers of the scene are written to a JSON file.

Usage:  python make_figure_massif.py DEM_TIF POLYGON_DIR SERIES_DIR PAIR_A_CSV PAIR_B_CSV OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import shapely
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from rasterio import features
from scipy import ndimage

import validate_area_from_volume as v
from overlay_outline_epochs import read_glims

DEM, POLY, SERIES, PAIR_A, PAIR_B, OUT = (Path(a) for a in sys.argv[1:7])
DRAFT_CELL = float(sys.argv[7]) if len(sys.argv) > 7 else None  # coarser grid for layout tests
FIRST_A, SECOND_A, FIRST_B, SECOND_B = 818, 820, 731, 710  # submissions of the two teams
CENTRE, AZIMUTH = (
    (339600.0, 5083300.0),
    42.0,
)  # centre of the scene (UTM zone 32N, metres) and direction of its long axis, degrees east of north
HALF_LENGTH, HALF_WIDTH = 17500.0, 8600.0  # half extent of the scene along and across the axis, metres
CELL, EXAG, BASE = (
    DRAFT_CELL or 40.0,
    1.4,
    600.0,
)  # grid spacing of the scene (m), vertical exaggeration, elevation of the base of the block (m)
AX_X = (-np.sin(np.radians(AZIMUTH)), -np.cos(np.radians(AZIMUTH)))  # scene x: along the massif toward the south-west
AX_Y = (
    np.cos(np.radians(AZIMUTH)),
    -np.sin(np.radians(AZIMUTH)),
)  # scene y: across the massif toward the south-east (away from the viewer)
MM = 1 / 25.4
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, GREY = "#1f5fa8", "#d1670f", "#8a8a8a"
HEIGHT = 95.0  # height of the figure, mm
BLOCK_WIDTH, BLOCK_LEFT, BLOCK_CENTRE = (
    0.675,
    0.012,
    0.40,
)  # width, left edge and vertical centre of the block, as shares of the figure
C_BOTH, C_ONE, C_LOST = np.array([0.80, 0.90, 0.98]), np.array([0.42, 0.20, 0.60]), np.array([0.93, 0.50, 0.12])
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
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def ice_of(subm: int, box) -> shapely.Geometry:
    g, r = read_glims([POLY / f"glims_subm_{subm}.geojson"])
    ll = gpd.GeoSeries([box], crs="EPSG:32632").to_crs("EPSG:4326").total_bounds
    g = g.cx[ll[0] - 0.1 : ll[2] + 0.1, ll[1] - 0.1 : ll[3] + 0.1].to_crs("EPSG:32632")
    r = r.cx[ll[0] - 0.1 : ll[2] + 0.1, ll[1] - 0.1 : ll[3] + 0.1].to_crs("EPSG:32632")
    rock = shapely.unary_union(r.geometry.to_numpy()) if len(r) else shapely.Polygon()
    return shapely.intersection(shapely.difference(shapely.unary_union(g.geometry.to_numpy()), rock), box)


def scene_numbers(box) -> tuple[dict, dict]:
    ice = {k: ice_of(k, box) for k in (FIRST_A, SECOND_A, FIRST_B, SECOND_B)}
    km2 = lambda x: float(x.area / 1e6)  # noqa: E731
    parts = {
        "both": shapely.intersection(ice[SECOND_A], ice[SECOND_B]),
        "one": shapely.symmetric_difference(ice[SECOND_A], ice[SECOND_B]),
        "lost": shapely.difference(ice[FIRST_A], shapely.union(ice[SECOND_A], ice[SECOND_B])),
    }
    n = {
        "first_a_km2": km2(ice[FIRST_A]),
        "second_a_km2": km2(ice[SECOND_A]),
        "first_b_km2": km2(ice[FIRST_B]),
        "second_b_km2": km2(ice[SECOND_B]),
        "both_km2": km2(parts["both"]),
        "one_team_km2": km2(parts["one"]),
        "lost_km2": km2(parts["lost"]),
        "only_a_km2": km2(shapely.difference(ice[SECOND_A], ice[SECOND_B])),
        "only_b_km2": km2(shapely.difference(ice[SECOND_B], ice[SECOND_A])),
    }
    ll = gpd.GeoSeries([box], crs="EPSG:32632").to_crs("EPSG:4326").iloc[0]
    for tag, f in (("a", PAIR_A), ("b", PAIR_B)):
        t = v.attach_matched(pd.read_csv(f, low_memory=False), SERIES)
        t = t[shapely.contains_xy(ll, t.CenLon.to_numpy(), t.CenLat.to_numpy())]
        q = v.prepare(t, rate="matched", area="assigned", fill=(0.0, 1e9))
        mm, ii = v.rates(q)
        n.update(
            {
                f"units_{tag}": int(len(q)),
                f"y1_{tag}": int(q.y1.median()),
                f"y2_{tag}": int(q.y2.median()),
                f"mapped_{tag}": mm,
                f"implied_{tag}": ii,
                f"volume_change_km3_{tag}": float((q.dV * q.dt).sum()),
                f"thinning_m_per_yr_{tag}": float(1000 * q.dV.sum() / q.Area.sum()),
            }
        )
    return n, parts


def scene_box() -> shapely.Geometry:
    cx, cy = CENTRE
    pts = [
        (
            cx + sx * HALF_LENGTH * AX_X[0] + sy * HALF_WIDTH * AX_Y[0],
            cy + sx * HALF_LENGTH * AX_X[1] + sy * HALF_WIDTH * AX_Y[1],
        )
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    return shapely.Polygon(pts)


def to_scene(e, n):
    """Scene coordinates (km) of a point given in UTM metres."""
    de, dn = np.asarray(e) - CENTRE[0], np.asarray(n) - CENTRE[1]
    return (de * AX_X[0] + dn * AX_X[1]) / 1000.0, (de * AX_Y[0] + dn * AX_Y[1]) / 1000.0


def scene_arrays(parts):
    """Elevation and ice class on the grid of the scene, which is rotated against the grid of the elevation model."""
    with rasterio.open(DEM) as src:
        z0 = src.read(1).astype(float)
        tr = src.transform
    cls0 = np.zeros(z0.shape, dtype=np.uint8)
    for code, key in ((1, "both"), (2, "one"), (3, "lost")):
        geoms = [g for g in getattr(parts[key], "geoms", [parts[key]]) if not g.is_empty]
        cls0[
            features.rasterize(geoms, out_shape=z0.shape, transform=tr, fill=0, default_value=1, dtype="uint8") == 1
        ] = code
    x = np.arange(-HALF_LENGTH, HALF_LENGTH + 1, CELL)
    y = np.arange(-HALF_WIDTH, HALF_WIDTH + 1, CELL)
    X, Y = np.meshgrid(x, y)
    e, n = CENTRE[0] + X * AX_X[0] + Y * AX_Y[0], CENTRE[1] + X * AX_X[1] + Y * AX_Y[1]
    col, row = (e - tr.c) / tr.a - 0.5, (tr.f - n) / (-tr.e) - 0.5
    z = ndimage.map_coordinates(z0, [row, col], order=1, mode="nearest")
    cls = ndimage.map_coordinates(cls0, [row, col], order=0, mode="nearest")
    return x / 1000.0, y / 1000.0, z, cls, CELL


def colours(z, cls, cell):
    hs = LightSource(azdeg=300, altdeg=42).hillshade(z, vert_exag=EXAG, dx=cell, dy=cell)
    t = np.clip((z - 900) / 3200, 0, 1)[..., None]
    rock = (1 - t) * np.array([0.66, 0.69, 0.62]) + t * np.array([0.86, 0.84, 0.81])  # valley floors to high rock
    rgb = rock * (0.42 + 0.72 * hs[..., None])
    for code, col, a, b in ((1, C_BOTH, 0.60, 0.50), (2, C_ONE, 0.70, 0.45), (3, C_LOST, 0.72, 0.40)):
        m = cls == code
        rgb[m] = col * (a + b * hs[m][:, None])
    return np.clip(rgb, 0, 1)


def main():
    box = scene_box()
    n, parts = scene_numbers(box)
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, z, cls, cell = scene_arrays(parts)
    n.update(
        {"scene_km": [round(2 * HALF_LENGTH / 1000, 1), round(2 * HALF_WIDTH / 1000, 1)], "summit_m": float(z.max())}
    )
    (OUT / "massif_example.json").write_text(json.dumps(n, indent=1))
    rgb = colours(z, cls, cell)
    fig = plt.figure(figsize=(180 * MM, HEIGHT * MM))
    ax = fig.add_axes(
        [0.0, -0.14, 0.74, 0.74 * 180 / HEIGHT], projection="3d", computed_zorder=False
    )  # a square: the scene is drawn inside the largest square of the axes
    ax.set_proj_type("ortho")
    X, Y = np.meshgrid(x, y)
    zk = z / 1000.0
    ax.plot_surface(
        X,
        Y,
        zk,
        facecolors=rgb,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
        rasterized=True,
        zorder=1,
    )
    # front face of the block: the terrain profile along the edge that faces the viewer
    front = [(xi, y[0], zi) for xi, zi in zip(x, zk[0])] + [(x[-1], y[0], BASE / 1000.0), (x[0], y[0], BASE / 1000.0)]
    ax.add_collection3d(Poly3DCollection([front], facecolors="#c9c5bd", edgecolors="#8f8a80", linewidths=0.3, zorder=2))
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(y.min(), y.max())
    ax.set_zlim(BASE / 1000.0, zk.max())
    aspect = (x.max() - x.min(), y.max() - y.min(), EXAG * (zk.max() - BASE / 1000.0))
    ax.set_box_aspect(aspect, zoom=1.0)
    ax.view_init(elev=46, azim=-90)
    ax.set_axis_off()
    halo = [pe.withStroke(linewidth=1.3, foreground="white")]
    for name, lon, lat, dz, ha in (
        ("Mont Blanc, 4,808 m", 6.8652, 45.8326, 0.75, "center"),
        ("Mer de Glace", 6.932, 45.917, 1.15, "center"),
        ("Glacier d'Argentière", 6.985, 45.957, 1.25, "center"),
        ("Glacier du Miage", 6.812, 45.787, 1.3, "right"),
        ("Glacier des Bossons", 6.862, 45.888, 1.5, "center"),
    ):
        pe_, pn_ = (
            gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs="EPSG:4326").to_crs("EPSG:32632").iloc[0].coords[0]
        )
        sx, sy = to_scene(pe_, pn_)
        if not (x.min() < sx < x.max() and y.min() < sy < y.max()):
            continue
        zz = zk[int(np.argmin(np.abs(y - sy))), int(np.argmin(np.abs(x - sx)))]
        ax.plot([sx, sx], [sy, sy], [zz, zz + dz], color=INK, lw=0.35, zorder=10)
        ax.text(sx, sy, zz + dz + 0.04, name, fontsize=5.5, ha=ha, va="bottom", zorder=11, path_effects=halo)
    # the limits are fixed again after all drawing, so that the block keeps its proportions; the block is then scaled and moved to its place in the figure
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(y.min(), y.max())
    ax.set_zlim(BASE / 1000.0, zk.max())

    def on_figure(px, py, pz):
        u, w, _ = proj3d.proj_transform(px, py, pz, ax.get_proj())
        return fig.transFigure.inverted().transform(ax.transData.transform((u, w)))

    def block():
        fig.canvas.draw()
        pts = np.array(
            [
                on_figure(px, py, pz)
                for px in (x.min(), x.max())
                for py in (y.min(), y.max())
                for pz in (BASE / 1000.0, zk.max())
            ]
        )
        return pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()

    b0 = block()
    ax.set_box_aspect(aspect, zoom=BLOCK_WIDTH / (b0[1] - b0[0]))
    b1 = block()
    pos = ax.get_position()
    ax.set_position([pos.x0 + BLOCK_LEFT - b1[0], pos.y0 + BLOCK_CENTRE - 0.5 * (b1[2] + b1[3]), pos.width, pos.height])
    fig.canvas.draw()
    left, right = on_figure(x.min(), y[0], BASE / 1000.0), on_figure(x.max(), y[0], BASE / 1000.0)
    per_km = (right[0] - left[0]) / (x.max() - x.min())
    yb = left[1] - 0.022
    fig.add_artist(plt.Line2D([left[0], left[0] + 5 * per_km], [yb, yb], color=INK, lw=1.0, solid_capstyle="butt"))
    fig.text(left[0] + 2.5 * per_km, yb - 0.012, "5 km", fontsize=5.5, ha="center", va="top")
    fig.text(left[0] + 6.5 * per_km, yb, "north-east", fontsize=5.5, ha="left", va="center", color=MUTED)
    fig.text(right[0], yb, "south-west", fontsize=5.5, ha="right", va="center", color=MUTED)
    # key of the scene
    kx, ky = 0.03, 0.955
    for lab, col, val in (
        ("Ice mapped by both teams in 2014 and 2015", C_BOTH, n["both_km2"]),
        ("Ice mapped by one team alone", C_ONE, n["one_team_km2"]),
        ("Ice of 2000 that neither team maps", C_LOST, n["lost_km2"]),
    ):
        fig.patches.append(
            plt.Rectangle(
                (kx, ky - 0.013),
                0.016,
                0.026,
                transform=fig.transFigure,
                fc=tuple(col),
                ec=MUTED if col is C_BOTH else "none",
                lw=0.3,
            )
        )
        fig.text(kx + 0.022, ky, f"{lab}: {val:.0f} km$^2$", fontsize=6, ha="left", va="center")
        ky -= 0.040
    # the rates of the massif
    ax_r = fig.add_axes([0.825, 0.27, 0.165, 0.44])
    # each team beside the rate that the volume change implies for its own years; mapped bars plain, implied bars hatched, so that they read apart without colour
    plt.rcParams["hatch.linewidth"] = 0.6
    plt.rcParams["hatch.color"] = "white"
    rows = [
        (f"Team A, mapped\n{n['y1_a']} to {n['y2_a']}", -n["mapped_a"], BLUE, None),
        ("implied by the\nice loss", -n["implied_a"], ORANGE, "////"),
        (f"Team B, mapped\n{n['y1_b']} to {n['y2_b']}", -n["mapped_b"], BLUE, None),
        ("implied by the\nice loss", -n["implied_b"], ORANGE, "////"),
    ]
    yy = np.array([3.3, 2.5, 1.2, 0.4])
    ratios = {1: n["implied_a"] / n["mapped_a"], 3: n["implied_b"] / n["mapped_b"]}
    for k, (y0, r) in enumerate(zip(yy, rows)):
        ax_r.barh(y0, r[1], height=0.62, color=r[2], lw=0, hatch="///" if r[3] else None)
        ax_r.text(
            r[1] + 0.05,
            y0,
            f"{r[1]:.1f}" + (f" ({ratios[k]:.2f} of mapped)" if k in ratios else ""),
            va="center",
            ha="left",
            fontsize=6,
        )
    ax_r.set_yticks(yy)
    ax_r.set_yticklabels([r[0] for r in rows], linespacing=1.05)
    ax_r.tick_params(axis="y", length=0)
    ax_r.spines["left"].set_visible(False)
    ax_r.set_xlim(0, 3.15)
    ax_r.set_xticks([0, 1, 2])
    ax_r.spines["bottom"].set_bounds(
        0, 2.6
    )  # room at the right for the value labels; ax_r.set_xlabel("Area loss (% per year)"); ax_r.set_ylim(-0.1, 3.8)
    fig.text(0.004, 0.992, "a", fontsize=7, fontweight="bold", ha="left", va="top")
    fig.text(0.715, 0.775, "b", fontsize=7, fontweight="bold", ha="left", va="top")
    fig.savefig(OUT / "fig2_massif.pdf", dpi=450)
    plt.close(fig)
    print(json.dumps({k: (round(val, 2) if isinstance(val, float) else val) for k, val in n.items()}))


if __name__ == "__main__":
    main()
