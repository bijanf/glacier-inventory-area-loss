"""Opening figure: the idea of the study in five small pictures.

a, b  One glacier at two dates. The landscape is a block that is cut along the centre line of the glacier, so that
      the cut face shows the thickness of the ice. At the second date the glacier is thinner and shorter, and dashed
      lines keep its surface and its outline of the first date.
c     Side view along the centre line: the ice between the surfaces of the two dates is the volume lost.
d     View from above: the ground between the outlines of the two dates is the area lost; two teams draw the
      outline of the second date differently.
e     What the study compares: the area loss that the volume loss implies, beside the area loss that each team maps.

The landscape is computed from simple functions and smooth random relief and is rendered here without a 3D library
(the block is sampled along lines of sight, lit by one sun with cast shadows and by the sky, and placed as an image);
the three flat pictures are vector drawings of the same glacier. The figure holds no data and is not to scale.

Usage:  python make_figure_concept.py OUT_DIR [draft]      (draft: coarse grid and a PNG, for layout tests)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, Polygon
from scipy import ndimage

OUT = Path(sys.argv[1])
DRAFT = len(sys.argv) > 2
MM = 1 / 25.4
INK, LEAD, EDGE, NAVY = "#1a1a1a", "#5a5a5a", "#5e574f", "#1c2b40"
VERM, TEAL, PURPLE = (
    "#D55E00",
    "#00795f",
    "#7b2d8e",
)  # the two losses: volume (hatching that rises to the right) and area (hatching that falls)
ICE_FILL, ICE_LINE, ROCK_FILL = "#b9d9f3", "#1f5fa8", "#dcdcdd"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans"],
        "font.size": 6,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# ---------------------------------------------------------------- page and camera
FIG_W, FIG_H, BOTTOM = 180.0, 100.0, 21.0  # millimetres; the page of the figure runs from BOTTOM to FIG_H
XL, YL, Z_BASE = 9.0, 2.7, 0.90  # the block (km): x along the glacier, y from its centre line up the valley wall, z up
L1, L2 = 7.7, 6.0  # length of the glacier at the first and at the second date
PSI, ELEV = np.radians(-10.0), np.radians(37.0)
CP, SP, CE, SE = np.cos(PSI), np.sin(PSI), np.cos(ELEV), np.sin(ELEV)
SCALE = 5.9  # millimetres per km in the two blocks
ORIGIN = [0.0, 0.0]  # place of the point (0, 0, 0) of the block that is being drawn, mm
DX = 0.008 if DRAFT else 0.004  # grid of the landscape, km
DPI, SS = (220, 1) if DRAFT else (500, 2)  # resolution of the image of a block and its oversampling
GROUND = np.array([SP, CP, 0.0])  # direction of view along the ground
FORWARD = CE * GROUND - np.array([0.0, 0.0, SE])
LIGHT = np.array([0.42, -0.52, 0.74]) / np.linalg.norm([0.42, -0.52, 0.74])
WALL = 1.6  # height of the valley wall above the bed of the centre line
HATCH_MM = 1.0  # spacing of hatching on the page

SNOW, TILL = np.array([0.93, 0.95, 0.98]), np.array([0.73, 0.72, 0.71])
BARE, FIRN, DEBRIS, MORAINE, CREV = (
    np.array([0.86, 0.93, 0.985]),
    np.array([0.97, 0.985, 1.0]),
    np.array([0.66, 0.64, 0.62]),
    np.array([0.50, 0.46, 0.42]),
    np.array([0.42, 0.62, 0.86]),
)
WATER = np.array([0.33, 0.62, 0.86])
SKYC, SUNC = np.array([0.90, 0.95, 1.06]), np.array([1.05, 1.0, 0.93])


def proj(px, py, pz):
    """Place on the page (mm) of a point of the landscape (km): parallel projection from the front left, looking down."""
    px, py, pz = np.asarray(px, float), np.asarray(py, float), np.asarray(pz, float)
    return ORIGIN[0] + SCALE * (px * CP - py * SP), ORIGIN[1] + SCALE * ((px * SP + py * CP) * SE + pz * CE)


def sstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, w):
    w = np.asarray(w, np.float32)
    if w.ndim == 2:
        w = w[..., None]
    return a * (1 - w) + b * w


def noise(shape, seed, cells, octaves=5, ridged=False):
    """Smooth random relief between -1 and 1: cubic interpolation of random grids at several scales; ridged gives sharp crests."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0, 1, shape[0], dtype=np.float32), np.linspace(0, 1, shape[1], dtype=np.float32), indexing="ij"
    )
    out, amp, total = np.zeros(shape, np.float32), 1.0, 0.0
    for o in range(octaves):
        ny, nx = max(1, int(cells[0] * 2**o)) + 3, max(1, int(cells[1] * 2**o)) + 3
        g = rng.uniform(-1, 1, (ny, nx)).astype(np.float32)
        n = ndimage.map_coordinates(g, [1 + yy * (ny - 3), 1 + xx * (nx - 3)], order=3, mode="nearest")
        if ridged:
            n = 2 * (1 - np.abs(np.clip(n, -1, 1))) ** 2 - 1
        out += amp * n
        total += amp
        amp *= 0.5
    return out / total


# ---------------------------------------------------------------- the landscape
def bed_centre(x):
    """Bed along the centre line, without the headwall: a valley that falls to the right, with a step under the icefall."""
    return 1.85 - 0.07 * x - 0.07 * np.tanh((x - 3.2) / 0.3)


def thickness(x, length, h0, thin):
    """Thickness of the ice along the centre line: it thins down the glacier and ends in a blunt front."""
    u = np.clip(x / length, 0, 1)
    return h0 * (1 - thin * u**1.3) * np.clip(1 - u**6, 0, None) ** 0.35


def margin(mask, y):
    """Largest y that holds ice in every column of the grid (nan where the column holds none)."""
    k = np.where(mask.any(axis=0), mask.shape[0] - 1 - np.argmax(mask[::-1], axis=0), -1)
    return np.where(k >= 0, y[np.clip(k, 0, None)], np.nan)


def shifted(a, sy, sx, fill):
    """The array moved so that out[i, j] = a[i + sy, j + sx]; cells without a source take the fill value."""
    out = np.full_like(a, fill)
    h, w = a.shape
    i0, i1, j0, j1 = max(0, -sy), min(h, h - sy), max(0, -sx), min(w, w - sx)
    if i1 > i0 and j1 > j0:
        out[i0:i1, j0:j1] = a[i0 + sy : i1 + sy, j0 + sx : j1 + sx]
    return out


def sunlight(Z):
    """Share of the sun that reaches each cell: 0 in the shadow that the relief casts, with a soft edge that widens with distance."""
    hor = float(np.hypot(LIGHT[0], LIGHT[1]))
    ux, uy, tan = LIGHT[0] / hor, LIGHT[1] / hor, LIGHT[2] / hor
    occ = np.full(Z.shape, -1.0, np.float32)
    step = max(1, int(round(0.008 / DX)))
    for k in range(step, int(2.4 / DX), step):
        d = k * DX
        np.maximum(
            occ, (shifted(Z, int(round(k * uy)), int(round(k * ux)), -1e3) - Z - d * tan) / (0.02 + 0.05 * d), out=occ
        )
    return 1 - sstep(occ)


def skylight(Z):
    """Share of the sky that each cell sees: hollows and the feet of walls receive less."""
    a, b = ndimage.gaussian_filter(Z, 0.04 / DX), ndimage.gaussian_filter(Z, 0.16 / DX)
    return np.clip(1 - 1.5 * np.clip(a - Z, 0, None) - 0.35 * np.clip(b - Z, 0, None), 0.45, 1.0)


def base():
    """What both dates share: the bed, the ice of each date, and the margins as two teams map them at the second date."""
    x = np.arange(0, XL + DX / 2, DX, dtype=np.float32)
    y = np.arange(0, YL + DX / 2, DX, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    shape = X.shape
    zc = bed_centre(x)
    wall = WALL * (1 - np.exp(-((Y / 1.75) ** 2.2)))
    f = wall / WALL  # a deep trough
    n_r, n_f = noise(shape, 23, (2, 5), 6, ridged=True), noise(shape, 11, (3, 8), 6)
    n_g = noise(shape, 31, (1.6, 11), 5, ridged=True) * (
        0.55 + 0.45 * noise(shape, 33, (2, 4), 3)
    )  # gullies down the wall, of uneven depth
    n_s = noise(shape, 35, (2.5, 6), 5, ridged=True)  # spurs
    head = 1.2 * np.exp(-X / 0.45) * np.exp(-((Y / 2.4) ** 2))  # the headwall above the glacier
    bed = (
        zc[None, :]
        + wall
        + head
        + f**1.3 * (0.26 * (0.5 + 0.5 * n_r) + 0.15 * n_f)
        + f * np.clip(1.25 - f, 0, None) * (0.22 * n_g + 0.28 * n_s)
        + 0.022 * f * np.clip(1.3 - f, 0, None) * noise(shape, 71, (30, 75), 3)
    ).astype(np.float32)
    h1, h2 = thickness(x, L1, 1.05, 0.35), thickness(x, L2, 0.80, 0.35)

    def surface_of(h):
        """Surface of the ice across the valley: a convex back that falls to a steep shoulder at the margin, so that the glacier stands in its valley as a body."""
        ym0 = 1.75 * (-np.log(1 - np.clip(h, 1e-4, 0.95 * WALL) / WALL)) ** (
            1 / 2.2
        )  # half-width of a level surface of this height
        s0 = np.clip(Y / ym0[None, :], 0, 1.6)
        return zc[None, :] + h[None, :] * (1 - 0.16 * s0**2.5 - 0.05 * sstep((s0 - 0.80) / 0.2))

    und = 0.010 * noise(shape, 81, (10, 25), 3)  # a surface that undulates
    surf1, surf2 = surface_of(h1) + und, surface_of(h2) + und
    ice1, ice2 = (surf1 > bed) & (X < L1), (surf2 > bed) & (X < L2)
    m1, m_a = margin(ice1, y), margin(ice2, y)
    m_b = np.where(
        np.isfinite(m_a),
        np.minimum(m_a + 0.30 * sstep((x - 4.4) / 0.9), np.where(np.isfinite(m1), m1 - 0.10, 0.0)),
        np.nan,
    )  # the second team: the same line up the glacier, a wider debris-covered tongue
    end = float(m_b[np.isfinite(m_a)][-1])
    tail = (x >= L2) & (x <= L2 + 0.9)  # and a front that reaches further
    m_b = np.where(tail, end * np.sqrt(np.clip(1 - ((x - L2) / 0.9) ** 2, 0, 1)), m_b)
    return {
        "x": x,
        "y": y,
        "X": X,
        "Y": Y,
        "zc": zc,
        "bed": bed,
        "surf1": surf1,
        "surf2": surf2,
        "ice1": ice1,
        "ice2": ice2,
        "m1": m1,
        "m_a": m_a,
        "m_b": m_b,
        "t1": noise(shape, 41, (5, 12), 6),
        "t2": noise(shape, 43, (40, 100), 3),
        "n_g": n_g,
    }


def state(b, date):
    """The landscape at one date: height and colour of its surface."""
    x, y, X, Y, zc, bed, t1, t2, n_g = (b[k] for k in ("x", "y", "X", "Y", "zc", "bed", "t1", "t2", "n_g"))
    ice, surf, m, length = (b["ice1"], b["surf1"], b["m1"], L1) if date == 1 else (b["ice2"], b["surf2"], b["m_a"], L2)
    Z = np.where(ice, np.maximum(surf, bed + 0.004), bed).astype(np.float32)
    gy, gx = np.gradient(Z, DX)
    slope = np.hypot(gx, gy)
    strata = np.sin(2 * np.pi * (Z + 0.22 * t1) / 0.17)
    alb = np.array([0.64, 0.64, 0.65], np.float32) * (1 + 0.03 * strata + 0.09 * t2 + 0.06 * t1)[..., None]
    alb = alb * (1 - 0.18 * sstep((slope - 1.2) / 1.5))[..., None]  # cliffs are darker
    rel = Z - zc[None, :]  # height above the valley floor
    snow = sstep((rel - (1.30 + 0.26 * t1 + 0.12 * t2)) / 0.08) * sstep((2.4 - slope) / 0.8)
    snow = np.maximum(
        snow, sstep((rel - 0.95) / 0.2) * sstep((-0.50 - n_g) / 0.2) * sstep((2.8 - slope) / 0.8)
    )  # snow in the gullies
    alb = mix(alb, SNOW, snow)
    if date == 2:  # ground that the glacier has left since the first date: bare and a little paler
        fresh = b["ice1"] & ~ice
        alb[fresh] = mix(alb, np.array([0.78, 0.88, 0.98]), 0.62)[fresh]
    s = np.clip(
        Y / np.where(np.isfinite(m), m, 1.0)[None, :], 0, 3
    )  # share of the way from the centre line to the margin
    firn = sstep((2.9 - X) / 1.7)
    debris = sstep((X - (length - 1.7)) / 1.4) * (0.55 + 0.45 * sstep(0.5 + t2))
    icec = mix(BARE, FIRN, firn) * (1 + 0.03 * np.sin(2 * np.pi * 7 * s + 1.2 * t1) * (1 - firn))[..., None]
    icec = mix(icec, DEBRIS * (1 + 0.10 * t2)[..., None], 0.45 * debris)
    icec = mix(
        icec, np.array([0.50, 0.72, 0.94]), 0.60 * sstep((slope - 0.5) / 0.8)
    )  # steep ice is deeper blue: the front
    alb[ice] = (1.08 * icec)[ice]
    emph = np.where(ice, 1.8, 1.5)  # relief shaded with some emphasis, more on the ice
    nrm = np.dstack([-emph * gx, -emph * gy, np.ones_like(Z)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    diffuse = np.clip(nrm @ LIGHT.astype(np.float32), 0, 1)
    lit = 0.55 * skylight(Z)[..., None] * SKYC + 0.47 * (diffuse * sunlight(Z))[..., None] * SUNC
    rgb = np.clip(mix(alb * lit, np.array([0.87, 0.91, 0.96]), 0.07 * sstep((Y - 2.2) / 1.8)), 0, 1).astype(np.float32)
    return {"x": x, "y": y, "X": X, "Y": Y, "Z": Z, "bed": bed, "rgb": rgb, "ice": ice}


def faces(sc):
    """Colours of the two cut faces of the block: the cut along the centre line (rock and the ice of the second date) and the end of the block."""
    x, y, Z, bed = sc["x"], sc["y"], sc["Z"], sc["bed"]
    dz = DX / 2
    z = np.arange(Z_BASE, float(Z[0].max()) + dz, dz, dtype=np.float32)
    Xw, Zw = np.meshgrid(x, z)
    top, bed0, ice0 = Z[0], bed[0], sc["ice"][0]
    depth = np.clip((np.minimum(bed0, top)[None, :] - Zw) / 1.4, 0, 1)
    nz, fine = noise(Xw.shape, 51, (3, 30), 5), noise(Xw.shape, 53, (40, 220), 2)
    strata = np.sin(
        2 * np.pi * (Zw + 0.07 * np.sin(1.1 * Xw + 0.4) + 0.03 * np.sin(3.9 * Xw + 1.0) + 0.06 * nz) / 0.105
    )
    front = (
        mix(np.array([0.76, 0.75, 0.74]), np.array([0.54, 0.54, 0.55]), depth)
        * (1 + 0.05 * strata + 0.04 * fine)[..., None]
    ).astype(np.float32)
    q = np.clip((top[None, :] - Zw) / np.maximum(top - bed0, 1e-3)[None, :], 0, 1)
    icec = (
        mix(np.array([0.66, 0.82, 0.96]), np.array([0.25, 0.49, 0.80]), q)
        * (1 + 0.10 * np.sin(2 * np.pi * (5 * q + 0.25 * nz)))[..., None]
    )
    inice = ice0[None, :] & (Zw >= bed0[None, :])
    front[inice] = icec[inice]
    front[ice0[None, :] & (np.abs(Zw - bed0[None, :]) < 0.012)] = np.array([0.40, 0.40, 0.41])  # till at the bed
    ze = np.arange(Z_BASE, float(Z[:, -1].max()) + dz, dz, dtype=np.float32)
    Yw, Zw = np.meshgrid(y, ze)
    depth = np.clip((Z[:, -1][None, :] - Zw) / 1.4, 0, 1)
    nz, fine = noise(Yw.shape, 61, (3, 12), 5), noise(Yw.shape, 63, (40, 90), 2)
    strata = np.sin(2 * np.pi * (Zw + 0.06 * np.sin(1.3 * Yw + 1.0) + 0.06 * nz) / 0.105)
    end = (
        0.80
        * mix(np.array([0.76, 0.75, 0.74]), np.array([0.54, 0.54, 0.55]), depth)
        * (1 + 0.05 * strata + 0.04 * fine)[..., None]
    ).astype(np.float32)
    return np.clip(front, 0, 1), np.clip(end, 0, 1), dz


def render(sc):
    """Image of the block: every column of the image is a line across the block; along it the surface is visible where it rises above all that lies in front."""
    Z, rgb = sc["Z"], sc["rgb"]
    front, end, dz = faces(sc)
    ppk = SCALE * DPI / 25.4 * SS  # pixels per km
    ni = int(np.ceil((XL * CP - YL * SP) * ppk / SS)) * SS
    xp = (np.arange(ni) + 0.5) / ppk
    y_front, y_end = xp * SP / CP, (XL - xp * CP) / SP
    y_in, is_front = np.maximum(y_front, y_end), y_front >= y_end
    y_out = np.minimum((YL + xp * SP) / CP, -xp * CP / SP)
    v_lo = XL * SP * SE + Z_BASE * CE - 0.02
    v_hi = float(((sc["X"] * SP + sc["Y"] * CP) * SE + Z * CE).max()) + 0.02
    nv = int(np.ceil((v_hi - v_lo) * ppk / SS)) * SS
    vrow = v_lo + (np.arange(nv) + 0.5) / ppk
    img = np.zeros((nv, ni, 4), np.float32)
    nj = int(1.7 * YL / CP * SE * ppk)
    t = np.linspace(0, 1, nj, dtype=np.float32)[:, None]
    for a in range(0, ni, 400):
        b = min(a + 400, ni)
        yp = y_in[None, a:b] + t * (y_out[a:b] - y_in[a:b])[None, :]
        wx, wy = xp[None, a:b] * CP + yp * SP, -xp[None, a:b] * SP + yp * CP
        cy, cx = wy / DX, wx / DX
        zs = ndimage.map_coordinates(Z, [cy, cx], order=1, mode="nearest")
        cols = np.stack(
            [ndimage.map_coordinates(rgb[..., k], [cy, cx], order=1, mode="nearest") for k in range(3)], axis=-1
        )
        vt = yp * SE + zs * CE
        cm = np.maximum.accumulate(vt, axis=0)
        for i in range(b - a):
            ii = a + i
            if y_out[ii] <= y_in[ii]:
                continue
            c = cm[:, i]
            k0, k1, k2 = np.searchsorted(vrow, [y_in[ii] * SE + Z_BASE * CE, c[0], c[-1]])
            if k1 > k0:  # a cut face of the block
                zi = np.clip(((vrow[k0:k1] - y_in[ii] * SE) / CE - Z_BASE) / dz, 0, None).astype(int)
                if is_front[ii]:
                    img[k0:k1, ii, :3] = front[
                        np.clip(zi, 0, front.shape[0] - 1), min(int(round(xp[ii] / CP / DX)), front.shape[1] - 1)
                    ]
                else:
                    img[k0:k1, ii, :3] = end[
                        np.clip(zi, 0, end.shape[0] - 1),
                        min(int(round((-xp[ii] * SP + y_in[ii] * CP) / DX)), end.shape[1] - 1),
                    ]
                img[k0:k1, ii, 3] = 1
            if k2 > k1:  # the surface
                j = np.clip(np.searchsorted(c, vrow[k1:k2], side="left"), 1, nj - 1)
                lo, hi = c[j - 1], c[j]
                w = np.clip((vrow[k1:k2] - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
                w = np.where(vt[j - 1, i] >= lo - 1e-6, w, 1.0)  # no colour from a place that is hidden
                img[k1:k2, ii, :3] = (1 - w)[:, None] * cols[j - 1, i] + w[:, None] * cols[j, i]
                img[k1:k2, ii, 3] = 1
    a4 = img.reshape(nv // SS, SS, ni // SS, SS, 4)
    alpha = a4[..., 3].mean(axis=(1, 3))
    col = (a4[..., :3] * a4[..., 3:4]).sum(axis=(1, 3)) / np.maximum(a4[..., 3:4].sum(axis=(1, 3)), 1e-6)
    extent = [ORIGIN[0], ORIGIN[0] + SCALE * ni / ppk, ORIGIN[1] + SCALE * v_lo, ORIGIN[1] + SCALE * (v_lo + nv / ppk)]
    seen = alpha > 0.5  # the skyline: the highest place of the block in every column of the image
    cols_seen = np.flatnonzero(seen.any(axis=0))
    top = seen.shape[0] - np.argmax(seen[::-1, cols_seen], axis=0)
    sky = (
        extent[0] + (cols_seen + 0.5) * SS * SCALE / ppk,
        extent[2] + ndimage.gaussian_filter1d(top.astype(float), 1.2) * SS * SCALE / ppk,
    )
    return np.dstack([np.clip(col, 0, 1), alpha]), extent, sky


# ---------------------------------------------------------------- drawing
def halo(lw):
    return [pe.Stroke(linewidth=lw + 0.9, foreground="white", alpha=0.75), pe.Normal()]


def text(ax, px, py, s, size=6.0, ha="left", va="top", weight="normal"):
    ax.text(px, py, s, fontsize=size, ha=ha, va=va, color=INK, fontweight=weight, linespacing=1.18, zorder=60)


def lead(ax, p0, p1):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=LEAD, lw=0.3, zorder=55)


def hatched(ax, pts, colour, rising, zorder, face="white"):
    """A shape filled with hatching at 45 degrees: rising to the right for the volume lost, falling for the area lost."""
    pts = np.asarray(pts, float)
    patch = Polygon(pts, closed=True, fc=face, ec="none", zorder=zorder)
    ax.add_patch(patch)
    x0, x1, y0, y1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
    step = HATCH_MM * np.sqrt(2)
    if rising:
        segs = [[(x0, x0 + c), (x1, x1 + c)] for c in np.arange(y0 - x1, y1 - x0 + step, step)]
    else:
        segs = [[(x0, c - x0), (x1, c - x1)] for c in np.arange(y0 + x0, y1 + x1 + step, step)]
    lines = LineCollection(segs, colors=colour, linewidths=0.75, zorder=zorder + 0.1)
    ax.add_collection(lines)
    lines.set_clip_path(patch)
    return patch


def block(ax, b, date, left, bottom):
    """One of the two blocks: the landscape at one date, with its lower left corner at a place on the page."""
    ORIGIN[0], ORIGIN[1] = left, bottom - SCALE * (XL * SP * SE + Z_BASE * CE)
    sc = state(b, date)
    x, y, Z = sc["x"], sc["y"], sc["Z"]
    img, extent, sky = render(sc)
    ax.imshow(img, extent=extent, origin="lower", interpolation="none", zorder=1)
    ax.plot(*sky, color="#7c8089", lw=0.3, solid_joinstyle="round", zorder=2)
    top0, ice0 = Z[0], sc["ice"][0]
    for px, py, pz in (
        ([0, 0], [0, 0], [Z_BASE, top0[0]]),
        ([0, XL, XL], [0, 0, YL], [Z_BASE, Z_BASE, Z_BASE]),
        ([XL, XL], [0, 0], [Z_BASE, top0[-1]]),
        ([XL, XL], [YL, YL], [Z_BASE, Z[-1, -1]]),
    ):
        ax.plot(*proj(px, py, pz), color=EDGE, lw=0.45, solid_capstyle="round", zorder=4)
    ax.plot(*proj(x, 0, top0), color=EDGE, lw=0.45, zorder=4)
    ax.plot(*proj(XL, y, Z[:, -1]), color=EDGE, lw=0.45, zorder=4)
    marks = {}
    first = {"color": INK, "lw": 1.0, "ls": (0, (3.0, 1.6))}

    def lines(surface, m, style):
        """Surface of a glacier above the cut face and its outline on the ground."""
        k = np.isfinite(m) & (surface > sc["bed"][0] + 0.004)
        ax.plot(*proj(x[k], 0, surface[k]), zorder=7, path_effects=halo(0.8), **style)
        ok = np.isfinite(m)
        xs, ys = np.r_[x[ok][0], x[ok], x[ok][-1]], np.r_[0.0, m[ok], 0.0]
        zs = ndimage.map_coordinates(Z, [ys / DX, xs / DX], order=1, mode="nearest") + 0.012
        ax.plot(*proj(xs, ys, zs), zorder=7, path_effects=halo(0.8), **style)
        return xs, ys, zs

    ax.plot(*proj(x[ice0], 0, top0[ice0]), color="#123f7a", lw=0.9, zorder=6)  # the rim of the cut face
    if (
        date == 2
    ):  # the glacier of the first date, kept as a pale ghost inside dashed lines: its ice above the cut face and its outline on the ground
        s1 = b["surf1"][0]
        k = b["ice1"][0] & (s1 > top0 + 0.004)
        ax.add_patch(
            Polygon(
                np.r_[np.column_stack(proj(x[k], 0, s1[k])), np.column_stack(proj(x[k], 0, top0[k]))[::-1]],
                closed=True,
                fc="#8fbdea",
                ec="none",
                alpha=0.65,
                zorder=5,
            )
        )
        xs, ys, zs = lines(s1, b["m1"], first)
        i = int(np.argmin(np.abs(xs - 6.9)))
        marks["outline"] = tuple(float(v) for v in np.ravel(proj(xs[i], ys[i], zs[i])))
    i = int(np.argmin(np.abs(x - 2.3)))
    marks["cut"] = tuple(float(v) for v in np.ravel(proj(x[i], 0, 0.5 * (top0[i] + sc["bed"][0][i]))))
    marks["top"] = float(sky[1].max())
    return marks


def side_view(ax, b, x0, y0, sx, sz, zmin):
    """The cut along the centre line as a flat picture: bed, the ice of the second date, and above it the ice lost since the first date."""
    x, bed0 = b["x"], b["bed"][0]
    P = lambda u, w: np.column_stack([x0 + sx * np.asarray(u, float), y0 + sz * (np.asarray(w, float) - zmin)])  # noqa: E731
    top1 = np.where(b["ice1"][0], np.maximum(b["surf1"][0], bed0), bed0)
    top2 = np.where(b["ice2"][0], np.maximum(b["surf2"][0], bed0), bed0)
    ax.add_patch(
        Polygon(np.r_[P(x, bed0), P(x[::-1], np.full(len(x), zmin))], closed=True, fc=ROCK_FILL, ec="none", zorder=2)
    )
    k = b["ice2"][0]
    ax.add_patch(
        Polygon(np.r_[P(x[k], top2[k]), P(x[k][::-1], bed0[k][::-1])], closed=True, fc=ICE_FILL, ec="none", zorder=3)
    )
    k = top1 > top2 + 0.004
    hatched(ax, np.r_[P(x[k], top1[k]), P(x[k][::-1], top2[k][::-1])], VERM, True, 3)
    ax.plot(*P(x, bed0).T, color=EDGE, lw=0.5, zorder=4)
    k2 = b["ice2"][0]
    ax.plot(*P(x[k2], top2[k2]).T, color=INK, lw=0.9, zorder=6)
    ax.plot(*P(x[k], top1[k]).T, color=INK, lw=0.9, ls=(0, (3.0, 1.6)), zorder=6)
    return P, top1, top2


def map_view(ax, b, x0, yc, sx, sy):
    """The glacier seen from above: the outline of the first date, the outline of the second date as two teams draw it, and the ground lost between the dates as the first team maps it."""
    x = b["x"]

    def rounded(m, length, reach=0.55):
        """A front that is rounded in plan."""
        return np.where(x > length - reach, m * np.sqrt(np.clip(1 - ((x - (length - reach)) / reach) ** 2, 0, 1)), m)

    m1, m_a, m_b = rounded(b["m1"], L1), rounded(b["m_a"], L2), b["m_b"]

    def shape(m, x_from=0.0):
        ok = np.isfinite(m) & (m > 0) & (x >= x_from)
        u, w = np.r_[x[ok], x[ok][-1]], np.r_[m[ok], 0.0]
        if x_from == 0.0:
            u, w = np.r_[x[ok][0], u], np.r_[0.0, w]
        return np.column_stack([x0 + sx * np.r_[u, u[::-1]], yc + sy * np.r_[w, -w[::-1]]])

    hatched(ax, shape(m1), TEAL, False, 2)
    ax.add_patch(Polygon(shape(m_a), closed=True, fc=ICE_FILL, ec="none", zorder=4))
    ax.plot(*np.r_[shape(m1), shape(m1)[:1]].T, color=INK, lw=0.9, ls=(0, (3.0, 1.6)), zorder=6)
    ax.plot(*np.r_[shape(m_a), shape(m_a)[:1]].T, color=INK, lw=1.0, zorder=7)
    ax.plot(*shape(m_b, 4.45).T, color="white", lw=2.6, zorder=7.5)
    ax.plot(*shape(m_b, 4.45).T, color=PURPLE, lw=1.6, ls=(0, (0.4, 1.7)), dash_capstyle="round", zorder=8)
    return lambda m, xa, sign=1: (
        x0 + sx * xa,
        yc + sign * sy * float(np.interp(xa, x[np.isfinite(m)], m[np.isfinite(m)])),
    ), (m1, m_a, m_b)


def swatch(ax, px, py, colour, rising):
    pts = [(px, py), (px + 6.0, py), (px + 6.0, py + 3.0), (px, py + 3.0)]
    hatched(ax, pts, colour, rising, 58)
    ax.add_patch(Polygon(pts, closed=True, fc="none", ec=INK, lw=0.4, zorder=59))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(FIG_W * MM, (FIG_H - BOTTOM) * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(BOTTOM, FIG_H)
    ax.set_axis_off()
    b = base()
    letter = lambda px, py, s: text(ax, px, py, s, size=8, weight="bold")  # noqa: E731

    def dot(pt):
        ax.plot([pt[0]], [pt[1]], marker="o", ms=1.5, mfc=LEAD, mec="none", zorder=56)

    def arrow(p0, p1, lw=0.8, scale=5.5, style="-|>"):
        ax.add_patch(
            FancyArrowPatch(
                p0, p1, arrowstyle=style, mutation_scale=scale, lw=lw, color=INK, shrinkA=0, shrinkB=0, zorder=50
            )
        )

    # the figure carries names only; what they mean stands in the legend
    # a, b: the glacier at the two dates, one above the other
    letter(3.0, 98.8, "a")
    text(ax, 7.5, 98.5, "First date", size=7)
    ma = block(ax, b, 1, 3.0, 64.5)
    text(ax, 3.0, 66.6, "cut face")
    lead(ax, (11.6, 66.4), ma["cut"])
    dot(ma["cut"])
    letter(3.0, 58.6, "b")
    text(ax, 7.5, 58.3, "Second date", size=7)
    mb = block(ax, b, 2, 3.0, 24.0)

    # c: the volume lost, in a side view of the cut face
    x0, sx = 63.0, 5.75
    letter(62.0, 98.8, "c")
    text(ax, 66.5, 98.5, "Volume lost", size=7)
    swatch(ax, 82.6, 95.5, VERM, True)
    P, top1, top2 = side_view(ax, b, x0, 68.0, sx, 8.6, 0.98)
    x = b["x"]
    i, j = int(np.argmin(np.abs(x - 2.2))), int(np.argmin(np.abs(x - 5.2)))
    p1, p2 = tuple(P(x[i], top1[i])[0]), tuple(P(x[j], top2[j])[0])
    text(ax, p1[0] + 2.0, p1[1] + 6.2, "first date")
    lead(ax, (p1[0] + 1.6, p1[1] + 5.1), p1)
    dot(p1)
    text(ax, p2[0] + 1.6, p2[1] + 9.0, "second date")
    lead(ax, (p2[0] + 1.2, p2[1] + 7.9), p2)
    dot(p2)
    text(ax, 64.5, 71.4, "bed")

    # d: the area lost, seen from above, on the same scale along the glacier
    letter(62.0, 58.6, "d")
    text(ax, 66.5, 58.3, "Area lost", size=7)
    swatch(ax, 79.6, 55.3, TEAL, False)
    yc, sy = 38.5, 0.74 * sx
    at, (m1p, map_, mbp) = map_view(ax, b, x0, yc, sx, sy)
    here = lambda m, xa, sign=1: (
        x0 + sx * xa,
        yc + sign * sy * float(np.interp(xa, x[np.isfinite(m)], m[np.isfinite(m)])),
    )  # noqa: E731
    pf, pb = here(m1p, 6.3), here(mbp, 6.62, -1)
    text(ax, pf[0] - 13.0, pf[1] + 5.2, "first date")
    lead(ax, (pf[0] - 2.4, pf[1] + 4.1), pf)
    dot(pf)
    ax.text(x0 + sx * 5.1, yc, "team A", fontsize=6, ha="right", va="center", color=INK, zorder=60)
    text(ax, pb[0] + 2.0, pb[1] - 3.4, "team B")
    lead(ax, (pb[0] + 1.8, pb[1] - 4.2), pb)
    dot(pb)

    # e: the comparison: three area losses on one axis, and the two gaps between them
    letter(122.0, 98.8, "e")
    text(ax, 126.5, 98.5, "Comparison", size=7)
    bx, li, la, lb = (
        124.0,
        22.5,
        26.0,
        17.0,
    )  # the implied loss lies a little below the loss that team A maps, and team B maps less: the order of the results

    def bar(by, length, name, edge=INK, style="-"):
        pts = [(bx, by), (bx + length, by), (bx + length, by + 3.4), (bx, by + 3.4)]
        hatched(ax, pts, TEAL, False, 3)
        ax.add_patch(
            Polygon(
                pts,
                closed=True,
                fc="none",
                ec=edge,
                lw=0.6 if style == "-" else 1.4,
                ls=style,
                capstyle="round" if edge == PURPLE else "butt",
                zorder=5,
            )
        )
        text(ax, bx + 0.6, by + 6.1, name)

    bar(66.0, li, "implied", VERM, (0, (4.0, 0.01)))
    bar(57.6, la, "team A")
    bar(49.2, lb, "team B", PURPLE, (0, (0.4, 1.7)))
    ax.plot([bx, bx], [48.4, 70.2], color=INK, lw=0.8, zorder=6)
    arrow((bx, 46.2), (bx + 27.5, 46.2), lw=0.6, scale=5)
    text(ax, bx + 28.5, 46.2, "area lost", va="center")
    # the two gaps, each measured from the end of the bar of team A: up to the implied loss, down to the loss that team B maps
    for (xa, xb, ya, y0, y1), name in (
        ((bx + li, bx + la, 67.7, 61.0, 69.4), "departure"),
        ((bx + lb, bx + la, 50.9, 57.6, 49.2), "mapping reproducibility"),
    ):
        ax.plot([xb, xb], [y0, y1], color=INK, lw=0.5, zorder=6)
        arrow((xa, ya), (xb, ya), lw=0.9, scale=5, style="<|-|>")
        text(ax, xb + 1.4, ya, name, va="center")
    ax.add_patch(
        FancyArrowPatch(
            (115.6, 75.0),
            (123.4, 68.2),
            arrowstyle="-|>",
            mutation_scale=7,
            lw=1.3,
            color=VERM,
            shrinkA=0,
            shrinkB=0,
            zorder=50,
        )
    )
    text(ax, 117.6, 77.4, "scaling")
    for ya in (59.0, 51.2):
        ax.add_patch(
            FancyArrowPatch(
                (115.6, 41.5),
                (123.4, ya),
                arrowstyle="-|>",
                mutation_scale=7,
                lw=1.3,
                color=TEAL,
                shrinkA=0,
                shrinkB=0,
                zorder=50,
            )
        )
    if DRAFT:
        print("top of the blocks (mm):", round(ma["top"], 1), round(mb["top"], 1))
        fig.savefig(OUT / "fig1_concept_draft.png", dpi=220)
    else:
        fig.savefig(OUT / "fig1_concept.pdf", dpi=600)
        fig.savefig(OUT / "fig1_concept_preview.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
