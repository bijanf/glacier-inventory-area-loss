"""Calibration of two-team pairs: the same glacier units measured with a same-team pair and with a two-team pair.

Usage:  python calibrate_two_team.py GROUP     (alps, caucasus or kenai)
"""

import sys

import pandas as pd

import build_polygon_pair_dataset as b
from overlay_outline_epochs import read_units
from paths import HUGONNET, WORK

R = WORK
POLY, INV, GEO = R / "data_external/polygons/glims", R / "data_external/polygons/rgi62", HUGONNET
OUT = WORK / "evidence" / "calibration"
GROUPS = {
    "alps": (
        11,
        [
            ("818", "820", "same team (Erlangen 2000 to 2014)"),
            ("818", "710", "two teams (Erlangen 2000 to Zurich 2015)"),
            ("731", "710", "same team (Zurich 2003 to 2015)"),
            ("731", "820", "two teams (Zurich 2003 to Erlangen 2014)"),
        ],
    ),
    "caucasus": (
        12,
        [("762", "774", "same team (2000 to 2020)"), ("762", "782", "two teams (2000 to 2018, Russian centre)")],
    ),
    "kenai": (
        1,
        [("809", "799", "same team (2005 to 2016)"), ("620", "799", "two teams (Zurich 2006 to 2009, to 2016)")],
    ),
}
region, specs = GROUPS[sys.argv[1]]
geo = b.geodetic_table(GEO)
units = b.product_units(region, POLY, INV, geo)
attr = (
    read_units(INV / "12_rgi62_CaucasusMiddleEast" / "12_rgi62_CaucasusMiddleEast.shp", "RGIId")
    if region == 12
    else None
)
tabs = {}
for first, second, label in specs:
    pair = pd.Series({"region": str(region), "source": label, "first": first, "second": second, "earlier": ""})
    t, info = b.one_pair(pair, units, POLY, attr)
    t.drop(columns=[c for c in t.columns if c == "geometry"], errors="ignore").to_csv(
        OUT / f"{sys.argv[1]}_{first}_{second}.csv", index=False
    )
    tabs[(first, second)] = (t, label, info["unit_system"])
    print(f"{first} to {second}: {label}; unit system {info['unit_system']}; units {len(t)}", flush=True)


def rate(t, measure, only_with_ice=False):
    t = t[(t.e1_clip + t.e1_extra > 0) & t.e2_foot]
    if only_with_ice:
        t = t[(t.e2_clip + t.e2_extra) > 0]
    a1 = t.e1_clip + (t.e1_extra if measure == "assigned" else 0)
    a2 = t.e2_clip + (t.e2_extra if measure == "assigned" else 0)
    y2 = t.e2_year.fillna(t.e2_year.median())
    span = float(((y2 - t.e1_year) * a1).sum() / a1[(y2 - t.e1_year).notna()].sum())
    return 100 * (a2.sum() / a1.sum() - 1) / span, span, len(t), a1.sum()


print("\nrates in % per year of the first-epoch ice (all units inside both footprints):")
for key, (t, label, us) in tabs.items():
    c, span, n, a = rate(t, "clipped")
    s, _, _, _ = rate(t, "assigned")
    ci, _, _, _ = rate(t, "clipped", True)
    si, _, _, _ = rate(t, "assigned", True)
    print(
        f"  {key[0]} to {key[1]} | {label:45s} | units {n:5d} | ice {a:8.1f} km2 | span {span:5.1f} yr | clipped {c:6.3f} | assigned {s:6.3f} | units with ice at the second date: clipped {ci:6.3f}, assigned {si:6.3f}"
    )
print(
    "\non the units common to a same-team and a two-team pair with the same first inventory or the same second inventory:"
)
keys = list(tabs)
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        (ta, la, ua), (tb, lb, ub) = tabs[keys[i]], tabs[keys[j]]
        if ua != ub or not (keys[i][0] == keys[j][0] or keys[i][1] == keys[j][1]):
            continue
        ok_a = ta[(ta.e1_clip + ta.e1_extra > 0) & ta.e2_foot]
        ok_b = tb[(tb.e1_clip + tb.e1_extra > 0) & tb.e2_foot]
        common = set(ok_a.uid) & set(ok_b.uid)
        xa, xb = ta[ta.uid.isin(common)], tb[tb.uid.isin(common)]
        for m in ("clipped", "assigned"):
            ra, sa, n, _ = rate(xa, m)
            rb, sb, _, _ = rate(xb, m)
            print(
                f"  {keys[i][0]} to {keys[i][1]} against {keys[j][0]} to {keys[j][1]} | common units {n} | {m:8s}: {ra:6.3f} ({sa:.1f} yr) against {rb:6.3f} ({sb:.1f} yr) | ratio of the second to the first {rb / ra:5.2f}"
            )
