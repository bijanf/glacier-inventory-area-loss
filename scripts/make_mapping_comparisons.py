"""Table of the differences between two mappings of the same glaciers.

Two kinds of comparison, never pooled:
  replicate     two inventories of two teams for nearly the same year on shared units; value: offset in ice area
  shared_pairs  two pairs of one team each on the glaciers they share; value: difference of their mapped rates
The values through pairs of two teams restate replicates; they are kept as rows of kind two_team_check and enter no
summary. The columns named *_one_rate hold the value computed with one mapped rate per region and the implied rate for
the years.

Usage:  python make_mapping_comparisons.py        (writes evidence/final/mapping_comparisons.csv)
"""

import numpy as np
import pandas as pd

import validate_area_from_volume as v
from paths import WORK

R = WORK
E = R / "evidence"
SERIES = R / "data_external/hugonnet_pergla_series"
T_CONV, SAME_YEARS = 15.0, 2 / 3  # span of the conversion; least overlap share of two pairs that cover the same years
samples = pd.read_csv(E / "final/samples.csv").set_index("sample")


# ---------------------------------------------------------------- replicates
def frame(t, e):
    return t.rename(columns={f"{e}_clip": "clip", f"{e}_extra": "extra", f"{e}_year": "year"})[
        ["uid", "clip", "extra", "year", "unit_km2"]
    ]


def cal(f, e):
    return frame(pd.read_csv(E / "calibration" / f, low_memory=False), e)


def rep(f):
    t = pd.read_csv(E / "replicate_mapping" / f, low_memory=False)
    return frame(t, "e1"), frame(t, "e2")


def replicate(x, y, near=None, min_km2=0.0):
    """Ratio of the ice of Y to the ice of X on the units that hold ice in both, the years between them, units, ice of X."""
    m = x.merge(y, on="uid", suffixes=("_x", "_y"))
    m = m[(m.clip_x + m.extra_x > 0) & (m.clip_y + m.extra_y > 0) & (m.unit_km2_x >= min_km2)]
    if near is not None:
        m = m[(m.year_x - near).abs() <= 5]
    yx = (m.year_x * m.clip_x).sum() / m.clip_x[m.year_x.notna()].sum()
    yy = (m.year_y * m.clip_y).sum() / m.clip_y[m.year_y.notna()].sum()
    return {
        "ratio_a": (m.clip_y + m.extra_y).sum() / (m.clip_x + m.extra_x).sum(),
        "ratio_c": m.clip_y.sum() / m.clip_x.sum(),
        "year_x": yx,
        "year_y": yy,
        "units": len(m),
        "ice_km2": float(m.clip_x.sum()),
    }


# id: region, label, sample it belongs to, tables, implied rate of the earlier form, mapped rate x 100 of the earlier conversion, in the reference, reason
REPL = {
    "R1": (
        "Alps",
        "Alps, second date (2014 and 2015)",
        "European Alps",
        lambda: (cal("alps_818_820.csv", "e2"), cal("alps_818_710.csv", "e2")),
        -1.41,
        1.55,
        1,
        "",
    ),
    "R2": (
        "Alps",
        "Alps, first date (2000 and 2003)",
        "European Alps",
        lambda: rep("R2_alps_first.csv"),
        -1.41,
        1.55,
        1,
        "",
    ),
    "R3": (
        "Caucasus",
        "Greater Caucasus, second date (2018 and 2020)",
        "Greater Caucasus",
        lambda: (cal("caucasus_762_782.csv", "e2"), cal("caucasus_762_774.csv", "e2")),
        -0.99,
        0.96,
        1,
        "",
    ),
    "R4": (
        "Scandinavia",
        "Northern Norway, second date (2018 and 2019)",
        "Scandinavia",
        lambda: rep("R4_nnorway_second.csv"),
        None,
        0.92,
        1,
        "",
    ),
    "R5": (
        "Alaska",
        "Kenai Peninsula, first date (2006)",
        "Kenai Peninsula",
        lambda: (cal("kenai_809_799.csv", "e1"), cal("kenai_620_799.csv", "e1")),
        -1.06,
        0.73,
        1,
        "",
    ),
    "R6": (
        "New Zealand",
        "New Zealand, second date (2016 and 2019)",
        "New Zealand, one group",
        lambda: rep("R6_nz_second.csv"),
        -1.0,
        0.65,
        0,
        "its sample was set aside by the rule on replicate offsets",
    ),
    "R7": (
        "Kamchatka",
        "Kamchatka, first date (2000 and 2003)",
        "Kamchatka",
        lambda: rep("R7_kamchatka_first.csv"),
        -1.07,
        1.08,
        0,
        "its sample was set aside by the rule on copies; one third of the polygons of the two inventories are identical",
    ),
    "R8": (
        "Tropical Andes",
        "Peru and Bolivia, first date (1998 and 2000)",
        "Peru and Bolivia",
        lambda: rep("R8_peru_first.csv"),
        -0.84,
        1.8,
        0,
        "its sample was set aside by the rule on replicate offsets",
    ),
    "R9": (
        "Tibetan Plateau",
        "Western China and Three-River Headwaters (2017 to 2019)",
        "Three-River Headwaters",
        lambda: rep("R9_wchina_trh.csv"),
        None,
        None,
        0,
        "its samples were set aside by the rule on replicate offsets",
    ),
    "R10": (
        "Tibetan Plateau",
        "Western China and Qaidam Basin (2017 to 2018)",
        "Qaidam Basin",
        lambda: rep("R10_wchina_qaidam.csv"),
        None,
        None,
        0,
        "its samples were set aside by the rule on replicate offsets",
    ),
    "R11": (
        "Tibetan Plateau",
        "Western China and Qilian basins (2017 to 2020)",
        "Qilian basins",
        lambda: rep("R11_wchina_qilian.csv"),
        None,
        None,
        0,
        "its samples were set aside by the rule on replicate offsets",
    ),
    "R13": (
        "Southern Andes",
        "Southern Andes, first date (2000 to 2003)",
        "Southern Andes",
        lambda: rep("R13_patagonia_764_592.csv"),
        -0.79,
        1.10,
        1,
        "second inventory equals the units: assigned measure alone",
    ),
}
rows = []
for i, (region, label, sample, tables, impl4, rate4, ref, reason) in REPL.items():
    try:
        x, y = tables()
    except FileNotFoundError as err:
        print(f"{i}: table missing ({err.filename}); row left out")
        continue
    r = replicate(x, y, near=2000.5 if i == "R13" else None)
    big = replicate(
        x, y, near=2000.5 if i == "R13" else None, min_km2=1.0
    )  # units of 1 km2 or more, for the comparison with the spread between analysts by glacier size
    dy = r["year_y"] - r["year_x"]
    row = {
        "id": i,
        "kind": "replicate",
        "region": region,
        "label": label,
        "sample": sample,
        "reference": ref,
        "independent": int(i != "R7"),
        "reason": reason,
        "units": r["units"],
        "ice_km2": round(r["ice_km2"]),
        "year_x": round(r["year_x"], 1),
        "year_y": round(r["year_y"], 1),
    }
    for m, col in (("a", "a_none"), ("c", "c_none")):
        if i == "R13" and m == "c":
            continue
        mapped, implied = samples.loc[sample, f"{col}_mapped"], samples.loc[sample, f"{col}_implied"]
        off = r[f"ratio_{m}"] / (1 + mapped / 100 * dy)  # years allowed for with the mapped rate of the sample
        d = abs(mapped) * T_CONV / 100  # mapped change of the sample over 15 years, same measure
        row.update(
            {
                f"offset_{m}": off,
                f"offset_{m}_no_allowance": r[f"ratio_{m}"],
                f"offset_{m}_implied_rate": r[f"ratio_{m}"]
                / (1 + (impl4 if impl4 is not None else implied) / 100 * dy),
                f"pct_{m}": 100 * abs(off - 1),
                f"change_15yr_{m}": d,
                f"D_{m}": float(np.log(1 + abs(off - 1) / d)),
            }
        )
        row.update(
            {
                f"pct_{m}_large": 100
                * abs(big[f"ratio_{m}"] / (1 + mapped / 100 * (big["year_y"] - big["year_x"])) - 1),
                "units_large": big["units"],
            }
        )
        if (
            impl4 is not None and rate4 is not None
        ):  # the earlier form: implied rate for the years, one mapped rate per region
            off4 = r[f"ratio_{m}"] / (1 + impl4 / 100 * dy)
            row[f"D_{m}_one_rate"] = float(np.log(1 + abs(off4 - 1) / (rate4 / 100 * T_CONV)))
    rows.append(row)


# ---------------------------------------------------------------- two pairs of one team each on shared glaciers
def load(paths, source=None):
    d = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    if source is not None:
        d = d[d.source.isin(source)]
    return v.attach_matched(d, SERIES)


A = E / "polygon_pairs_added"
MAIN = E / "polygon_pairs/polygon_pairs.csv"
SETS = {
    "Western China": lambda: load([A / f"wchina_r{r}.csv" for r in (13, 14, 15)]),
    "Qilian basins": lambda: load([A / "hma_r13.csv"], ["Qilian basins"]),
    "Three-River Headwaters": lambda: load([A / "hma2_r13.csv"], ["Three-River Headwaters"]),
    "Qaidam Basin": lambda: load([A / "hma2_r13.csv"], ["Qaidam Basin"]),
    "Greater Caucasus": lambda: load([MAIN], ["Greater Caucasus"]),
    "Caucasus, Russian centre": lambda: load([E / "t1b/caucasus_ru_units.csv"]),
    "Alps, first group": lambda: load([E / "t1b/alps1_units.csv"]),
    "Alps, second group": lambda: load([A / "added_r11.csv"]),
    "Austria": lambda: load([E / "t1b/austria_units.csv"]),
    "Norway": lambda: load([E / "t1b/norway_units.csv"]),
    "Northern Norway": lambda: load([E / "t1b/nnorway_units.csv"]),
    "Ladakh Range": lambda: load([MAIN], ["Ladakh Range"]),
    "Ladakh region": lambda: load([A / "hma_r13.csv", A / "hma_r14.csv"], ["Ladakh region (2009 to 2019)"]),
}
# id: region, label, the two pairs, in the reference, reason, index in the list of comparisons
SHARED = {
    "S1a": (
        "Tibetan Plateau",
        "Western China and Qilian basins",
        "Western China",
        "Qilian basins",
        0,
        "a sample of the comparison was set aside by the rule on replicate offsets",
        0,
    ),
    "S1b": (
        "Tibetan Plateau",
        "Western China and Three-River Headwaters",
        "Western China",
        "Three-River Headwaters",
        0,
        "a sample of the comparison was set aside by the rule on replicate offsets",
        1,
    ),
    "S1c": (
        "Tibetan Plateau",
        "Western China and Qaidam Basin",
        "Western China",
        "Qaidam Basin",
        0,
        "a sample of the comparison was set aside by the rule on replicate offsets",
        2,
    ),
    "S2": (
        "Caucasus",
        "Greater Caucasus and the Russian-centre pair",
        "Greater Caucasus",
        "Caucasus, Russian centre",
        1,
        "",
        3,
    ),
    "S3": ("Alps", "Alps, first group, and Austria", "Alps, first group", "Austria", 1, "", 4),
    "S4": ("Scandinavia", "Norway and northern Norway", "Norway", "Northern Norway", 1, "", 5),
    "S5": (
        "Ladakh",
        "Ladakh Range and Ladakh region",
        "Ladakh Range",
        "Ladakh region",
        0,
        "a pair of the comparison was set aside by the rule on copies",
        6,
    ),
    "S6": ("Alps", "Alps, first and second group", "Alps, first group", "Alps, second group", 1, "", 7),
}
ids = lambda d: set(";".join(d.product_ids.fillna("").astype(str)).split(";")) - {""}
cache = {}


def on(d, shared, area):
    q = v.prepare(d, rate="matched", fill=(0.0, 1e9), area=area)
    q = q[q.product_ids.fillna("").astype(str).map(lambda s: any(k in shared for k in s.split(";")))]
    if len(q) < 30:
        return None
    m, i = v.rates(q)
    return {
        "n": len(q),
        "ice": float(q.A1.sum()),
        "y1": float(np.average(q.y1, weights=q.A1)),
        "y2": float(np.average(q.y2, weights=q.A1)),
        "mapped": m,
        "implied": i,
    }


for i, (region, label, a, b, ref, reason, k) in SHARED.items():
    for name in (a, b):
        if name not in cache:
            cache[name] = SETS[name]()
    shared = ids(cache[a]) & ids(cache[b])
    row = {
        "id": i,
        "kind": "shared_pairs",
        "region": region,
        "label": label,
        "reference": ref,
        "independent": 1,
        "reason": reason,
        "units": len(shared),
    }
    for m, area in (("a", "assigned"), ("c", "clipped")):
        ra, rb = on(cache[a], shared, area), on(cache[b], shared, area)
        if ra is None or rb is None:
            continue
        direct = abs(np.log(ra["mapped"] / rb["mapped"])) if ra["mapped"] * rb["mapped"] > 0 else np.nan
        control = abs(np.log((ra["implied"] / ra["mapped"]) / (rb["implied"] / rb["mapped"])))
        if m == "a":  # dates and overlap on the shared units
            share = max(0.0, min(ra["y2"], rb["y2"]) - max(ra["y1"], rb["y1"])) / (
                max(ra["y2"], rb["y2"]) - min(ra["y1"], rb["y1"])
            )
            row.update(
                {
                    "years_first_pair": f"{ra['y1']:.1f} to {ra['y2']:.1f}",
                    "years_second_pair": f"{rb['y1']:.1f} to {rb['y2']:.1f}",
                    "overlap_share": round(share, 3),
                    "same_years": int(share >= SAME_YEARS),
                    "common_years": max(0.0, min(ra["y2"], rb["y2"]) - max(ra["y1"], rb["y1"])),
                    "ice_km2": round(ra["ice"]),
                }
            )
        row.update(
            {
                f"mapped_first_{m}": ra["mapped"],
                f"mapped_second_{m}": rb["mapped"],
                f"implied_first_{m}": ra["implied"],
                f"implied_second_{m}": rb["implied"],
                f"D_direct_{m}": direct,
                f"D_control_{m}": control,
                f"D_{m}": direct if row["same_years"] else control,
                f"D_{m}_one_rate": control,
                # in units of ice area: difference of the changes that the two pairs map over their common years, per cent of the ice
                f"pct_{m}": abs(ra["mapped"] - rb["mapped"]) * row["common_years"] if row["same_years"] else np.nan,
            }
        )
    if (
        ref and not row["same_years"]
    ):  # a comparison with the control depends on the volume change and stays outside the reference
        row.update(
            {"reference": 0, "reason": "the two pairs cover different years: value with the control for the period"}
        )
    rows.append(row)


# ---------------------------------------------------------------- the values through pairs of two teams, as a check of the conversion
def rate(t, measure):
    t = t[(t.e1_clip + t.e1_extra > 0) & t.e2_foot]
    a1 = t.e1_clip + (t.e1_extra if measure == "a" else 0)
    a2 = t.e2_clip + (t.e2_extra if measure == "a" else 0)
    y2 = t.e2_year.fillna(t.e2_year.median())
    span = float(((y2 - t.e1_year) * a1).sum() / a1[(y2 - t.e1_year).notna()].sum())
    return 100 * (a2.sum() / a1.sum() - 1) / span


TWO = {
    "C1": (
        "Caucasus",
        "Greater Caucasus: second inventory of another team",
        "caucasus_762_774.csv",
        "caucasus_762_782.csv",
        "R3",
    ),
    "C2": (
        "Alaska",
        "Kenai Peninsula: first inventory of another team",
        "kenai_809_799.csv",
        "kenai_620_799.csv",
        "R5",
    ),
    "C3": (
        "Alps",
        "Alps: first inventory of group one with the second of group two",
        "alps_818_820.csv",
        "alps_818_710.csv",
        "R1",
    ),
    "C4": (
        "Alps",
        "Alps: first inventory of group two with the second of group one",
        "alps_731_710.csv",
        "alps_731_820.csv",
        "R1",
    ),
}
for i, (region, label, fa, fb, restates) in TWO.items():
    ta, tb = (
        pd.read_csv(E / "calibration" / fa, low_memory=False),
        pd.read_csv(E / "calibration" / fb, low_memory=False),
    )
    common = set(ta[(ta.e1_clip + ta.e1_extra > 0) & ta.e2_foot].uid) & set(
        tb[(tb.e1_clip + tb.e1_extra > 0) & tb.e2_foot].uid
    )
    xa, xb = ta[ta.uid.isin(common)], tb[tb.uid.isin(common)]
    row = {
        "id": i,
        "kind": "two_team_check",
        "region": region,
        "label": label,
        "reference": 0,
        "independent": 0,
        "reason": f"restates the replicate {restates}",
        "units": len(common),
        "restates": restates,
    }
    for m in ("a", "c"):
        ratio = rate(xb, m) / rate(xa, m)
        row[f"D_{m}"] = row[f"D_{m}_one_rate"] = abs(np.log(ratio))
    rows.append(row)

t = pd.DataFrame(rows)
t.to_csv(E / "final/mapping_comparisons.csv", index=False)

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
r = t[t.kind == "replicate"]
print("\nreplicates (offset in ice area, per cent; value of equation 14 and in the earlier form)")
print(
    r[
        [
            "id",
            "region",
            "reference",
            "units",
            "year_x",
            "year_y",
            "offset_a",
            "offset_c",
            "offset_a_implied_rate",
            "offset_c_implied_rate",
            "pct_a",
            "pct_c",
            "D_a",
            "D_c",
            "D_a_one_rate",
            "D_c_one_rate",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
s = t[t.kind == "shared_pairs"]
print("\ntwo pairs of one team each on shared glaciers")
print(
    s[
        [
            "id",
            "region",
            "reference",
            "units",
            "years_first_pair",
            "years_second_pair",
            "overlap_share",
            "same_years",
            "mapped_first_a",
            "mapped_second_a",
            "D_direct_a",
            "D_control_a",
            "D_direct_c",
            "D_control_c",
            "D_a",
            "D_c",
            "pct_a",
            "pct_c",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
c = t[t.kind == "two_team_check"].merge(
    r[["id", "D_a", "D_c"]].rename(columns={"id": "restates", "D_a": "D_a_replicate", "D_c": "D_c_replicate"}),
    on="restates",
)
print("\nvalues through pairs of two teams against the converted offset of the replicate they restate")
print(c[["id", "restates", "units", "D_a", "D_a_replicate", "D_c", "D_c_replicate"]].round(3).to_string(index=False))
