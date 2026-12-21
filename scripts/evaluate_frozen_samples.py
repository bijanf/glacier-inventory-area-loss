"""Evaluation of the frozen list of inventory pairs.

For every sample (a pair of inventories of one team on fixed glacier units) the
mapped rate of area change is compared with the rate that volume and area
scaling implies from the geodetic volume change of the same units and years
(validate_area_from_volume). The script gives, for each sample, the ratio of
implied to mapped rate under four variants (assigned or clipped ice area, with
or without the screen on first-epoch ice against the area of the geodetic
product), its sampling and total interval, and three predictions that carry no
information on the volume change of the sample. The error of the relation over
a set of samples (absolute log of the ratio) is then set beside the differences
between two mappings of the same glaciers (table MAPPING_CSV), which come in
two kinds that are never pooled: replicate inventories of two teams for nearly
the same year, and two pairs of one team each on the glaciers they share. For
each kind the script reads the criterion (median and upper quartile of the
error no larger than those of the differences), gives bootstrap intervals of
the two differences, and repeats the comparison in units of ice area, where a
replicate needs no conversion.

Sets of samples: "strict" (the overlay reproduces the totals that the authors
of the pair published), "wide" (all pairs of one team that no rule takes out),
"all" (every sample measured, as a statement without rules).

Usage:  python evaluate_frozen_samples.py EVIDENCE_DIR SERIES_DIR REGIONAL_DIR MAPPING_CSV OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import validate_area_from_volume as v

VARIANTS = (
    ("a_screen", "assigned", True),
    ("a_none", "assigned", False),
    ("c_screen", "clipped", True),
    ("c_none", "clipped", False),
)
SCREEN, BAND, MIN_UNITS = (0.7, 1.4), 0.30, 30
DRAWS, SEED = 10000, 20261116


def sample_list(ev: Path, series: Path) -> list[dict]:
    """Samples in the order of the tables: label, table, status and reason."""

    def rd(*names):
        return v.attach_matched(
            pd.concat([pd.read_csv(ev / n, low_memory=False) for n in names], ignore_index=True), series
        )

    main = rd("polygon_pairs/polygon_pairs.csv")
    hma, hma2 = (
        rd("polygon_pairs_added/hma_r13.csv", "polygon_pairs_added/hma_r14.csv"),
        rd("polygon_pairs_added/hma2_r13.csv"),
    )
    sval = rd("polygon_pairs_added/svalbard_r7.csv")

    def m(region, source=None):
        d = main[main.o1_glims == region]
        return d if source is None else d[d.source.isin(source)]

    s = lambda d, name: d[d.source == name]
    add = lambda n: rd(f"polygon_pairs_added/{n}.csv")
    kam = add("added_r10")
    copied = set(pd.read_csv(ev / "frozen/kamchatka_units_with_unchanged_polygons.csv").uid)
    rows = [
        ("Kenai Peninsula", m(1), "strict", ""),
        ("Arctic Canada North", m(3), "strict", ""),
        ("Greater Caucasus", m(12, ["Greater Caucasus"]), "strict", ""),
        ("European Alps", rd("t1b/alps1_units.csv"), "strict", ""),
        ("Scandinavia", m(8), "strict", ""),
        ("Juneau Icefield", add("added_r1"), "strict", ""),
        ("Chandra-Bhaga basin", s(hma, "Chandra-Bhaga basin"), "strict", "glaciers above 0.5 km2 only"),
        ("Ladakh Range", m(14), "wide", "published change missed by 1.05 points"),
        ("Southern Andes", m(17), "wide", "no publication of the pair"),
        (
            "Altai Mountains",
            m(10, ["Mongolian Altai", "Mongolian Altai (2010 to 2011)", "Russian Altai"]),
            "wide",
            "no publication of the pairs",
        ),  # the Chersky Range pair of this region comes from two teams
        ("Western China, South Asia West", add("wchina_r14"), "wide", "published change concerns another domain"),
        ("Western China, South Asia East", add("wchina_r15"), "wide", "published change concerns another domain"),
        (
            "Svalbard",
            sval[~sval.Surging.isin([1, 2, 3])],
            "wide",
            "no publication of the pair; surge-type glaciers left out",
        ),
        ("Three-River Headwaters", s(hma2, "Three-River Headwaters"), "out", "replicate offset above 10%"),
        ("Qilian basins", s(hma, "Qilian basins"), "out", "replicate offset above 10%"),
        ("Qaidam Basin", s(hma2, "Qaidam Basin"), "out", "replicate offset above 10%"),
        ("Western China, Central Asia", add("wchina_r13"), "out", "replicate offset above 10%"),
        ("New Zealand, one group", add("added_r18"), "out", "replicate offset above 10%"),
        ("Peru and Bolivia", add("added_r16"), "out", "replicate offset above 10%"),
        ("European Alps, second group", add("added_r11"), "out", "same glaciers as the first Alpine pair"),
        ("West Greenland", add("added_r5"), "out", "in doubt against a published change"),
        ("New Zealand, two teams", m(18), "out", "inventories of two teams"),
        ("Ladakh region", s(hma, "Ladakh region (2009 to 2019)"), "out", "unchanged polygons above 10% of the ice"),
        ("Hunza basin", add("hunza_r14"), "out", "unchanged polygons above 10% of the ice"),
        ("Kamchatka", kam, "out", "unchanged polygons above 10% of the ice"),
        ("Kamchatka, units without unchanged polygons", kam[~kam.uid.isin(copied)], "out", "shown apart"),
    ]
    out = [{"sample": l, "table": d, "status": st, "reason": r} for l, d, st, r in rows]
    # glaciers of the product that two samples of the sets share stay with the sample of the longer interval
    used: set[str] = set()
    span = lambda d: float((d.y2 - d.y1).median()) if len(d) else 0.0
    for x in sorted((x for x in out if x["status"] != "out"), key=lambda x: -span(x["table"])):
        ids = x["table"].product_ids.fillna("").astype(str).str.split(";")
        keep = ids.map(lambda q: not any(i in used for i in q if i))
        x["given_up"] = int((~keep).sum())
        x["table"] = x["table"][keep]
        used.update(i for q in ids[keep] for i in q if i)
    return out


def nulls(q: pd.DataFrame, others: pd.DataFrame) -> dict:
    """Predictions of the rate of a sample without its own volume change: the mean thinning of the other samples, and the mapped rate of the other samples by size class."""
    a1, dt = q["A1"].to_numpy(), q["dt"].to_numpy()
    thin = others["dV"].sum() / others["Area"].sum()
    by_size = others.groupby("size", observed=True).apply(
        lambda x: ((x["A2"] - x["A1"]) / x["dt"]).sum() / x["A1"].sum(), include_groups=False
    )
    return {
        "null_thinning": float(100 * v.implied_loss(a1, thin * q["Area"].to_numpy(), dt).sum() / a1.sum()),
        "null_size": float(100 * (q["size"].map(by_size).astype(float) * q["A1"]).sum() / a1.sum()),
    }


def quart(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    return float(np.median(x)), float(np.percentile(x, 75))


def difference(e, d) -> dict:
    """Median and upper quartile of e minus those of d, with percentile intervals from independent resampling of both."""
    e, d = np.asarray(e, dtype=float), np.asarray(d, dtype=float)
    rng = np.random.default_rng(SEED)
    be, bd = e[rng.integers(0, len(e), (DRAWS, len(e)))], d[rng.integers(0, len(d), (DRAWS, len(d)))]
    dm, du = (
        np.median(be, axis=1) - np.median(bd, axis=1),
        np.percentile(be, 75, axis=1) - np.percentile(bd, 75, axis=1),
    )
    return {
        "median": [float(np.median(e) - np.median(d)), *(float(x) for x in np.percentile(dm, [2.5, 97.5]))],
        "upper_quartile": [
            float(np.percentile(e, 75) - np.percentile(d, 75)),
            *(float(x) for x in np.percentile(du, [2.5, 97.5])),
        ],
    }


def difference_by_region(e, e_region, d, d_region) -> dict:
    """As difference(), with whole regions resampled, so that values of one region stay together."""
    e, d = np.asarray(e, dtype=float), np.asarray(d, dtype=float)
    ge = [e[np.asarray(e_region) == r] for r in pd.unique(np.asarray(e_region))]
    gd = [d[np.asarray(d_region) == r] for r in pd.unique(np.asarray(d_region))]
    rng = np.random.default_rng(SEED)
    dm, du = np.empty(DRAWS), np.empty(DRAWS)
    for i in range(DRAWS):
        be = np.concatenate([ge[k] for k in rng.integers(0, len(ge), len(ge))])
        bd = np.concatenate([gd[k] for k in rng.integers(0, len(gd), len(gd))])
        dm[i], du[i] = np.median(be) - np.median(bd), np.percentile(be, 75) - np.percentile(bd, 75)
    return {
        "regions": [len(ge), len(gd)],
        "median": [float(np.median(e) - np.median(d)), *(float(x) for x in np.percentile(dm, [2.5, 97.5]))],
        "upper_quartile": [
            float(np.percentile(e, 75) - np.percentile(d, 75)),
            *(float(x) for x in np.percentile(du, [2.5, 97.5])),
        ],
    }


def mapping_groups(y: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Groups of comparisons between two mappings; the two kinds are never pooled."""
    rep, sh = y[y.kind == "replicate"], y[y.kind == "shared_pairs"]
    per_region = lambda d: d.groupby("region")[["D_a", "D_c", "pct_a", "pct_c"]].median().reset_index()
    return {
        "replicates": rep[rep.reference == 1],
        "replicates_one_per_region": per_region(rep[rep.reference == 1]),
        "replicates_without_alps": rep[(rep.reference == 1) & (rep.region != "Alps")],
        "replicates_all_independent": rep[rep.independent == 1],
        "shared_pairs": sh[sh.reference == 1],
        "shared_pairs_one_per_region": per_region(sh[sh.reference == 1]),
        "shared_pairs_without_alps": sh[(sh.reference == 1) & (sh.region != "Alps")],
        "shared_pairs_with_control": sh[sh.reference == 1].assign(
            D_a=lambda d: d.D_control_a, D_c=lambda d: d.D_control_c
        ),
        "shared_pairs_all": sh,
    }


def main(ev: Path, series: Path, regional: Path, mapping_csv: Path, out: Path) -> None:
    v.REGIONAL_ERR.update(v.load_regional_error(regional))
    samples = sample_list(ev, series)
    prep: dict[tuple[str, str], pd.DataFrame] = {}
    rows = []
    for x in samples:
        r = {"sample": x["sample"], "status": x["status"], "reason": x["reason"], "given_up": x.get("given_up", 0)}
        for key, area, screen in VARIANTS:
            q = v.prepare(x["table"], rate="matched", area=area, fill=SCREEN if screen else (0.0, 1e9))
            prep[(x["sample"], key)] = q
            if len(q) < MIN_UNITS:
                r[key] = np.nan
                continue
            mm, ii = v.rates(q)
            r[key] = ii / mm if mm != 0 else np.nan
            ci, se = v.boot_ratio(q)
            g = v.geodetic_error(q)
            half = (
                abs(np.log(g["implied_range_regional"][1] / g["implied_range_regional"][0])) / 2
                if "implied_range_regional" in g
                and min(g["implied_range_regional"]) * max(g["implied_range_regional"]) > 0
                else np.nan
            )
            tot = float(np.sqrt(se**2 + (0.0 if np.isnan(half) else half) ** 2))
            r.update(
                {
                    f"{key}_n": len(q),
                    f"{key}_ice": float(q.A1.sum()),
                    f"{key}_mapped": mm,
                    f"{key}_implied": ii,
                    f"{key}_lo": ci[0],
                    f"{key}_hi": ci[1],
                    f"{key}_tot_lo": r[key] * np.exp(-1.96 * tot),
                    f"{key}_tot_hi": r[key] * np.exp(1.96 * tot),
                    f"{key}_se_sampling": se,
                    f"{key}_geodetic": half,
                    f"{key}_c_lo": v.rates(q, v.C_RANGE[1])[1] / mm,
                    f"{key}_c_hi": v.rates(q, v.C_RANGE[0])[1] / mm,
                }
            )
            if key == "a_screen":
                r.update(
                    {
                        "y1": int(q.y1.median()),
                        "y2": int(q.y2.median()),
                        "span": float(q.dt.median()),
                        "lon": float(np.average(q.CenLon, weights=q.A1)),
                        "lat": float(np.average(q.CenLat, weights=q.A1)),
                        "thinning_m_per_yr": float(1000 * q.dV.sum() / q.Area.sum()),
                        "median_unit_km2": float(q.A1.median()),
                        "o1": int(q.O1Region.mode().iloc[0]),
                    }
                )
        rows.append(r)
    t = pd.DataFrame(rows)
    sets = {
        "strict": t.status == "strict",
        "strict_without_chandra_bhaga": (t.status == "strict") & (t["sample"] != "Chandra-Bhaga basin"),
        "wide": t.status.isin(["strict", "wide"]),
        "wide_without_svalbard": t.status.isin(["strict", "wide"]) & (t["sample"] != "Svalbard"),
        "wide_without_western_china": t.status.isin(["strict", "wide"]) & ~t["sample"].str.startswith("Western China"),
        "all": t.a_screen.notna() & (t.reason != "shown apart"),
    }
    # predictions without the volume change of the sample, from the other samples of the wide set
    for key, _, _ in VARIANTS[:1] + VARIANTS[2:3]:
        for i, r in t[sets["wide"]].iterrows():
            others = pd.concat(
                [prep[(s, key)] for s in t.loc[sets["wide"], "sample"] if s != r["sample"]], ignore_index=True
            )
            for k, val in nulls(prep[(r["sample"], key)], others).items():
                t.loc[i, f"{key}_{k}"] = val
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "samples.csv", index=False)

    # differences between two mappings of the same glaciers
    groups = mapping_groups(pd.read_csv(mapping_csv))
    MEAS = {"assigned": "a", "clipped": "c"}

    def summary(d):
        o = {"n": int(len(d))}
        for area, m in MEAS.items():
            x = d[f"D_{m}"].dropna()
            o[area] = {
                "n": int(len(x)),
                "median": quart(x)[0],
                "upper_quartile": quart(x)[1],
                "min": float(x.min()),
                "max": float(x.max()),
            }
            p = d[f"pct_{m}"].dropna()
            if len(p):
                o[f"pct_{area}"] = {
                    "n": int(len(p)),
                    "median": quart(p)[0],
                    "upper_quartile": quart(p)[1],
                    "min": float(p.min()),
                    "max": float(p.max()),
                }
        return o

    mapping = {k: summary(d) for k, d in groups.items()}

    res = {"mapping": mapping, "sets": {}, "band": BAND, "draws": DRAWS}
    for name, sel in sets.items():
        res["sets"][name] = {"n": int(sel.sum()), "samples": t.loc[sel, "sample"].tolist()}
        for key, area, _ in VARIANTS:
            m = MEAS[area]
            x = t.loc[sel, key].dropna().astype(float)
            e = np.abs(np.log(x[x > 0]))
            med, uq = quart(e)
            # the same error in units of ice area: implied minus mapped change over the interval of the sample, per cent of the first-date ice
            pct = ((t.loc[sel, f"{key}_implied"] - t.loc[sel, f"{key}_mapped"]).abs() * t.loc[sel, "span"]).dropna()
            ref = {k: d[f"D_{m}"].dropna() for k, d in groups.items()}
            ref_pct = {k: d[f"pct_{m}"].dropna() for k, d in groups.items() if d[f"pct_{m}"].notna().any()}
            res["sets"][name][key] = {
                "n": int(len(x)),
                "within_band": int((np.abs(x - 1) <= BAND).sum()),
                "median": med,
                "upper_quartile": uq,
                "mean": float(e.mean()),
                "max": float(e.max()),
                "below": {k: bool(med <= quart(d)[0] and uq <= quart(d)[1]) for k, d in ref.items()},
                "difference": {k: difference(e, ref[k]) for k in ("replicates", "shared_pairs")},
                "difference_by_region": {
                    k: difference_by_region(e, t.loc[e.index, "o1"], ref[k], groups[k].loc[ref[k].index, "region"])
                    for k in ("replicates", "shared_pairs")
                },
                "pct_above_replicate_upper_quartile": t.loc[
                    pct.index[pct > quart(ref_pct["replicates"])[1]], "sample"
                ].tolist(),
                "pct_median": quart(pct)[0],
                "pct_upper_quartile": quart(pct)[1],
                "pct_max": float(pct.max()),
                "pct_below": {
                    k: bool(quart(pct)[0] <= quart(d)[0] and quart(pct)[1] <= quart(d)[1]) for k, d in ref_pct.items()
                },
                "pct_difference": {
                    k: difference(pct, ref_pct[k]) for k in ("replicates", "shared_pairs") if k in ref_pct
                },
                "pct_above_largest_replicate": int((pct > ref_pct["replicates"].max()).sum()),
            }
        for key in ("a_screen", "c_screen"):
            if name not in ("strict", "wide"):
                continue
            d = t[sel]
            res["sets"][name][f"{key}_nulls"] = {
                "relation": float(np.abs(np.log(d[key])).mean()),
                "thinning_of_the_others": float(np.abs(np.log(d[f"{key}_null_thinning"] / d[f"{key}_mapped"])).mean()),
                "size_only": float(np.abs(np.log(d[f"{key}_null_size"] / d[f"{key}_mapped"])).mean()),
                "samples_where_relation_is_nearest": int(
                    (
                        (np.abs(np.log(d[key])) <= np.abs(np.log(d[f"{key}_null_thinning"] / d[f"{key}_mapped"])))
                        & (np.abs(np.log(d[key])) <= np.abs(np.log(d[f"{key}_null_size"] / d[f"{key}_mapped"])))
                    ).sum()
                ),
            }
    # pooled values and size classes of the two sets
    for name in (
        "strict",
        "strict_without_chandra_bhaga",
        "wide",
        "wide_without_svalbard",
        "wide_without_western_china",
    ):
        for key, _, _ in VARIANTS:
            q = pd.concat([prep[(s, key)] for s in t.loc[sets[name], "sample"]], ignore_index=True)
            mm, ii = v.rates(q)
            ci, _ = v.boot_ratio(q)
            res["sets"][name][key]["pooled"] = {
                "units": int(len(q)),
                "glaciers_of_the_product": int(q.product_ids.fillna("").astype(str).str.split(";").map(len).sum()),
                "ice_km2": float(q.A1.sum()),
                "mapped": mm,
                "implied": ii,
                "ratio": ii / mm,
                "ci95": ci,
                "ratio_c_range": [v.rates(q, c)[1] / mm for c in (v.C_RANGE[1], v.C_RANGE[0])],
            }
            if key in ("a_screen", "c_screen") and name in ("strict", "wide"):
                size = []
                for k, d in q.groupby("size", observed=True):
                    m2, i2 = v.rates(d)
                    size.append(
                        {
                            "set": name,
                            "variant": key,
                            "size": str(k),
                            "n": int(len(d)),
                            "ice_km2": float(d.A1.sum()),
                            "mapped": m2,
                            "implied": i2,
                            "ci95_lo": v.boot_ratio(d)[0][0],
                            "ci95_hi": v.boot_ratio(d)[0][1],
                        }
                    )
                res["sets"][name][key]["size_classes"] = size
    measured = pd.concat(
        [x["table"][["uid"]].assign(sample=x["sample"]) for x in samples if x["reason"] != "shown apart"],
        ignore_index=True,
    )
    res["units_measured_all_samples"] = int(len(measured))
    res["units_measured_distinct"] = int(measured.uid.nunique())
    (out / "evaluation.json").write_text(json.dumps(res, indent=1))

    pd.set_option("display.width", 250)
    show = t[
        [
            "sample",
            "status",
            "a_screen_n",
            "a_screen_ice",
            "y1",
            "y2",
            "a_screen_mapped",
            "a_screen_implied",
            "a_screen",
            "a_screen_tot_lo",
            "a_screen_tot_hi",
            "a_none",
            "c_screen",
            "c_none",
        ]
    ].copy()
    print(show.round(2).to_string(index=False))
    f3 = lambda v: "[" + ", ".join(f"{x:+.2f}" for x in v) + "]"
    for name in sets:
        print(f"\n{name}: {res['sets'][name]['n']} samples")
        for key, _, _ in VARIANTS:
            s = res["sets"][name][key]
            line = (
                f"   {key:9s} within {int(100 * BAND)}%: {s['within_band']} of {s['n']} | median {s['median']:.2f}, upper quartile {s['upper_quartile']:.2f} | criterion met against: "
                + (", ".join(k for k, b in s["below"].items() if b) or "none")
            )
            if "pooled" in s:
                line += f" | pooled ratio {s['pooled']['ratio']:.2f} ({s['pooled']['ci95'][0]:.2f} to {s['pooled']['ci95'][1]:.2f}), {s['pooled']['units']} units"
            print(line)
            print(
                "             difference to replicates: median "
                + f3(s["difference"]["replicates"]["median"])
                + ", upper quartile "
                + f3(s["difference"]["replicates"]["upper_quartile"])
                + " | to pairs on shared glaciers: median "
                + f3(s["difference"]["shared_pairs"]["median"])
                + ", upper quartile "
                + f3(s["difference"]["shared_pairs"]["upper_quartile"])
            )
            print(
                f"             in per cent of the ice area: median {s['pct_median']:.1f}, upper quartile {s['pct_upper_quartile']:.1f}, largest {s['pct_max']:.1f} | at or below: "
                + (", ".join(k for k, b in s["pct_below"].items() if b) or "none")
                + " | difference to replicates: median "
                + f3(s["pct_difference"]["replicates"]["median"])
                + ", upper quartile "
                + f3(s["pct_difference"]["replicates"]["upper_quartile"])
            )
        for key in ("a_screen", "c_screen"):
            if f"{key}_nulls" in res["sets"][name]:
                print(
                    "   ",
                    key,
                    "mean absolute log error:",
                    {k: round(x, 2) for k, x in res["sets"][name][f"{key}_nulls"].items()},
                )
    for k, d in mapping.items():
        print(
            f"mappings {k:40s}",
            {
                a: [round(d[a]["median"], 2), round(d[a]["upper_quartile"], 2), d[a]["n"]]
                for a in d
                if a != "n" and not a.startswith("pct")
            },
            "| per cent of ice area:",
            {
                a[4:]: [
                    round(d[a]["median"], 1),
                    round(d[a]["upper_quartile"], 1),
                    round(d[a]["min"], 1),
                    round(d[a]["max"], 1),
                ]
                for a in d
                if a.startswith("pct")
            },
        )
    print(
        "units measured in all samples:",
        res["units_measured_all_samples"],
        "| distinct:",
        res["units_measured_distinct"],
    )


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
