"""The paired comparison of the study, and the checks that stand beside it.

Inside each sample for which a second team mapped the same glaciers, the departure of the area change that the volume
loss implies from the mapped change is set beside the difference between the two mappings. Both are expressed in per
cent of the ice over the interval of the sample, so that no rule on the size of an offset, no conversion of an offset
into a rate and no span enter. The script also gives the same comparison on identical glacier units where the second
mapping stands on the unit system of the sample, the three rates of two one-team pairs on shared glaciers and years,
the departures of the samples without a second mapping, the summed ratio with whole samples resampled and without
single samples, the share of the inference that samples cover, and the ratio by glacier size and slope inside each
sample.

Usage:  python make_paired_comparison.py EVIDENCE_DIR SERIES_DIR FINAL_DIR GEODETIC_DIR
        (FINAL_DIR holds samples.csv, mapping_comparisons.csv, global.json and global_by_region.csv and receives
        paired_comparison.csv, paired_identical_units.csv, paired_classes.csv and paired_summary.json)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_frozen_samples as ev
import infer_global_area_change as glob
import validate_area_from_volume as v

warnings.filterwarnings("ignore")
VAR = [k for k, _, _ in ev.VARIANTS]
DRAWS, SEED = 10000, 20261116
MIN_CLASS = 20  # fewest units of a class inside a sample
INF = float("inf")
# classes inside a sample: name, column, inner edges, labels (the change of thinning is the rate of elevation change of 2010 to 2019 minus that of 2000 to 2009, metres per year)
CLASSES = [
    ("size", "A1", [1.0, 5.0], ["below 1 km2", "1 to 5 km2", "5 km2 or more"]),
    ("slope", "Slope", [15.0, 25.0], ["below 15 degrees", "15 to 25 degrees", "25 degrees or more"]),
    ("change of thinning", "change", [0.0], ["thinning grew", "thinning slowed"]),
]
NATIONAL = (
    "Three-River Headwaters",
    "Qaidam Basin",
    "Qilian basins",
)  # their second mapping is the national inventory of western China
# sample: (date at which the second mapping stands, table and epoch of the inventory of the sample's team, table and epoch of the other team's inventory)
IDENTICAL = {
    "European Alps": (2, ("calibration/alps_818_820.csv", "e2"), ("calibration/alps_818_710.csv", "e2")),
    "Greater Caucasus": (2, ("calibration/caucasus_762_774.csv", "e2"), ("calibration/caucasus_762_782.csv", "e2")),
    "Kenai Peninsula": (1, ("calibration/kenai_809_799.csv", "e1"), ("calibration/kenai_620_799.csv", "e1")),
    "New Zealand, one group": (
        2,
        ("replicate_mapping/R6_nz_second.csv", "e1"),
        ("replicate_mapping/R6_nz_second.csv", "e2"),
    ),
    "Southern Andes": (
        1,
        ("replicate_mapping/R13_patagonia_764_592.csv", "e1"),
        ("replicate_mapping/R13_patagonia_764_592.csv", "e2"),
    ),
}


def frame(evd: Path, f: str, e: str) -> pd.DataFrame:
    t = pd.read_csv(evd / f, low_memory=False)
    return (
        t.rename(columns={f"{e}_clip": "clip", f"{e}_extra": "extra", f"{e}_year": "year"})[
            ["uid", "clip", "extra", "year"]
        ]
        .drop_duplicates("uid")
        .set_index("uid")
    )


def changes(q: pd.DataFrame) -> tuple[float, float]:
    """Mapped and implied change of a group of units over their own intervals, per cent of the first-date ice."""
    a1, dt = q.A1.to_numpy(), q.dt.to_numpy()
    return float(100 * (q.A2.sum() - a1.sum()) / a1.sum()), float(
        100 * (v.implied_loss(a1, q.dV.to_numpy(), dt) * dt).sum() / a1.sum()
    )


def main(evd: Path, series: Path, final: Path, geo: Path) -> None:
    s = pd.read_csv(final / "samples.csv").set_index("sample")
    m = pd.read_csv(final / "mapping_comparisons.csv")
    tables = {x["sample"]: x["table"] for x in ev.sample_list(evd, series)}
    prep = lambda name, area, screen: v.prepare(
        tables[name], rate="matched", area=area, fill=ev.SCREEN if screen else (0.0, 1e9)
    )  # noqa: E731
    prep_vanished = lambda name: v.prepare(tables[name], rate="matched", area="assigned", fill=ev.SCREEN, vanished=True)  # noqa: E731
    rng = np.random.default_rng(SEED)
    out: dict = {}

    # 1. departure of each sample beside the offset of its second mapping, per cent of the ice
    rep = m[m.kind == "replicate"]
    rows = []
    for name, g in rep.groupby("sample", sort=False):
        x = s.loc[name]
        r = {
            "sample": name,
            "status": x.status,
            "in_thirteen": int(x.status in ("strict", "wide")),
            "independent": int(g.independent.min()),
            "national_inventory": int(name in NATIONAL),
            "replicates": ";".join(g.id),
            "n_replicates": len(g),
            "span": float(x.span),
        }
        for k in VAR:
            r[f"departure_{k}"] = abs(x[f"{k}_implied"] - x[f"{k}_mapped"]) * x.span
        for a in ("a", "c"):
            r[f"offset_{a}"], r[f"offset_{a}_min"], r[f"offset_{a}_max"] = (
                g[f"pct_{a}"].mean(),
                g[f"pct_{a}"].min(),
                g[f"pct_{a}"].max(),
            )
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(final / "paired_comparison.csv", index=False)
    ind = t[t.independent == 1]
    out["second_mapping"] = {
        "samples": ind["sample"].tolist(),
        "in_thirteen": ind.loc[ind.in_thirteen == 1, "sample"].tolist(),
        "share_national_inventory": ind.loc[ind.national_inventory == 1, "sample"].tolist(),
        "not_independent": t.loc[t.independent == 0, "sample"].tolist(),
    }
    for k in VAR:
        a = k[0]
        d = ind[ind[f"offset_{a}"].notna()]
        dep, off = d[f"departure_{k}"].to_numpy(), d[f"offset_{a}"].to_numpy()
        gain = off - dep
        boot = np.array([np.median(gain[rng.integers(0, len(gain), len(gain))]) for _ in range(DRAWS)])
        one = d[d.national_inventory == 0]  # the three samples that share the national inventory counted once
        nat = d[d.national_inventory == 1]
        reps = rep[(rep.independent == 1) & rep[f"pct_{a}"].notna()]
        per_rep = [
            (abs(s.loc[r["sample"], f"{k}_implied"] - s.loc[r["sample"], f"{k}_mapped"]) * s.loc[r["sample"], "span"])
            < r[f"pct_{a}"]
            for _, r in reps.iterrows()
        ]
        thirteen = d[d.in_thirteen == 1]
        out[k] = {
            "samples": int(len(d)),
            "below": int((dep < off).sum()),
            "exceptions": d.loc[dep >= off, "sample"].tolist(),
            "median_departure": float(np.median(dep)),
            "median_offset": float(np.median(off)),
            "max_departure": float(dep.max()),
            "median_gain": float(np.median(gain)),
            "median_gain_interval": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "below_national_once": int(
                (one[f"departure_{k}"] < one[f"offset_{a}"]).sum()
                + int((nat[f"departure_{k}"] < nat[f"offset_{a}"]).all())
            ),
            "samples_national_once": int(len(one) + 1),
            "replicates": int(len(per_rep)),
            "below_per_replicate": int(sum(per_rep)),
            "thirteen": int(len(thirteen)),
            "below_thirteen": int((thirteen[f"departure_{k}"] < thirteen[f"offset_{a}"]).sum()),
        }

    # 2. the same comparison on identical glacier units
    rows = []
    for name, (date, own, other) in IDENTICAL.items():
        x, y = frame(evd, *own), frame(evd, *other)
        for k, area, screen in ev.VARIANTS:
            if name == "Southern Andes" and (area == "clipped" or screen):
                continue  # its second mapping is the reference outline of the units: the ice inside the outline is the unit itself, and the screen is defined against that outline
            q = prep(name, area, screen)
            ice = (lambda d: d["clip"] + d["extra"]) if area == "assigned" else (lambda d: d["clip"])
            q = q[q.uid.isin(x.index[ice(x) > 0]) & q.uid.isin(y.index[ice(y) > 0])]
            mapped, implied = changes(q)
            xo, yo = ice(x).reindex(q.uid).to_numpy(), ice(y).reindex(q.uid).to_numpy()
            dy = float(
                np.nansum(y.year.reindex(q.uid).to_numpy() * yo) / yo.sum()
                - np.nansum(x.year.reindex(q.uid).to_numpy() * xo) / xo.sum()
            )
            f = (
                yo.sum() / (1 + mapped / float(np.average(q.dt, weights=q.A1)) / 100 * dy) / xo.sum()
            )  # ice of the other team over that of the sample's team, carried to the same year
            a1, a2 = q.A1.sum(), q.A2.sum()
            other_pct = 100 * (a2 * f - a1) / a1 if date == 2 else 100 * (a2 - a1 * f) / (a1 * f)
            rows.append(
                {
                    "sample": name,
                    "variant": k,
                    "units": len(q),
                    "ice_km2": float(a1),
                    "date_of_second_mapping": date,
                    "years_between": dy,
                    "mapped_pct": mapped,
                    "other_team_pct": float(other_pct),
                    "implied_pct": implied,
                    "departure": abs(implied - mapped),
                    "gap_between_mappings": abs(other_pct - mapped),
                }
            )
    u = pd.DataFrame(rows)
    u.to_csv(final / "paired_identical_units.csv", index=False)
    out["identical_units"] = {
        k: {
            "samples": int((u.variant == k).sum()),
            "below": int((u[u.variant == k].departure < u[u.variant == k].gap_between_mappings).sum()),
            "exceptions": u[(u.variant == k) & (u.departure >= u.gap_between_mappings)]["sample"].tolist(),
        }
        for k in VAR
    }
    out["identical_units"]["rows"] = {
        f"{r['sample']}|{r.variant}": {
            c: float(r[c])
            for c in ("units", "mapped_pct", "other_team_pct", "implied_pct", "departure", "gap_between_mappings")
        }
        for _, r in u.iterrows()
    }

    # 3. two pairs of one team each on shared glaciers and years: three rates
    sh = m[(m.kind == "shared_pairs") & (m.same_years == 1)]
    out["shared_pairs"] = {"comparisons": sh.id.tolist()}
    for a in ("a", "c"):
        r1, r2, i1, i2 = (
            sh[f"{c}_{a}"].to_numpy() for c in ("mapped_first", "mapped_second", "implied_first", "implied_second")
        )
        lo, hi = np.minimum(r1, r2), np.maximum(r1, r2)
        gap = np.abs(r1 - r2)
        out["shared_pairs"][a] = {
            "sets": int(len(sh)),
            "implied_between_in_sets": int((((i1 >= lo) & (i1 <= hi)) & ((i2 >= lo) & (i2 <= hi))).sum()),
            "cases": int(2 * len(sh)),
            "departure_below_gap": int((np.abs(i1 - r1) < gap).sum() + (np.abs(i2 - r2) < gap).sum()),
            "gap_min": float(gap.min()),
            "gap_max": float(gap.max()),
        }

    # 4. samples of the thirteen without a second mapping
    thirteen = s[s.status.isin(["strict", "wide"])]
    alone = thirteen[~thirteen.index.isin(t["sample"])]
    out["without_second_mapping"] = {
        "samples": alone.index.tolist(),
        **{k: {n: float(abs(x[f"{k}_implied"] - x[f"{k}_mapped"]) * x.span) for n, x in alone.iterrows()} for k in VAR},
    }

    # 5. the summed ratio (implied over mapped rate of area change, both summed over the units of a set of samples): sets, single samples left out, whole samples resampled
    measured = s[s.reason != "shown apart"]
    rate = {}
    for name in measured.index:
        q = prep(name, "assigned", True)
        rate[name] = (
            float(((q.A2 - q.A1) / q.dt).sum()),
            float(v.implied_loss(q.A1.to_numpy(), q.dV.to_numpy(), q.dt.to_numpy()).sum()),
        )

    def pooled(names) -> float:
        return float(sum(rate[n][1] for n in names) / sum(rate[n][0] for n in names))

    def resampled(names) -> list[float]:
        mp, im = np.array([rate[n][0] for n in names]), np.array([rate[n][1] for n in names])
        idx = rng.integers(0, len(mp), (DRAWS, len(mp)))
        return [float(x) for x in np.percentile(im[idx].sum(axis=1) / mp[idx].sum(axis=1), [2.5, 97.5])]

    names13 = list(thirteen.index)
    second = ind["sample"].tolist()
    rule3 = measured.index[measured.reason == "replicate offset above 10%"].tolist()
    sets = {
        "thirteen": names13,
        "with_second_mapping": second,
        "second_mapping_within_10pct": [n for n in second if n in names13],
        "second_mapping_above_10pct": [n for n in second if n not in names13],
        "without_second_mapping": alone.index.tolist(),
        "thirteen_and_set_aside_above_10pct": names13 + rule3,
        "all_measured": measured.index.tolist(),
    }
    leave = {n: pooled([x for x in names13 if x != n]) for n in names13}
    out["summed_ratio"] = {
        "sets": {
            k: {"samples": len(x), "ratio": pooled(x), "samples_resampled": resampled(x)} for k, x in sets.items()
        },
        "thirteen": pooled(names13),
        "leave_one_out": leave,
        "without_svalbard": leave["Svalbard"],
        "without_chandra_bhaga": leave["Chandra-Bhaga basin"],
        "without_svalbard_and_chandra_bhaga": pooled(
            [x for x in names13 if x not in ("Svalbard", "Chandra-Bhaga basin")]
        ),
        "others_min": float(min(x for n, x in leave.items() if n != "Svalbard")),
        "others_max": float(max(x for n, x in leave.items() if n != "Svalbard")),
        "samples_resampled": resampled(names13),
        "samples_resampled_without_svalbard": resampled([x for x in names13 if x != "Svalbard"]),
        "share_of_mapped_loss_svalbard": float(rate["Svalbard"][0] / sum(rate[n][0] for n in names13)),
        "geometric_mean_of_sample_ratios": float(np.exp(np.log(thirteen.a_screen).mean())),
        "median_of_sample_ratios": float(thirteen.a_screen.median()),
    }

    # error of the three groups of samples as factors (median and upper quartile of the absolute logarithm of the ratio)
    def factors(names) -> list[float]:
        e = np.abs(np.log(s.loc[names, "a_screen"].to_numpy()))
        return [float(np.exp(np.median(e))), float(np.exp(np.percentile(e, 75)))]

    out["groups"] = {
        k: {
            "samples": len(sets[k]),
            "median_factor": factors(sets[k])[0],
            "upper_quartile_factor": factors(sets[k])[1],
            "interval_includes_one": int(
                sum((s.loc[n, "a_screen_tot_lo"] <= 1 <= s.loc[n, "a_screen_tot_hi"]) for n in sets[k])
            ),
        }
        for k in (
            "second_mapping_within_10pct",
            "second_mapping_above_10pct",
            "without_second_mapping",
            "with_second_mapping",
            "thirteen",
        )
    }

    # 6. how much of the inference the samples cover
    reg = pd.read_csv(final / "global_by_region.csv")
    ice = thirteen.groupby(thirteen.o1.astype(int)).a_screen_ice.sum()
    reg["tested_share"] = reg.O1Region.map(ice).fillna(0.0) / reg.area_km2
    thin = reg.tested_share <= 0.07
    out["coverage"] = {
        "tested_share_of_area": float(thirteen.a_screen_ice.sum() / reg.area_km2.sum()),
        "loss_share_of_regions_with_at_most_7pct_tested": float(reg.loss_km2[thin].sum() / reg.loss_km2.sum()),
        "regions_with_at_most_7pct_tested": reg.region[thin].tolist(),
    }
    g = json.loads((final / "global.json").read_text())["like_for_like"]
    fi, fa = -g["implied_loss_km2"] / g["area_km2"], -g["assumed_loss_km2"] / g["area_km2"]
    out["consequence_like_for_like"] = {
        "specific_mass_change_pct": float(100 * ((1 - fa / 2) / (1 - fi / 2) - 1))
    }  # mean area of the period with the implied loss against that with the assumed loss

    # 7. ratio of implied to mapped loss by classes inside each sample, relative to the ratio of the sample, so that what is common to an inventory cancels;
    #    units that hold no ice at the second date are kept here, and the class factors are applied to all glaciers of the inference
    full = {name: prep_vanished(name) for name in names13}
    gone = {name: (int((q.A2 <= 0).sum()), float(q.A1[q.A2 <= 0].sum()), float(q.A1.sum())) for name, q in full.items()}
    r_with = float(
        sum(v.implied_loss(q.A1.to_numpy(), q.dV.to_numpy(), q.dt.to_numpy()).sum() for q in full.values())
        / sum(((q.A2 - q.A1) / q.dt).sum() for q in full.values())
    )
    out["vanished_units"] = {
        "units": int(sum(x[0] for x in gone.values())),
        "share_of_first_date_ice_pct": float(100 * sum(x[1] for x in gone.values()) / sum(x[2] for x in gone.values())),
        "summed_ratio_with_them": r_with,
    }
    rows, factors_of = [], {}
    for label, col, edges, names in CLASSES:
        num, den = np.zeros(len(names)), np.zeros(len(names))
        rel = {n: [] for n in names}
        order = []  # relative ratio of the last class over that of the first, per sample
        for name, q in full.items():
            x = q.copy()
            x["value"] = x.dhdt_1019 - x.dhdt_0009 if col == "change" else x[col]
            x = x[x["value"].notna()]
            if len(x) < 3 * MIN_CLASS:
                continue
            mapped = ((x.A2 - x.A1) / x.dt).to_numpy()
            implied = v.implied_loss(x.A1.to_numpy(), x.dV.to_numpy(), x.dt.to_numpy())
            rho = implied.sum() / mapped.sum()
            k = np.digitize(x["value"].to_numpy(), edges)
            got = {}
            for j, n in enumerate(names):
                sel = k == j
                if sel.sum() < MIN_CLASS or mapped[sel].sum() >= 0:
                    continue
                got[j] = float(implied[sel].sum() / mapped[sel].sum() / rho)
                num[j] += implied[sel].sum() / rho
                den[j] += mapped[sel].sum()
                rel[n].append(got[j])
                rows.append(
                    {
                        "classes": label,
                        "sample": name,
                        "class": n,
                        "units": int(sel.sum()),
                        "ice_km2": float(x.A1.to_numpy()[sel].sum()),
                        "ratio": float(implied[sel].sum() / mapped[sel].sum()),
                        "relative_ratio": got[j],
                    }
                )
            if 0 in got and len(names) - 1 in got:
                order.append(got[len(names) - 1] / got[0])
        f = num / den
        factors_of[label] = dict(zip(names, (float(z) for z in f)))
        out.setdefault("inside_samples", {})[label] = {
            "classes": names,
            "factor": [float(z) for z in f],
            "median_relative_ratio": [float(np.median(rel[n])) if rel[n] else None for n in names],
            "samples_per_class": [len(rel[n]) for n in names],
            "samples_with_first_and_last_class": len(order),
            "last_class_above_first": int(sum(o > 1 for o in order)),
            "last_class_below_first": int(sum(o < 1 for o in order)),
        }
    pd.DataFrame(rows).to_csv(final / "paired_classes.csv", index=False)
    # the class factors applied to all land-terminating glaciers of glacier form (the central value of the inference divides each loss by one)
    g = glob.product_glaciers(geo)
    g = g.merge(pd.read_csv(geo / "rgi62_stats.csv", low_memory=False)[["RGIId", "Slope"]], on="RGIId", how="left")
    base = g[~g.O1Region.isin(glob.OUTSIDE) & g.v0019.notna() & (g.TermType == 0) & (g.Form == 0)].copy()
    base["loss"] = (
        v.implied_loss(base.A.to_numpy(), base.v0019.to_numpy() / 1e9, np.full(len(base), glob.YEARS)) * glob.YEARS
    )
    central = float(100 * base.loss.sum() / base.A.sum())
    out["inside_samples"]["central_value_pct"] = central
    for label, col, edges, names in CLASSES[:2]:
        val = base.A.to_numpy() if col == "A1" else base.Slope.to_numpy()
        f = np.array([factors_of[label][n] for n in names] + [1.0])
        k = np.where(np.isnan(val) | (val < 0), len(names), np.digitize(np.nan_to_num(val, nan=0.0), edges))
        out["inside_samples"][label]["central_value_with_class_factors_pct"] = float(
            100 * (base.loss.to_numpy() / f[k]).sum() / base.A.sum()
        )
        out["inside_samples"][label]["share_of_implied_loss_by_class_all_glaciers"] = [
            float(base.loss.to_numpy()[k == j].sum() / base.loss.sum()) for j in range(len(names))
        ]
        out["inside_samples"][label]["share_of_implied_loss_by_class_samples"] = [
            float(
                sum(
                    v.implied_loss(q.A1.to_numpy(), q.dV.to_numpy(), q.dt.to_numpy())[
                        np.digitize(np.nan_to_num(q[col].to_numpy(), nan=-1.0), edges) == j
                    ].sum()
                    for q in full.values()
                    if col in q
                )
                / sum(v.implied_loss(q.A1.to_numpy(), q.dV.to_numpy(), q.dt.to_numpy()).sum() for q in full.values())
            )
            for j in range(len(names))
        ]
    # 8. further readings: the criterion on medians and upper quartiles of the absolute logarithm of the ratio
    #    (sets and references as in evaluate_frozen_samples; the readings of the reference repeat those of evaluation.json)
    rep_ref, sh_ref = rep[rep.reference == 1], m[(m.kind == "shared_pairs") & (m.reference == 1)]
    strict = s.index[s.status == "strict"].tolist()

    def met(names, d, k) -> bool:
        e = np.abs(np.log(s.loc[names, k].dropna().astype(float)))
        return bool(ev.quart(e)[0] <= ev.quart(d)[0] and ev.quart(e)[1] <= ev.quart(d)[1])

    def count(names, d) -> int:
        return int(sum(met(names, d[f"D_{k[0]}"].dropna(), k) for k in VAR))

    def converted(k, years) -> pd.Series:
        return np.log(
            1 + (rep_ref[f"offset_{k[0]}"] - 1).abs() / (rep_ref[f"change_15yr_{k[0]}"] / 15 * years)
        ).dropna()

    no_alps = lambda names: [n for n in names if n != "European Alps"]  # noqa: E731
    out["first_design"] = {
        "reference": {
            "thirteen_second_mappings": count(names13, rep_ref),
            "seven_second_mappings": count(strict, rep_ref),
            "thirteen_two_changes": count(names13, sh_ref),
            "seven_two_changes": count(strict, sh_ref),
        },
        "either_measure": {
            "twelve_second_mappings": count(no_alps(names13), rep_ref[rep_ref.region != "Alps"]),
            "six_second_mappings": count(no_alps(strict), rep_ref[rep_ref.region != "Alps"]),
            "twelve_two_changes": count(no_alps(names13), sh_ref[sh_ref.region != "Alps"]),
            "six_two_changes": count(no_alps(strict), sh_ref[sh_ref.region != "Alps"]),
        },
        "without_austria": {
            "thirteen_two_changes": count(names13, sh_ref[sh_ref.id != "S3"]),
            "seven_two_changes": count(strict, sh_ref[sh_ref.id != "S3"]),
        },
        "span_of_the_conversion": {
            str(years): int(sum(met(names, converted(k, years), k) for names in (names13, strict) for k in VAR))
            for years in (10, 12, 15, 20)
        },
        "without_one_sample": {
            "Svalbard": count([n for n in names13 if n != "Svalbard"], rep_ref),
            "Chandra-Bhaga basin": count([n for n in names13 if n != "Chandra-Bhaga basin"], rep_ref),
            "both": count([n for n in names13 if n not in ("Svalbard", "Chandra-Bhaga basin")], rep_ref),
        },
    }
    # how often two sets of values drawn from one distribution meet this criterion (absolute values of normal draws)
    sim = np.random.default_rng(SEED + 7)

    def chance(n_e: int, n_d: int, scale: float = 1.0, draws: int = 200000) -> float:
        e, d = np.abs(sim.normal(0, scale, (draws, n_e))), np.abs(sim.normal(0, 1.0, (draws, n_d)))
        return float(
            (
                (np.median(e, axis=1) <= np.median(d, axis=1))
                & (np.percentile(e, 75, axis=1) <= np.percentile(d, 75, axis=1))
            ).mean()
        )

    out["first_design"]["chance_of_meeting_the_criterion"] = {
        "13 against 6, same distribution": chance(13, 6),
        "13 against 4, same distribution": chance(13, 4),
        "7 against 6, same distribution": chance(7, 6),
        "13 against 6, error 1.5 times larger": chance(13, 6, 1.5),
    }
    (final / "paired_summary.json").write_text(json.dumps(out, indent=1))
    for k in VAR:
        o = out[k]
        print(
            f"{k}: departure below the offset of the second mapping in {o['below']} of {o['samples']} samples (exceptions {o['exceptions']}); medians {o['median_departure']:.1f} against {o['median_offset']:.1f}% of the ice; "
            f"per replicate {o['below_per_replicate']} of {o['replicates']}; of the thirteen {o['below_thirteen']} of {o['thirteen']}; identical units {out['identical_units'][k]['below']} of {out['identical_units'][k]['samples']}"
        )
    print("shared pairs:", {a: out["shared_pairs"][a] for a in ("a", "c")})
    print(
        "summed ratio:",
        {
            k: (round(x, 3) if isinstance(x, float) else x)
            for k, x in out["summed_ratio"].items()
            if k not in ("leave_one_out", "sets")
        },
    )
    for k, x in out["summed_ratio"]["sets"].items():
        print(
            f"  {k}: {x['samples']} samples, ratio {x['ratio']:.3f}, samples resampled {x['samples_resampled'][0]:.2f} to {x['samples_resampled'][1]:.2f}"
        )
    print(
        "groups:",
        {k: {a: (round(b, 2) if isinstance(b, float) else b) for a, b in x.items()} for k, x in out["groups"].items()},
    )
    print("coverage:", out["coverage"], "| consequence:", out["consequence_like_for_like"])
    print("vanished units:", out["vanished_units"])
    for label, _, _, _ in CLASSES:
        print(
            " ",
            label,
            {
                k: (
                    [round(z, 3) if isinstance(z, float) else z for z in x]
                    if isinstance(x, list)
                    else (round(x, 3) if isinstance(x, float) else x)
                )
                for k, x in out["inside_samples"][label].items()
            },
        )
    print("  central value", round(out["inside_samples"]["central_value_pct"], 2))
    print("first design:", out["first_design"])
    print(
        "median gain:",
        {
            k: (
                round(out[k]["median_gain"], 2),
                [round(x, 2) for x in out[k]["median_gain_interval"]],
                out[k]["below_national_once"],
                out[k]["samples_national_once"],
            )
            for k in VAR
        },
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
