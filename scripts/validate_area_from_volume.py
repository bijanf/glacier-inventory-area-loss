"""Validation: mapped area change of glacier samples against the area change that scaling implies from geodetic volume change.

The area change of a glacier unit between two inventories is measured from
polygons (build_polygon_pair_dataset). The implied area change follows from the
geodetic volume change of the same ground through the volume and area scaling
relation with its published parameters, with nothing fitted:

    A2_implied = (A1**gamma + dV * dt / c) ** (1 / gamma)

The script compares the two for regions, for sub-regional groups and for size
classes, against three null predictions that carry no information on the
volume change of the group, and under variations of the data choices.

Where the half-year series of cumulative elevation change of the geodetic
product are given (SERIES_DIR, files halfyear_dh_NN.csv), the volume change of
each unit is taken over its own outline interval, from the middle of the first
outline year to the middle of the second; years outside 2000 to 2019 are set
to the ends of the series.

The error of the geodetic volume change of a group is given three ways: with
independent glacier errors, with fully correlated glacier errors, and from the
error of the mean elevation change rate that the product reports for the
second-order regions that hold the group (REGIONAL_DIR with the rate files of
the first-order and second-order regions). The last is a lower bound for a
sample that covers part of a second-order region; it enters the total
interval of each regional ratio together with the sampling interval.

Usage:  python validate_area_from_volume.py POLYGON_PAIRS_CSV OUT_JSON [SERIES_DIR [REGIONAL_DIR]]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GAMMA, C, C_RANGE = 1.375, 0.034, (0.027, 0.041)
REGION = {
    1: "Alaska",
    2: "Western Canada and US",
    3: "Arctic Canada North",
    4: "Arctic Canada South",
    5: "Greenland Periphery",
    6: "Iceland",
    7: "Svalbard",
    8: "Scandinavia",
    9: "Russian Arctic",
    10: "North Asia",
    11: "Central Europe",
    12: "Caucasus and Middle East",
    13: "Central Asia",
    14: "South Asia West",
    15: "South Asia East",
    16: "Low Latitudes",
    17: "Southern Andes",
    18: "New Zealand",
    19: "Antarctic and Subantarctic",
}
FLAGGED = ("North Asia", "Southern Andes")  # flagged on inventory grounds
SIZE_EDGES, SIZE_LABELS = [0, 0.5, 1, 2, 5, 20, np.inf], ["<=0.5", "0.5-1", "1-2", "2-5", "5-20", ">20"]
MIN_GROUP, MIN_SUB, N_BOOT, SEED = 100, 50, 2000, 20261112
T0, T1, MIN_OVERLAP = (
    2000.0,
    2020.0,
    5.0,
)  # span of the geodetic series; shortest overlap of an outline interval with it, years
REGIONAL_ERR: dict[
    str, float
] = {}  # error of the mean elevation change rate, m per year, by region code ("08", "08-01")


def load_regional_error(regional_dir: Path) -> dict[str, float]:
    """Largest one-sigma error of the mean elevation change rate among 2000 to 2009, 2010 to 2019 and 2000 to 2019,
    for every first-order region (code "08") and second-order region (code "08-01")."""
    out: dict[str, float] = {}
    for name, fmt in (("dh_rgi60_O1_rates.csv", lambda v: f"{int(v):02d}"), ("dh_rgi60_O2_rates.csv", str)):
        r = pd.read_csv(regional_dir / name)
        r = r[r["period"].isin(["2000-01-01_2010-01-01", "2010-01-01_2020-01-01", "2000-01-01_2020-01-01"])]
        out.update({fmt(k): float(v) for k, v in r.groupby("subreg")["err_dhdt"].max().items()})
    return out


def regional_error_of(d: pd.DataFrame) -> float | None:
    """Error of the summed volume change of a group (km3 per year) from the regional errors of the product, fully correlated."""
    o1 = d["O1Region"].astype(int).map("{:02d}".format)
    o2 = o1 + "-" + d["O2Region"].fillna(-1).astype(int).map("{:02d}".format)
    e = o2.map(REGIONAL_ERR).fillna(o1.map(REGIONAL_ERR))
    return None if e.isna().any() else float((e / 1000 * d["Area"]).sum())


def attach_matched(p: pd.DataFrame, series_dir: Path) -> pd.DataFrame:
    """Volume change of each unit over its own outline interval (km3 per year), from the half-year series of the product.

    Adds dV_mid and dV_jan (interval from the middle, or from the first of January, of the outline years) and the
    years of overlap of each interval with the series.
    """
    s = (
        pd.concat([pd.read_csv(f) for f in sorted(series_dir.glob("halfyear_dh_*.csv"))], ignore_index=True)
        .drop_duplicates("rgiid")
        .set_index("rgiid")
    )
    dh = s[[c for c in s.columns if c.startswith("dh_")]].to_numpy()
    area = s["area"].to_numpy()
    pos = pd.Series(np.arange(len(s)), index=s.index)
    ids = p["product_ids"].fillna("").astype(str).str.split(";")
    unit = np.repeat(np.arange(len(p)), ids.str.len())
    flat = np.concatenate(ids.to_numpy()) if len(p) else np.array([], dtype=object)
    row = pos.reindex(flat).to_numpy()
    p = p.copy()
    for tag, shift in (("mid", 0.5), ("jan", 0.0)):
        t1 = (p["y1"] + shift).clip(T0, T1).to_numpy()
        t2 = (p["y2"] + shift).clip(T0, T1).to_numpy()
        k1, k2 = np.rint((t1 - T0) * 2).astype(int)[unit], np.rint((t2 - T0) * 2).astype(int)[unit]
        ok = ~np.isnan(row)
        dvol = np.full(len(unit), np.nan)
        r = row[ok].astype(int)
        dvol[ok] = (dh[r, k2[ok]] - dh[r, k1[ok]]) * area[r]
        tot = pd.Series(dvol).groupby(unit).sum(min_count=1).reindex(np.arange(len(p)))
        miss = pd.Series(np.isnan(dvol)).groupby(unit).any().reindex(np.arange(len(p))).fillna(True)
        years = t2 - t1
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where((years > 0) & ~miss.to_numpy(), tot.to_numpy() / years / 1e9, np.nan)
        p[f"dV_{tag}"], p[f"overlap_{tag}"] = rate, years
    return p


def prepare(
    p: pd.DataFrame,
    rate: str = "weighted",
    area: str = "assigned",
    fill: tuple[float, float] = (0.7, 1.4),
    vanished: bool = False,
) -> pd.DataFrame:
    """Sample of the validation with the rates of each unit."""
    q = p.copy()
    q["region"] = q["O1Region"].astype(int).map(REGION)
    if area == "clipped":
        q["A1"], q["A2"] = q["e1_clip"], q["e2_clip"]
    q = q[(q["A1"] > 0) & q["dvoldt_0019"].notna() & (q["TermType"] == 0) & (q["Form"] == 0)]
    q = q[(q["A1"] / q["Area"]).between(*fill)]
    q = q[(q["A2"] / q["A1"] <= 1.2) & ((q["A2"] > 0) | vanished)]
    w1 = (np.minimum(q["y2"], 2010) - np.maximum(q["y1"], 2000)).clip(lower=0)
    w2 = (np.minimum(q["y2"], 2020) - np.maximum(q["y1"], 2010)).clip(lower=0)
    tw = (w1 * q["dvoldt_0009"] + w2 * q["dvoldt_1019"]) / (w1 + w2)
    if rate in ("matched", "matched_jan"):
        tag = "mid" if rate == "matched" else "jan"
        q = q[q[f"overlap_{tag}"] >= MIN_OVERLAP]
        q["dV"], overlap = q[f"dV_{tag}"], q[f"overlap_{tag}"]
    else:
        q["dV"] = (
            tw if rate == "weighted" else q["dvoldt_0019"]
        ) / 1e9  # km3 per year on the product outlines of the unit
        overlap = (w1 + w2).reindex(q.index) if rate == "weighted" else pd.Series(20.0, index=q.index)
    q = q[q["dV"].notna()].copy()
    q["err_dV"] = (
        q["err_dvoldt_0019"] * 20.0 / overlap.reindex(q.index).clip(lower=1.0) / 1e9
    )  # km3 per year, scaled to the interval
    q["dt"] = q["span"]
    q["size"] = pd.cut(q["A1"], SIZE_EDGES, labels=SIZE_LABELS)
    q["cell"] = np.floor(q["CenLat"]).astype(int).astype(str) + "_" + np.floor(q["CenLon"]).astype(int).astype(str)
    q["thin"] = q["dV"] / q["Area"]  # km per year, mean elevation change on the product area
    return q


def implied_loss(a1: np.ndarray, dv: np.ndarray, dt: np.ndarray, c: float = C) -> np.ndarray:
    """Rate of area change (km2 per year) that scaling implies from a volume change."""
    inner = np.clip(a1**GAMMA + dv * dt / c, 0, None)
    return (inner ** (1 / GAMMA) - a1) / dt


def rates(d: pd.DataFrame, c: float = C) -> tuple[float, float]:
    """Mapped and implied rate of area change of a group, per cent per year."""
    a1 = d["A1"].to_numpy()
    mapped = 100 * ((d["A2"] - d["A1"]) / d["dt"]).sum() / a1.sum()
    imp = 100 * implied_loss(a1, d["dV"].to_numpy(), d["dt"].to_numpy(), c).sum() / a1.sum()
    return float(mapped), float(imp)


def boot_ratio(d: pd.DataFrame, n: int = N_BOOT) -> tuple[list[float], float]:
    """95% interval of implied over mapped rate from a block bootstrap over 1-degree cells, and the standard error of its log."""
    a1 = d["A1"].to_numpy()
    x = np.column_stack(
        [((d["A2"] - d["A1"]) / d["dt"]).to_numpy(), implied_loss(a1, d["dV"].to_numpy(), d["dt"].to_numpy())]
    )
    cells = pd.DataFrame(x).groupby(d["cell"].to_numpy()).sum().to_numpy()
    rng = np.random.default_rng(SEED)
    k = len(cells)
    r = np.array([(lambda s: s[1] / s[0])(cells[rng.integers(0, k, k)].sum(axis=0)) for _ in range(n)])
    se = float(np.log(r[r > 0]).std()) if (r > 0).any() else float("nan")
    return [round(float(v), 3) for v in np.percentile(r, [2.5, 97.5])], se


def geodetic_error(d: pd.DataFrame) -> dict:
    """Error of the summed volume change of a group, relative, with independent and with fully correlated glacier errors,
    and the implied rate with the volume change of every unit scaled by one such error up and down."""
    tot = abs(d["dV"].sum())
    out = {}
    cases = [("independent", float(np.sqrt((d["err_dV"] ** 2).sum()))), ("correlated", float(d["err_dV"].sum()))]
    reg_err = regional_error_of(d) if REGIONAL_ERR else None
    if reg_err is not None:
        cases.append(("regional", reg_err))
    for name, e in cases:
        rel = e / tot if tot > 0 else np.nan
        lo, hi = (rates(d.assign(dV=d["dV"] * (1 + f)))[1] for f in (-rel, rel))
        out[f"geodetic_error_{name}"] = round(rel, 3)
        out[f"implied_range_{name}"] = [round(lo, 3), round(hi, 3)]
    return out


def log_err(t: pd.DataFrame, col: str, idx: list[str]) -> float:
    return float(np.abs(np.log(t.loc[idx, col] / t.loc[idx, "mapped"])).mean())


def experiment(q: pd.DataFrame) -> dict:
    regs = sorted(r for r, d in q.groupby("region") if len(d) >= MIN_GROUP)
    q = q[q["region"].isin(regs)]
    plain = [r for r in regs if r not in FLAGGED]
    pooled_thin = q["dV"].sum() / q["Area"].sum()
    thin = {r: d["dV"].sum() / d["Area"].sum() for r, d in q.groupby("region")}
    rows = {}
    for r in regs:
        d = q[q["region"] == r]
        o = q[q["region"] != r]
        mapped, imp = rates(d)
        a1, dt = d["A1"].to_numpy(), d["dt"].to_numpy()
        null_pooled = 100 * implied_loss(a1, pooled_thin * d["Area"].to_numpy(), dt).sum() / a1.sum()
        swaps = [100 * implied_loss(a1, thin[s] * d["Area"].to_numpy(), dt).sum() / a1.sum() for s in regs if s != r]
        by_size = o.groupby("size", observed=True).apply(
            lambda x: ((x["A2"] - x["A1"]) / x["dt"]).sum() / x["A1"].sum(), include_groups=False
        )
        null_size = 100 * (d["size"].map(by_size).astype(float) * d["A1"]).sum() / a1.sum()
        rows[r] = {
            "n": int(len(d)),
            "cells": int(d["cell"].nunique()),
            "area_km2": round(float(a1.sum()), 1),
            "median_y1": int(d["y1"].median()),
            "median_y2": int(d["y2"].median()),
            "mapped": round(mapped, 3),
            "implied": round(imp, 3),
            "ratio": round(imp / mapped, 3),
            **dict(zip(("ratio_ci95", "se_log_sampling"), boot_ratio(d))),
            "implied_c_range": [round(rates(d, cc)[1], 3) for cc in C_RANGE],
            "null_pooled_thinning": round(float(null_pooled), 3),
            "null_swapped_thinning": [round(float(min(swaps)), 3), round(float(max(swaps)), 3)],
            "null_swapped_log_error": round(float(np.mean([abs(np.log(s / mapped)) for s in swaps])), 3),
            "null_size_only": round(float(null_size), 3),
            "thinning_m_per_yr": round(1000 * thin[r], 3),
            "share_first_epoch_units": round(float((d["unit_system"] == "first_epoch").mean()), 3),
            "median_late_years": float(d["late_years"].median()),
            "share_more_ice_at_second_date": round(float((d["A2"] > d["A1"]).mean()), 3),
            **geodetic_error(d),
        }
        if (
            "implied_range_regional" in rows[r]
        ):  # total interval: sampling and the regional error of the product, in quadrature on the log scale
            lo, hi = rows[r]["implied_range_regional"]
            half = abs(np.log(hi / lo)) / 2 if lo * hi > 0 else np.nan
            tot = float(np.sqrt(rows[r]["se_log_sampling"] ** 2 + half**2))
            rows[r]["ratio_ci95_total"] = [
                round(float(imp / mapped * np.exp(-1.96 * tot)), 3),
                round(float(imp / mapped * np.exp(1.96 * tot)), 3),
            ]
        rows[r]["se_log_sampling"] = round(rows[r]["se_log_sampling"], 3)
    t = pd.DataFrame(rows).T
    out = {"regions": rows, "flagged": [r for r in FLAGGED if r in regs]}
    for name, idx in (("unflagged", plain), ("all", regs)):
        out[f"mean_abs_log_error_{name}"] = {
            "implied": round(log_err(t.astype({"implied": float, "mapped": float}), "implied", idx), 3),
            "null_pooled_thinning": round(
                log_err(t.astype({"null_pooled_thinning": float, "mapped": float}), "null_pooled_thinning", idx), 3
            ),
            "null_swapped_thinning": round(float(np.mean([rows[r]["null_swapped_log_error"] for r in idx])), 3),
            "null_size_only": round(
                log_err(t.astype({"null_size_only": float, "mapped": float}), "null_size_only", idx), 3
            ),
        }
    out["within_30pct_unflagged"] = int(sum(abs(rows[r]["ratio"] - 1) <= 0.30 for r in plain))
    out["n_unflagged"] = len(plain)
    mapped, imp = rates(q)
    out["pooled"] = {
        "n": int(len(q)),
        "mapped": round(mapped, 3),
        "implied": round(imp, 3),
        "ratio": round(imp / mapped, 3),
        "ratio_ci95": boot_ratio(q)[0],
    }
    # sub-regional groups: second-order region and source inventory
    sub = []
    for (r, o2, src), d in q.groupby(["region", "O2Region", "source"], dropna=False):
        if len(d) >= MIN_SUB:
            mapped, imp = rates(d)
            sub.append(
                {
                    "region": r,
                    "o2": None if pd.isna(o2) else int(o2),
                    "source": src,
                    "n": int(len(d)),
                    "mapped": round(mapped, 3),
                    "implied": round(imp, 3),
                }
            )
    out["subregions"] = sub
    s = pd.DataFrame(sub)
    if len(s) >= 3:
        s = s[(s["mapped"] < 0) & (s["implied"] < 0)]
        out["subregions_summary"] = {
            "groups": int(len(s)),
            "mean_abs_log_error": round(float(np.abs(np.log(s["implied"] / s["mapped"])).mean()), 3),
            "within_30pct": int((np.abs(s["implied"] / s["mapped"] - 1) <= 0.30).sum()),
            "correlation_of_log_rates": round(float(np.corrcoef(np.log(-s["mapped"]), np.log(-s["implied"]))[0, 1]), 3),
        }
    # size classes: pooled, and by region with the nulls of the same size class in the other regions
    out["size_pooled"] = {
        str(k): dict(zip(("mapped", "implied"), (round(v, 3) for v in rates(d))), n=int(len(d)))
        for k, d in q.groupby("size", observed=True)
    }
    cells = []
    for (r, sz), d in q.groupby(["region", "size"], observed=True):
        if len(d) >= 30:
            o = q[(q["size"] == sz) & (q["region"] != r)]
            mapped, imp = rates(d)
            a1, dt = d["A1"].to_numpy(), d["dt"].to_numpy()
            null_thin = (
                100 * implied_loss(a1, (o["dV"].sum() / o["Area"].sum()) * d["Area"].to_numpy(), dt).sum() / a1.sum()
            )
            null_area = 100 * ((o["A2"] - o["A1"]) / o["dt"]).sum() / o["A1"].sum()
            cells.append(
                {
                    "region": r,
                    "size": str(sz),
                    "n": int(len(d)),
                    "mapped": round(mapped, 3),
                    "implied": round(imp, 3),
                    "null_thinning": round(float(null_thin), 3),
                    "null_area_change": round(float(null_area), 3),
                }
            )
    out["size_by_region"] = cells
    cdf = pd.DataFrame(cells)
    for name, d in (("all", cdf), ("unflagged", cdf[~cdf["region"].isin(FLAGGED)])):
        d = d[(d["mapped"] < 0) & (d["implied"] < 0)]
        out[f"size_cells_{name}"] = {
            "cells": int(len(d)),
            **{
                k: round(float(np.abs(np.log(d[k] / d["mapped"])).mean()), 3)
                for k in ("implied", "null_thinning", "null_area_change")
            },
        }
    return out


def main(pairs_csv: Path, out_json: Path, series_dir: Path | None = None, regional_dir: Path | None = None) -> None:
    p = pd.read_csv(pairs_csv, low_memory=False)
    if regional_dir is not None:
        REGIONAL_ERR.update(load_regional_error(regional_dir))
    main_rate = "weighted"
    if series_dir is not None:
        p = attach_matched(p, series_dir)
        main_rate = "matched"
    res = {
        "parameters": {"gamma": GAMMA, "c": C, "c_range": list(C_RANGE), "main_rate": main_rate},
        "main": experiment(prepare(p, rate=main_rate)),
    }
    variants = {
        "geodetic_rate_2000_2019": {"rate": "mean"},
        "clipped_areas": {"area": "clipped", "rate": main_rate},
        "first_epoch_ice_within_10pct_of_product_area": {"fill": (0.9, 1.1), "rate": main_rate},
        "with_vanished_units": {"vanished": True, "rate": main_rate},
    }
    if series_dir is not None:
        variants.update(
            {
                "interval_weighted_decadal_rate": {"rate": "weighted"},
                "interval_from_first_of_january": {"rate": "matched_jan"},
                "clipped_areas_interval_weighted_decadal_rate": {"area": "clipped", "rate": "weighted"},
            }
        )
    res["variants"] = {}
    for name, kw in variants.items():
        e = experiment(prepare(p, **kw))
        res["variants"][name] = {
            "pooled": e["pooled"],
            "mean_abs_log_error_unflagged": e["mean_abs_log_error_unflagged"],
            "within_30pct_unflagged": e["within_30pct_unflagged"],
            "regions": {r: {k: v[k] for k in ("n", "mapped", "implied", "ratio")} for r, v in e["regions"].items()},
        }
    q = prepare(p, rate=main_rate)
    res["variants"]["product_units_not_late"] = (
        lambda e: {
            "pooled": e["pooled"],
            "regions": {r: {k: v[k] for k in ("n", "mapped", "implied", "ratio")} for r, v in e["regions"].items()},
        }
    )(experiment_safe(q[~(q["late_years"] > 2)]))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    m = res["main"]
    print(
        pd.DataFrame(m["regions"])
        .T[
            [
                "n",
                "cells",
                "median_y1",
                "median_y2",
                "mapped",
                "implied",
                "ratio",
                "ratio_ci95",
                "null_pooled_thinning",
                "null_size_only",
                "thinning_m_per_yr",
                "geodetic_error_independent",
                "geodetic_error_correlated",
            ]
            + (["geodetic_error_regional", "ratio_ci95_total"] if REGIONAL_ERR else [])
        ]
        .to_string()
    )
    for k in (
        "mean_abs_log_error_unflagged",
        "mean_abs_log_error_all",
        "within_30pct_unflagged",
        "n_unflagged",
        "pooled",
        "subregions_summary",
        "size_cells_unflagged",
        "size_cells_all",
    ):
        print(k, m.get(k))
    print("size classes pooled:", m["size_pooled"])
    for name, v in res["variants"].items():
        print(
            name,
            "| pooled",
            v["pooled"]["ratio"],
            "| error",
            v.get("mean_abs_log_error_unflagged", {}).get("implied"),
            "| ratios",
            {r[:8]: x["ratio"] for r, x in v["regions"].items()},
        )


def experiment_safe(q: pd.DataFrame) -> dict:
    """The experiment on a subset that may hold fewer regions."""
    return experiment(q) if q.groupby("region").size().ge(MIN_GROUP).sum() >= 2 else {"pooled": {}, "regions": {}}


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]) if len(sys.argv) > 3 else None,
        Path(sys.argv[4]) if len(sys.argv) > 4 else None,
    )
