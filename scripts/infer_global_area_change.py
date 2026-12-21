"""Area change of land-terminating glaciers from 2000 to 2019 inferred from geodetic volume change, with a range from the tested samples.

Every land-terminating glacier of glacier form of the geodetic product is given
the area change that volume and area scaling implies from its volume change
(validate_area_from_volume.implied_loss). The regional sums are set beside the
linear rates that the mass assessments assume. The range of the global sum
comes from the tested samples: the loss of each first-order region is divided
by a ratio of implied to mapped loss drawn at random from the samples of the
wide set, independently for each region, and by a factor common to all regions
(log-normal, standard deviation SHARED_SD, the interval of the pooled ratio).
Variants of this range show what it rests on: without the two samples that
form its tails, without the common factor, with one ratio drawn for all
regions (full dependence between regions), and with the error of the geodetic
survey of each region. The exponent of the scaling relation is varied with the
coefficient kept, and with the coefficient adjusted so that the total volume
stays the same.

Usage:  python infer_global_area_change.py GEODETIC_DIR SAMPLES_CSV OUT_DIR [REGIONAL_DIR]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import validate_area_from_volume as v

# rate of area change that the mass assessments assume for each first-order region, per cent per year (regional series of
# Zemp et al. 2019 as applied by The GlaMBIE Team 2025)
ASSUMED = {
    1: -0.48,
    2: -0.54,
    3: -0.07,
    4: -0.08,
    5: -0.82,
    6: -0.36,
    7: -0.26,
    8: -0.27,
    9: -0.08,
    10: -0.43,
    11: -0.93,
    12: -0.53,
    13: -0.18,
    14: -0.36,
    15: -0.47,
    16: -1.19,
    17: -0.18,
    18: -0.69,
    19: -0.27,
}
OUTSIDE = [5, 19]  # Greenland periphery and the Antarctic: no tested sample enters the sets
YEARS, N_DRAWS, SHARED_SD, SEED = 20.0, 20000, 0.10, 20261113


def product_glaciers(geo: Path) -> pd.DataFrame:
    h = pd.read_csv(geo / "hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide.csv", low_memory=False)
    w = h.pivot(index="rgiid", columns="period", values="dvoldt").rename(
        columns={"2000-01-01_2010-01-01": "v0009", "2000-01-01_2020-01-01": "v0019", "2010-01-01_2020-01-01": "v1019"}
    )
    g = w.join((h[h.period == "2000-01-01_2020-01-01"].set_index("rgiid")["area"] / 1e6).rename("A")).reset_index()
    r = pd.read_csv(geo / "rgi62_stats.csv", low_memory=False)[
        ["RGIId", "CenLon", "CenLat", "O1Region", "O2Region", "Form", "TermType", "Surging"]
    ]
    g = g.merge(r, left_on="rgiid", right_on="RGIId", how="left")
    m12 = g["rgiid"].str.match(
        r"^G\d{6}E\d{5}[NS]$"
    )  # the product keys the Caucasus by the identifier of the glacier database
    g.loc[m12, ["O1Region", "TermType", "Form"]] = [12, 0, 0]
    return g[g.A > 0].copy()


def total(d: pd.DataFrame, c: float = v.C, steps: int = 1) -> float:
    a = d.A.to_numpy()
    if steps == 1:
        return float((v.implied_loss(a, d.v0019.to_numpy() / 1e9, np.full(len(d), YEARS), c) * YEARS).sum())
    a1 = a + v.implied_loss(a, d.v0009.to_numpy() / 1e9, np.full(len(d), 10.0), c) * 10
    a2 = a1 + v.implied_loss(np.clip(a1, 1e-9, None), d.v1019.to_numpy() / 1e9, np.full(len(d), 10.0), c) * 10
    return float((a2 - a).sum())


def total_exponent(d: pd.DataFrame, gamma: float, c: float) -> float:
    """Implied change over 2000 to 2019 with another exponent of the scaling relation."""
    a = d.A.to_numpy()
    return float((np.clip(a**gamma + d.v0019.to_numpy() / 1e9 * YEARS / c, 0, None) ** (1 / gamma) - a).sum())


def main(geo: Path, samples_csv: Path, out: Path, regional: Path | None = None) -> None:
    g = product_glaciers(geo)
    inside = g[~g.O1Region.isin(OUTSIDE) & g.v0019.notna()]
    land = inside[inside.TermType == 0]
    base = land[land.Form == 0].copy()
    base["loss"] = v.implied_loss(base.A.to_numpy(), base.v0019.to_numpy() / 1e9, np.full(len(base), YEARS)) * YEARS
    tot, area = float(base.loss.sum()), float(base.A.sum())
    res = {
        "glaciers": int(len(base)),
        "area_km2": area,
        "loss_km2": tot,
        "loss_pct": 100 * tot / area,
        "share_of_product_area_same_regions": area / float(inside.A.sum()),
        "variants_km2": {
            "scaling coefficient 0.027": total(base, v.C_RANGE[0]),
            "scaling coefficient 0.041": total(base, v.C_RANGE[1]),
            "two decadal steps": total(base, steps=2),
            **{f"exponent {gm}, same coefficient": total_exponent(base, gm, v.C) for gm in (1.25, 1.5)},
            **{
                f"exponent {gm}, same total volume": total_exponent(
                    base, gm, v.C * float((base.A**v.GAMMA).sum() / (base.A**gm).sum())
                )
                for gm in (1.25, 1.5)
            },
            "with ice caps": total(land),
            "without surge-type glaciers": total(base[~base.Surging.isin([1, 2, 3])]),
            "glaciers above 0.5 km2": total(base[base.A > 0.5]),
            "glaciers of 0.5 km2 or less": total(base[base.A <= 0.5]),
        },
        "variants_area_km2": {
            "with ice caps": float(land.A.sum()),
            "without surge-type glaciers": float(base[~base.Surging.isin([1, 2, 3])].A.sum()),
            "glaciers above 0.5 km2": float(base[base.A > 0.5].A.sum()),
            "glaciers of 0.5 km2 or less": float(base[base.A <= 0.5].A.sum()),
        },
    }
    reg = base.groupby("O1Region").agg(n=("A", "size"), area_km2=("A", "sum"), loss_km2=("loss", "sum"))
    reg["region"] = [v.REGION[int(k)] for k in reg.index]
    reg["implied_pct_per_yr"] = 100 * reg.loss_km2 / reg.area_km2 / YEARS
    reg["assumed_pct_per_yr"] = [ASSUMED[int(k)] for k in reg.index]
    reg["share_of_region_area"] = [reg.area_km2[k] / float(g[g.O1Region == k].A.sum()) for k in reg.index]
    reg["assumed_loss_km2"] = reg.assumed_pct_per_yr / 100 * reg.area_km2 * YEARS
    res["assumed_loss_km2_same_glaciers"] = float(reg.assumed_loss_km2.sum())
    res["assumed_loss_pct_same_glaciers"] = 100 * float(reg.assumed_loss_km2.sum()) / area
    # like for like: regions where land-terminating glaciers of glacier form hold at least 90% of the area, so that the assumed rate of all glaciers applies to nearly the same ice
    lf = reg[reg.share_of_region_area >= 0.9]
    f = lf.implied_pct_per_yr / lf.assumed_pct_per_yr
    res["like_for_like"] = {
        "regions": lf.region.tolist(),
        "implied_above_assumed": lf.region[f > 1].tolist(),
        "factor_above_two": lf.region[f > 2].tolist(),
        "implied_below_assumed": lf.region[f < 1].tolist(),
        "implied_loss_km2": float(lf.loss_km2.sum()),
        "assumed_loss_km2": float(lf.assumed_loss_km2.sum()),
        "area_km2": float(lf.area_km2.sum()),
        "factors": {r: round(float(x), 2) for r, x in zip(lf.region, f)},
    }
    # range from the tested samples
    s = pd.read_csv(samples_csv)
    rng = np.random.default_rng(SEED)
    loss = reg.loss_km2.to_numpy()
    # one-sigma error of the volume change of each region as a share of the volume change of its glaciers (largest regional error of the survey)
    survey = None
    if regional is not None:
        err = v.load_regional_error(regional)
        thin = base.groupby("O1Region").apply(
            lambda d: d.v0019.sum() / (d.A.sum() * 1e6), include_groups=False
        )  # metres per year
        survey = np.array([err[f"{int(k):02d}"] / abs(thin[k]) for k in reg.index])
        reg["survey_error_share"] = survey
        res["survey_error_of_the_loss_pct"] = {
            "regions independent": 100 * float(np.sqrt(((loss * survey) ** 2).sum()) / abs(loss.sum())),
            "regions fully dependent": 100 * float((np.abs(loss) * survey).sum() / abs(loss.sum())),
        }

    def draws(ratios, shared_sd=SHARED_SD, one_draw=False, with_survey=False):
        out = np.empty(N_DRAWS)
        for i in range(N_DRAWS):
            rho = ratios[rng.integers(0, len(ratios))] if one_draw else ratios[rng.integers(0, len(ratios), len(loss))]
            x = loss * (1 + survey * rng.normal(0, 1, len(loss))) if with_survey else loss
            out[i] = (x / rho).sum() / np.exp(rng.normal(0, shared_sd) if shared_sd > 0 else 0.0)
        return out

    wide = s.status.isin(["strict", "wide"])
    ranges = {}
    cases = [
        ("wide set, assigned measure", wide, "a_screen", {}),
        ("wide set, clipped measure", wide, "c_screen", {}),
        ("wide set without Svalbard, assigned measure", wide & (s["sample"] != "Svalbard"), "a_screen", {}),
        ("strict set, assigned measure", s.status == "strict", "a_screen", {}),
        ("all samples measured, assigned measure", s.a_screen.notna() & (s.reason != "shown apart"), "a_screen", {}),
        (
            "wide set without Svalbard and the Chandra-Bhaga basin, assigned measure",
            wide & ~s["sample"].isin(["Svalbard", "Chandra-Bhaga basin"]),
            "a_screen",
            {},
        ),
        ("wide set, no factor common to all regions", wide, "a_screen", {"shared_sd": 0.0}),
        ("wide set, one ratio drawn for all regions", wide, "a_screen", {"one_draw": True}),
    ]
    if survey is not None:
        cases.append(("wide set, with the error of the survey", wide, "a_screen", {"with_survey": True}))
    for name, sel, col, kw in cases:
        ratios = s.loc[sel, col].dropna().to_numpy()
        sims = draws(ratios, **kw)
        lo, med, hi = np.percentile(sims, [97.5, 50, 2.5])
        ranges[name] = {
            "samples": int(len(ratios)),
            "loss_km2": [float(lo), float(med), float(hi)],
            "loss_pct": [100 * float(lo) / area, 100 * float(med) / area, 100 * float(hi) / area],
            "mean_of_inverse_ratio": float((1 / ratios).mean()),
        }
        if name == "wide set, assigned measure":
            q = np.percentile(1 / ratios, [25, 75])
            reg["loss_km2_lower_quartile_of_samples"], reg["loss_km2_upper_quartile_of_samples"] = (
                loss * q[0],
                loss * q[1],
            )
    # the same range for the like-for-like regions alone (a generator of its own, so that the ranges above keep their draws)
    rng_lf = np.random.default_rng(SEED + 1)
    ratios_lf = s.loc[wide, "a_screen"].dropna().to_numpy()
    loss_lf = lf.loss_km2.to_numpy()
    sims_lf = np.array(
        [
            (loss_lf / ratios_lf[rng_lf.integers(0, len(ratios_lf), len(loss_lf))]).sum()
            / np.exp(rng_lf.normal(0, SHARED_SD) if SHARED_SD > 0 else 0.0)
            for _ in range(N_DRAWS)
        ]
    )
    res["like_for_like"]["range_from_samples_loss_pct"] = [
        100 * float(x) / float(lf.area_km2.sum()) for x in np.percentile(sims_lf, [97.5, 50, 2.5])
    ]
    # regions that hold no sample of the test
    tested = set(s.loc[wide, "o1"].dropna().astype(int))
    untested = reg[~reg.index.isin(tested)]
    res["regions_without_tested_sample"] = {
        "regions": untested.region.tolist(),
        "share_of_area": float(untested.area_km2.sum() / area),
        "share_of_loss": float(untested.loss_km2.sum() / tot),
    }
    res["like_for_like"]["share_of_area"] = float(lf.area_km2.sum() / area)
    res["like_for_like"]["regions_without_tested_sample"] = [r for r in lf.region if r in set(untested.region)]
    res["range_from_samples"] = ranges
    res["effective_number_of_regions"] = float(1 / ((loss / loss.sum()) ** 2).sum())
    out.mkdir(parents=True, exist_ok=True)
    reg.reset_index().to_csv(out / "global_by_region.csv", index=False)
    (out / "global.json").write_text(json.dumps(res, indent=1))
    pd.set_option("display.width", 250)
    print(
        reg.reset_index()[
            [
                "O1Region",
                "region",
                "n",
                "area_km2",
                "share_of_region_area",
                "implied_pct_per_yr",
                "assumed_pct_per_yr",
                "loss_km2",
                "assumed_loss_km2",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(
        f"\nland-terminating glaciers of glacier form, 17 regions: {len(base)} glaciers, {area:.0f} km2 ({100 * res['share_of_product_area_same_regions']:.0f}% of the product area of these regions); implied change {tot:.0f} km2 = {100 * tot / area:.1f}%"
    )
    print(
        f"the assumed regional rates on the same glaciers: {res['assumed_loss_km2_same_glaciers']:.0f} km2 = {res['assumed_loss_pct_same_glaciers']:.1f}%"
    )
    for k, x in res["variants_km2"].items():
        a = res["variants_area_km2"].get(k, area)
        print(
            f"   {k:30s} {x:9.0f} km2 | {100 * x / a:6.2f}% of {a:8.0f} km2 | {100 * (x / tot - 1):+5.0f}% against the base"
        )
    for k, x in ranges.items():
        print(
            f"   range, {k:40s} ({x['samples']} samples): {x['loss_pct'][0]:.1f} to {x['loss_pct'][2]:.1f}% (median {x['loss_pct'][1]:.1f}%), mean inverse ratio {x['mean_of_inverse_ratio']:.2f}"
        )
    print("effective number of regions in the sum:", round(res["effective_number_of_regions"], 1))
    u = res["regions_without_tested_sample"]
    print(
        f"regions without a sample of the test ({len(u['regions'])}): {u['regions']}; {100 * u['share_of_area']:.0f}% of the area, {100 * u['share_of_loss']:.0f}% of the implied loss"
    )
    if "survey_error_of_the_loss_pct" in res:
        print(
            "error of the survey as a share of the loss, per cent:",
            {k: round(x, 1) for k, x in res["survey_error_of_the_loss_pct"].items()},
        )
    lfr = res["like_for_like"]
    print(
        f"regions with a share of at least 0.9 ({len(lfr['regions'])}): implied above assumed in {len(lfr['implied_above_assumed'])}, by a factor above two in {lfr['factor_above_two']}, below in {lfr['implied_below_assumed']}; "
        f"summed loss {100 * lfr['implied_loss_km2'] / lfr['area_km2']:.1f}% implied against {100 * lfr['assumed_loss_km2'] / lfr['area_km2']:.1f}% assumed of {lfr['area_km2']:.0f} km2; factors {lfr['factors']}"
    )


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
