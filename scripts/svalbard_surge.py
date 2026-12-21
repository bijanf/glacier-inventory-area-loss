"""Svalbard under the surge screen: implied over mapped rate in the four variants of rule V,
without a screen, with screen S1 (surge classes 2 and 3 out) and with screen S2 (classes 1, 2 and 3 out)."""

import pandas as pd

import validate_area_from_volume as v
from paths import WORK

R = WORK
d = v.attach_matched(
    pd.read_csv(R / "evidence/polygon_pairs_added/svalbard_r7.csv", low_memory=False),
    R / "data_external/hugonnet_pergla_series",
)
print(
    "surge classes of all units (count, first-epoch ice km2):",
    {int(k): (int(len(g)), int(round(g.A1.sum()))) for k, g in d.groupby(d.Surging.fillna(9))},
)
out = []
for name, keep in (
    ("no screen", d.Surging.notna() | d.Surging.isna()),
    ("S1: classes 2 and 3 out", ~d.Surging.isin([2, 3])),
    ("S2: classes 1 to 3 out", ~d.Surging.isin([1, 2, 3])),
):
    r = {"screen": name}
    for area in ("assigned", "clipped"):
        for sc, fill in (("screen", (0.7, 1.4)), ("none", (0.0, 1e9))):
            q = v.prepare(d[keep], rate="matched", area=area, fill=fill)
            mm, ii = v.rates(q)
            r[f"{area[:1]}_{sc}"] = round(ii / mm, 2)
            if area == "assigned" and sc == "none":
                r.update(
                    {"n": len(q), "ice_km2": int(round(q.A1.sum())), "mapped": round(mm, 2), "implied": round(ii, 2)}
                )
    out.append(r)
t = pd.DataFrame(out)[["screen", "n", "ice_km2", "mapped", "implied", "a_screen", "a_none", "c_screen", "c_none"]]
print(t.to_string(index=False))
t.to_csv(R / "evidence/polygon_pairs_added/svalbard_surge_screen.csv", index=False)
