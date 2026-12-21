"""Tests of the overlay of outlines on fixed glacier units."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from overlay_outline_epochs import epoch_on_units, ice_parts

CRS = "+proj=laea +lat_0=46 +lon_0=8 +datum=WGS84 +units=m +no_defs"


def frame(geoms, **cols):
    return gpd.GeoDataFrame(cols, geometry=gpd.GeoSeries(geoms, crs=CRS))


def test_rock_is_removed_from_the_ice():
    glac = frame([box(0, 0, 1000, 1000)])
    rock = frame([box(400, 400, 600, 600)])
    parts = ice_parts(glac, rock)
    assert parts.geometry.area.sum() == pytest.approx(1e6 - 4e4)
    assert ice_parts(glac, rock, subtract_rock=False).geometry.area.sum() == pytest.approx(1e6)


def test_ice_inside_and_near_units_adds_up():
    units = frame([box(0, 0, 1000, 1000), box(2000, 0, 3000, 1000)], uid=["a", "b"])
    # one outline covers unit a and reaches 100 m beyond it; a second lies far from both units
    glac = frame(
        [box(0, 0, 1100, 1000), box(10000, 0, 10500, 500)],
        year=[2005, 2005],
        subm_id=[1, 1],
    )
    rock = frame([])
    table, totals = epoch_on_units(units, glac, rock, assign_dist=200.0)
    t = table.set_index("uid")
    assert t.loc["a", "clip"] == pytest.approx(1.0)
    assert t.loc["a", "extra"] == pytest.approx(0.1)
    assert t.loc["b", "clip"] == pytest.approx(0.0)
    assert totals["total_ice"] == pytest.approx(1.1 + 0.25)
    assert totals["unassigned"] == pytest.approx(0.25)
    assert totals["inside_units"] + totals["assigned_outside"] + totals["unassigned"] == pytest.approx(
        totals["total_ice"]
    )
    assert pd.isna(t.loc["b", "year"])
    assert t.loc["a", "year"] == pytest.approx(2005)
