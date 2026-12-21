"""Tests of the volume-area scaling and the rates of area change."""

import numpy as np
import pandas as pd
import pytest

import validate_area_from_volume as v


def test_no_volume_change_gives_no_area_change():
    a1 = np.array([0.5, 2.0, 30.0])
    out = v.implied_loss(a1, np.zeros(3), np.full(3, 10.0))
    np.testing.assert_allclose(out, 0.0, atol=1e-12)


def test_volume_loss_gives_area_loss_that_scales_back():
    a1, dv, dt = np.array([1.0, 10.0]), np.array([-0.002, -0.05]), np.array([15.0, 15.0])
    da = v.implied_loss(a1, dv, dt)
    assert (da < 0).all()
    # V = c A^gamma before and after the interval
    a2 = a1 + da * dt
    np.testing.assert_allclose(v.C * a2**v.GAMMA - v.C * a1**v.GAMMA, dv * dt, rtol=1e-10)


def test_glacier_that_loses_all_ice_does_not_go_negative():
    a1 = np.array([1.0])
    da = v.implied_loss(a1, np.array([-1.0]), np.array([10.0]))
    np.testing.assert_allclose(a1 + da * 10.0, 0.0, atol=1e-12)


def test_rates_are_area_weighted_percent_per_year():
    d = pd.DataFrame({"A1": [2.0, 8.0], "A2": [1.8, 7.0], "dt": [10.0, 10.0], "dV": [0.0, 0.0]})
    mapped, implied = v.rates(d)
    assert mapped == pytest.approx(100 * (-0.02 - 0.1) / 10.0)
    assert implied == pytest.approx(0.0)


def test_block_bootstrap_is_reproducible():
    rng = np.random.default_rng(1)
    n = 200
    d = pd.DataFrame(
        {
            "A1": rng.uniform(0.5, 5.0, n),
            "dt": 15.0,
            "cell": rng.integers(0, 20, n).astype(str),
        }
    )
    d["A2"] = d["A1"] * rng.uniform(0.7, 0.95, n)
    d["dV"] = -0.001 * d["A1"]
    first = v.boot_ratio(d, n=200)
    second = v.boot_ratio(d, n=200)
    assert first == second
    lo, hi = first[0]
    assert 0 < lo <= hi
