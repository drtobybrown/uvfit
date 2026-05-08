"""gNFWKinMSModel: free vmax/r_scale and parameter surface."""

from __future__ import annotations

import numpy as np
import pytest

from uvfit.forward_model import gNFWKinMSModel


def _small_model(**kwargs):
    radius = np.arange(0.1, 5.0, 0.2, dtype=np.float64)
    sbprof = np.exp(-radius / 2.0)
    defaults = dict(
        vmax=120.0,
        r_scale=2.0,
        radius=radius,
        xs=16,
        ys=16,
        vs=8,
        cell_size_arcsec=1.0,
        channel_width_kms=10.0,
        sbprof=sbprof,
        sbrad=radius,
        precision="single",
    )
    defaults.update(kwargs)
    return gNFWKinMSModel(**defaults)


def test_gnfw_param_names_include_vmax_r_scale():
    m = _small_model()
    names = m.param_names
    assert names[-2:] == ["vmax", "r_scale"]
    assert set(names) == {
        "dx", "dy", "inc", "pa", "flux", "vsys", "gas_sigma", "gamma",
        "vmax", "r_scale",
    }


def test_default_params_match_constructor_seeds():
    m = _small_model(vmax=88.0, r_scale=1.25)
    d = m.default_params
    assert d["vmax"] == pytest.approx(88.0)
    assert d["r_scale"] == pytest.approx(1.25)
    assert d["gamma"] == pytest.approx(0.5)


def test_generate_cube_responds_to_vmax_not_only_constructor():
    pytest.importorskip("kinms")
    m = _small_model(vmax=100.0, r_scale=2.0)
    base = {
        "dx": 0.0,
        "dy": 0.0,
        "inc": 45.0,
        "pa": 10.0,
        "flux": 50.0,
        "vsys": 0.0,
        "gas_sigma": 15.0,
        "gamma": 0.5,
        "vmax": 100.0,
        "r_scale": 2.0,
    }
    c0 = m.generate_cube(base)
    c1 = m.generate_cube({**base, "vmax": 30.0})
    assert c0.shape == c1.shape == (8, 16, 16)
    assert not np.allclose(c0, c1)


def test_emcee_initial_positions_clip_inside_bounds():
    from uvfit.fitter import _emcee_initial_positions

    p0 = np.array([0.0, 5.0])
    names = ["dx", "flux"]
    bounds = {"dx": (-10.0, 10.0), "flux": (1.0, 20.0)}
    rng = np.random.default_rng(0)
    pos = _emcee_initial_positions(
        p0, names, bounds, n_walkers=64, rng=rng, ball_fraction=0.2,
    )
    assert pos.shape == (64, 2)
    assert np.all(pos[:, 0] > -10.0) and np.all(pos[:, 0] < 10.0)
    assert np.all(pos[:, 1] > 1.0) and np.all(pos[:, 1] < 20.0)
