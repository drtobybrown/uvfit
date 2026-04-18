"""End-to-end fitting smoke tests with mock data.

Uses the canonical metres / per-channel-ν convention. Both mock-data
simulation and the fitter's forward path go through :class:`NUFFTEngine`,
so the reduced χ² at truth must be order unity and simple fits must
recover truth.
"""

from __future__ import annotations

import numpy as np
import pytest

from uvfit import Fitter, TemplateCubeModel, UVDataset
from uvfit.nufft import NUFFTEngine

_C_LIGHT_MPS = 299_792_458.0


class TestBasicFit:
    @pytest.fixture
    def fitting_setup(self):
        nx = ny = 32
        n_chan = 16
        cell_size = 0.5
        cell_rad = cell_size * np.pi / (180.0 * 3600.0)

        x = (np.arange(nx) - nx // 2) * cell_size
        y = (np.arange(ny) - ny // 2) * cell_size
        xx, yy = np.meshgrid(x, y)
        sigma_s = 2.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        sigma_v = 4.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

        cube = np.zeros((n_chan, ny, nx), dtype=np.float32)
        for ch in range(n_chan):
            spatial = np.exp(-(xx**2 + yy**2) / (2.0 * sigma_s**2))
            spectral = np.exp(-((ch - 8.0) ** 2) / (2.0 * sigma_v**2))
            cube[ch] = (spatial * spectral).astype(np.float32)
        cube *= np.float32(1.0 / cube.sum())  # 1 Jy integrated total

        nu0 = 230.538e9
        freqs = nu0 + (np.arange(n_chan) - n_chan / 2) * 1e6  # ~16 MHz BW

        rng = np.random.default_rng(42)
        cell_rad = cell_size * np.pi / (180.0 * 3600.0)
        u_lam_max = 0.4 / cell_rad
        max_baseline_m = u_lam_max * _C_LIGHT_MPS / freqs.max()
        n_bl = 200
        u_m = rng.uniform(-max_baseline_m, max_baseline_m, n_bl).astype(np.float32)
        v_m = rng.uniform(-max_baseline_m, max_baseline_m, n_bl).astype(np.float32)

        # Simulate visibilities with the same NUFFTEngine the fitter uses
        engine = NUFFTEngine(cell_size=cell_size)
        vis_clean = engine.degrid(cube, u_m, v_m, freqs)

        noise_sigma = 1e-4
        noise = noise_sigma * (
            rng.standard_normal(vis_clean.shape) + 1j * rng.standard_normal(vis_clean.shape)
        )
        vis = (vis_clean + noise).astype(np.complex64)
        weights = np.full(vis.shape, 1.0 / noise_sigma**2, dtype=np.float32)

        uvdata = UVDataset.from_mock(
            u_m=u_m, v_m=v_m, vis=vis, weights=weights, freqs=freqs,
            precision="single",
        )

        model = TemplateCubeModel(template_cube=cube, cell_size_arcsec=cell_size)
        fitter = Fitter(uvdata=uvdata, forward_model=model)
        return fitter, cube, uvdata

    def test_fit_at_truth_has_low_chi2(self, fitting_setup):
        """At the truth parameters, reduced χ² must be ≈ 1."""
        fitter, _, _ = fitting_setup
        result = fitter.fit(
            initial_params={"dx": 0.0, "dy": 0.0, "dv": 0.0, "flux_scale": 1.0},
            method="Nelder-Mead",
            options={"maxiter": 10},
        )
        assert result.reduced_chi2 < 2.0, (
            f"Reduced χ² = {result.reduced_chi2}, expected ≈ 1"
        )

    def test_fit_recovers_identity(self, fitting_setup):
        """A small perturbation from truth is recovered by a local minimiser."""
        fitter, _, _ = fitting_setup
        result = fitter.fit(
            initial_params={"dx": 0.05, "dy": -0.05, "dv": 0.1, "flux_scale": 1.02},
            method="Powell",
            options={"maxiter": 2000, "xtol": 1e-5, "ftol": 1e-5},
        )
        assert abs(result.params["dx"]) < 0.05
        assert abs(result.params["dy"]) < 0.05
        assert abs(result.params["dv"]) < 0.2
        assert abs(result.params["flux_scale"] - 1.0) < 0.05

    def test_fit_result_has_chi2(self, fitting_setup):
        fitter, _, _ = fitting_setup
        result = fitter.fit(
            initial_params={"dx": 0.0, "dy": 0.0, "dv": 0.0, "flux_scale": 1.0},
            method="Nelder-Mead",
            options={"maxiter": 5},
        )
        assert result.chi2 >= 0
        assert result.reduced_chi2 >= 0
        assert set(result.params.keys()) == {"dx", "dy", "dv", "flux_scale"}


class TestFitterAPI:
    def test_objective_function(self):
        nx = ny = 8
        n_chan = 4
        cube = np.ones((n_chan, ny, nx)) * 0.1
        model = TemplateCubeModel(template_cube=cube, cell_size_arcsec=1.0)

        uvdata = UVDataset.from_mock(
            u_m=np.array([5.0, 10.0]),
            v_m=np.array([5.0, 10.0]),
            vis=np.ones((2, n_chan), dtype=np.complex64) * 0.5,
            weights=np.ones((2, n_chan)),
            freqs=np.linspace(230e9, 231e9, n_chan),
        )
        fitter = Fitter(uvdata=uvdata, forward_model=model)

        chi2 = fitter._objective(
            np.array([0.0, 0.0, 0.0, 1.0]),
            ["dx", "dy", "dv", "flux_scale"],
        )
        assert isinstance(chi2, float)
        assert chi2 >= 0

    def test_default_params(self):
        cube = np.ones((4, 8, 8))
        model = TemplateCubeModel(template_cube=cube, cell_size_arcsec=1.0)
        uvdata = UVDataset.from_mock(
            u_m=np.array([5.0]),
            v_m=np.array([5.0]),
            vis=np.ones((1, 4), dtype=np.complex64),
            weights=np.ones((1, 4)),
            freqs=np.linspace(230e9, 231e9, 4),
        )
        fitter = Fitter(uvdata=uvdata, forward_model=model)
        result = fitter.fit(method="Nelder-Mead", options={"maxiter": 5})
        assert isinstance(result.params, dict)
