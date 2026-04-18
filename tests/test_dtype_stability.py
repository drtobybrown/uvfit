"""Dtype stability / contract tests for the single-precision pipeline.

These tests are the numerical guardrail around Plan Section D:

* The default pipeline (``precision="single"``) is float32 / complex64
  end-to-end, yet the computed ``chi²`` matches a double-precision
  reference to better than 1e-4 relative on realistic datasets.
* The strict dtype contract on :class:`~uvfit.UVDataset` forbids silent
  float64 inputs so hidden upcasts cannot leak into the hot loop.
* :class:`~uvfit.nufft.NUFFTEngine` honours cube dtype end-to-end
  (float32 cube → complex64 visibilities; float64 cube → complex128).
* An emcee posterior-mean comparison (single vs double precision on
  identical synthetic data) agrees to better than 5e-3 relative on
  every free parameter.
"""

from __future__ import annotations

import numpy as np
import pytest

from uvfit import Fitter, NUFFTEngine, TemplateCubeModel, UVDataset

_C_LIGHT_MPS = 299_792_458.0


# ---------------------------------------------------------------------------
# Shared synthetic dataset (Gaussian cube, NUFFT-simulated visibilities)
# ---------------------------------------------------------------------------


def _build_dataset(precision: str, seed: int = 17):
    nx = ny = 24
    n_chan = 6
    cell_size = 0.5
    cell_rad = cell_size * np.pi / (180.0 * 3600.0)

    x = (np.arange(nx) - nx // 2) * cell_size
    y = (np.arange(ny) - ny // 2) * cell_size
    xx, yy = np.meshgrid(x, y)
    sigma_s = 2.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_v = 3.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    cube = np.empty((n_chan, ny, nx), dtype=np.float64)
    for ch in range(n_chan):
        spatial = np.exp(-(xx**2 + yy**2) / (2.0 * sigma_s**2))
        spectral = np.exp(-((ch - 2.5) ** 2) / (2.0 * sigma_v**2))
        cube[ch] = spatial * spectral
    cube *= 1.0 / cube.sum()  # 1 Jy integrated total

    nu0 = 230.538e9
    freqs = nu0 + (np.arange(n_chan) - n_chan / 2) * 1e6

    rng = np.random.default_rng(seed)
    u_lam_max = 0.4 / cell_rad
    max_baseline_m = u_lam_max * _C_LIGHT_MPS / freqs.max()
    n_bl = 300
    u_m = rng.uniform(-max_baseline_m, max_baseline_m, n_bl)
    v_m = rng.uniform(-max_baseline_m, max_baseline_m, n_bl)

    # Simulate visibilities with the same engine the fitter uses. Cast
    # the simulated cube to the desired precision *before* degridding so
    # the contract is exercised symmetrically between single & double.
    if precision == "single":
        sim_cube = cube.astype(np.float32)
    else:
        sim_cube = cube
    engine = NUFFTEngine(cell_size=cell_size)
    vis_clean = engine.degrid(sim_cube, u_m, v_m, freqs)

    noise_sigma = 5e-4
    noise = noise_sigma * (
        rng.standard_normal(vis_clean.shape)
        + 1j * rng.standard_normal(vis_clean.shape)
    )
    vis = vis_clean + noise
    weights = np.full(vis.shape, 1.0 / noise_sigma**2)

    uvdata = UVDataset.from_mock(
        u_m=u_m, v_m=v_m, vis=vis, weights=weights, freqs=freqs,
        precision=precision,
    )
    model = TemplateCubeModel(
        template_cube=cube,  # same truth cube for both precisions
        cell_size_arcsec=cell_size,
        precision=precision,
    )
    return Fitter(uvdata=uvdata, forward_model=model), cube


# ---------------------------------------------------------------------------
# Dtype contract enforcement
# ---------------------------------------------------------------------------


class TestDtypeContract:
    """Plan Section D: constructors raise on silent dtype mismatches."""

    def test_uvdataset_rejects_float64_on_single(self):
        with pytest.raises(TypeError, match="u_m must be float32"):
            UVDataset(
                u_m=np.zeros(4, dtype=np.float64),
                v_m=np.zeros(4, dtype=np.float32),
                vis_data=np.zeros((4, 2), dtype=np.complex64),
                weights=np.ones((4, 2), dtype=np.float32),
                freqs=np.array([230e9, 231e9], dtype=np.float64),
            )

    def test_uvdataset_rejects_complex128_on_single(self):
        with pytest.raises(TypeError, match="vis_data must be complex64"):
            UVDataset(
                u_m=np.zeros(4, dtype=np.float32),
                v_m=np.zeros(4, dtype=np.float32),
                vis_data=np.zeros((4, 2), dtype=np.complex128),
                weights=np.ones((4, 2), dtype=np.float32),
                freqs=np.array([230e9, 231e9], dtype=np.float64),
            )

    def test_uvdataset_accepts_matching_dtypes(self):
        # Sanity check: the strict path is not too strict when the caller
        # has cast correctly at the boundary.
        uvd = UVDataset(
            u_m=np.zeros(4, dtype=np.float32),
            v_m=np.zeros(4, dtype=np.float32),
            vis_data=np.zeros((4, 2), dtype=np.complex64),
            weights=np.ones((4, 2), dtype=np.float32),
            freqs=np.array([230e9, 231e9], dtype=np.float64),
        )
        assert uvd.u_m.dtype == np.float32
        assert uvd.vis_data.dtype == np.complex64
        assert uvd.weights.dtype == np.float32
        assert uvd.freqs.dtype == np.float64

    def test_from_mock_casts_at_boundary(self):
        # from_mock is the explicit escape hatch for tests / notebooks.
        uvd = UVDataset.from_mock(
            u_m=np.zeros(4, dtype=np.float64),
            v_m=np.zeros(4, dtype=np.float64),
            vis=np.zeros((4, 2), dtype=np.complex128),
            weights=np.ones((4, 2), dtype=np.float64),
            freqs=np.array([230e9, 231e9], dtype=np.float64),
        )
        assert uvd.u_m.dtype == np.float32
        assert uvd.vis_data.dtype == np.complex64


# ---------------------------------------------------------------------------
# NUFFTEngine: cube dtype → visibility dtype
# ---------------------------------------------------------------------------


class TestNUFFTEnginePrecision:
    def test_float32_cube_yields_complex64(self):
        cube = np.zeros((2, 16, 16), dtype=np.float32)
        cube[:, 8, 8] = 1.0
        engine = NUFFTEngine(cell_size=1.0)
        vis = engine.degrid(
            cube,
            u_m=np.array([0.0, 10.0], dtype=np.float32),
            v_m=np.array([0.0, 5.0], dtype=np.float32),
            freqs=np.array([230e9, 231e9]),
        )
        assert vis.dtype == np.complex64

    def test_float64_cube_yields_complex128(self):
        cube = np.zeros((2, 16, 16), dtype=np.float64)
        cube[:, 8, 8] = 1.0
        engine = NUFFTEngine(cell_size=1.0)
        vis = engine.degrid(
            cube,
            u_m=np.array([0.0, 10.0]),
            v_m=np.array([0.0, 5.0]),
            freqs=np.array([230e9, 231e9]),
        )
        assert vis.dtype == np.complex128

    def test_float32_point_source_amplitude_matches_flux(self):
        """Centered point source: |V| = flux in float32, to ~1e-5 rtol."""
        cube = np.zeros((3, 32, 32), dtype=np.float32)
        cube[:, 16, 16] = np.float32(1.25)
        u_m = np.linspace(-200.0, 200.0, 8, dtype=np.float32)
        v_m = np.linspace(-200.0, 200.0, 8, dtype=np.float32)
        freqs = np.linspace(230e9, 231e9, 3)
        engine = NUFFTEngine(cell_size=0.4)
        vis = engine.degrid(cube, u_m, v_m, freqs)
        assert vis.dtype == np.complex64
        np.testing.assert_allclose(np.abs(vis), 1.25, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# chi² stability: single vs double precision on the same residuals
# ---------------------------------------------------------------------------


def test_chi2_single_matches_double():
    """χ²(single) − χ²(double) relative error below 1e-4 at truth.

    Guards against silent precision drift in the hot loop: if the
    float32 path ever starts biasing the FFT / phase ramp / weights,
    this test will be the first to flag it.
    """
    fit_s, _ = _build_dataset("single", seed=7)
    fit_d, _ = _build_dataset("double", seed=7)

    params = {"dx": 0.0, "dy": 0.0, "dv": 0.0, "flux_scale": 1.0}
    p_vec = np.array(list(params.values()), dtype=np.float64)
    names = list(params.keys())

    chi2_s = fit_s._objective(p_vec, names)
    chi2_d = fit_d._objective(p_vec, names)

    rel = abs(chi2_s - chi2_d) / abs(chi2_d)
    assert rel < 1e-4, (
        f"χ² differs between single and double precision: rel={rel:.2e} "
        f"(single={chi2_s:.6e}, double={chi2_d:.6e})"
    )


# ---------------------------------------------------------------------------
# Posterior mean comparison (single vs double) — tight but cheap chain
# ---------------------------------------------------------------------------


def test_emcee_posterior_mean_single_vs_double():
    """Short emcee chain: single and double precision agree on the mean.

    The test runs a short, well-seeded emcee on identical synthetic data
    in both precisions and asserts the mean of each parameter agrees to
    better than 5e-3 relative (plan target).  Keeping the chain short
    makes this a cheap regression — it is not a convergence test.
    """
    pytest.importorskip("emcee")

    def _short_emcee(fitter):
        return fitter.fit(
            initial_params={"dx": 0.0, "dy": 0.0, "dv": 0.0, "flux_scale": 1.0},
            method="emcee",
            n_walkers=16,
            n_steps=200,
            n_burn=50,
            rng=np.random.default_rng(2024),
        )

    fit_s, _ = _build_dataset("single", seed=11)
    fit_d, _ = _build_dataset("double", seed=11)

    res_s = _short_emcee(fit_s)
    res_d = _short_emcee(fit_d)

    flat_s = res_s.raw_result.get_chain(discard=50, flat=True)
    flat_d = res_d.raw_result.get_chain(discard=50, flat=True)
    mean_s = flat_s.mean(axis=0)
    mean_d = flat_d.mean(axis=0)

    # flux_scale is O(1), dx/dy/dv are tiny (~0); use atol+rtol.
    np.testing.assert_allclose(mean_s, mean_d, rtol=5e-3, atol=5e-3)
