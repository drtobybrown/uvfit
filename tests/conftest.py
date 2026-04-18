"""Shared pytest fixtures for uvfit tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from uvfit.nufft import NUFFTEngine
from uvfit.uvdataset import UVDataset


_C_LIGHT_MPS = 299_792_458.0


def make_mock_cube(
    nx: int = 32,
    ny: int = 32,
    n_chan: int = 16,
    cell_size: float = 0.5,
    x0: float = 0.0,
    y0: float = 0.0,
    total_flux_jy: float = 1.0,
    fwhm_spatial: float = 2.0,
    fwhm_spectral: float = 4.0,
    v0_chan: float = 8.0,
    precision: str = "single",
) -> np.ndarray:
    """Build a 3D Gaussian cube in Jy per pixel per channel (sum = total_flux_jy).

    Returned dtype follows ``precision`` (``float32`` by default) so the
    whole test pipeline exercises the canonical single-precision path.
    """
    sigma_s = fwhm_spatial / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_v = fwhm_spectral / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    # Build in float64 then cast once — the "cast once at the boundary"
    # rule applies to mock-data factories too.
    x = (np.arange(nx) - nx // 2) * cell_size
    y = (np.arange(ny) - ny // 2) * cell_size
    xx, yy = np.meshgrid(x, y)

    spatial = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * sigma_s**2))
    channels = np.arange(n_chan, dtype=np.float64)
    spectral = np.exp(-((channels - v0_chan) ** 2) / (2.0 * sigma_v**2))

    cube = spatial[None, :, :] * spectral[:, None, None]
    cube *= total_flux_jy / cube.sum()
    out_dtype = np.float32 if precision == "single" else np.float64
    return cube.astype(out_dtype, copy=False)


def make_mock_uvdata(
    cube: np.ndarray,
    cell_size: float = 0.5,
    n_baselines: int = 200,
    noise_sigma: float = 1e-4,
    seed: int = 42,
    frac_bw: float = 1e-3,
    precision: str = "single",
) -> UVDataset:
    """Simulate visibilities via ``NUFFTEngine`` (single source of truth)."""
    rng = np.random.default_rng(seed)
    n_chan, ny, nx = cube.shape

    nu_center = 230.538e9
    freqs = np.linspace(
        nu_center * (1.0 - frac_bw / 2.0),
        nu_center * (1.0 + frac_bw / 2.0),
        n_chan,
    )

    cell_rad = cell_size * np.pi / (180.0 * 3600.0)
    u_lam_max = 0.4 / cell_rad
    max_baseline_m = u_lam_max * _C_LIGHT_MPS / freqs.max()
    u_m = rng.uniform(-max_baseline_m, max_baseline_m, n_baselines)
    v_m = rng.uniform(-max_baseline_m, max_baseline_m, n_baselines)

    engine = NUFFTEngine(cell_size=cell_size)
    vis_clean = engine.degrid(cube, u_m, v_m, freqs)

    noise = noise_sigma * (
        rng.standard_normal(vis_clean.shape) + 1j * rng.standard_normal(vis_clean.shape)
    )
    vis = vis_clean + noise
    weights = np.full(vis.shape, 1.0 / noise_sigma**2, dtype=np.float64)

    return UVDataset.from_mock(
        u_m=u_m, v_m=v_m, vis=vis, weights=weights, freqs=freqs, precision=precision,
    )


@pytest.fixture
def cell_size():
    return 0.5


@pytest.fixture
def mock_cube(cell_size):
    return make_mock_cube(cell_size=cell_size)


@pytest.fixture
def mock_uvdata(mock_cube, cell_size):
    return make_mock_uvdata(mock_cube, cell_size=cell_size)


@pytest.fixture
def truth_params():
    return {
        "x0": 0.0,
        "y0": 0.0,
        "fwhm_spatial": 2.0,
        "fwhm_spectral": 4.0,
        "v0_chan": 8.0,
        "total_flux_jy": 1.0,
    }
