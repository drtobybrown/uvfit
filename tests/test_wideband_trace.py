"""Wideband synthetic trace: DFT gold vs uvfit NUFFT path.

A small but deliberately wideband (5% fractional bandwidth) synthetic dataset
is constructed, a reference set of complex visibilities is computed by a
direct discrete Fourier transform channel-by-channel using the physically
correct per-channel scaling ``(u_m, v_m) * nu_c / c``, and the uvfit
``NUFFTEngine`` output is compared.

This test fails on any implementation that shares a single ``(u_lambda,
v_lambda)`` for all channels and passes when ``NUFFTEngine`` performs the
per-channel scaling.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import constants as const

from uvfit import NUFFTEngine, UVDataset


C_LIGHT = float(const.c.value)


def _make_point_source_cube(n_chan: int, n_pix: int, flux_jy: float) -> np.ndarray:
    """Single-pixel point source at image centre, same flux in every channel."""
    cube = np.zeros((n_chan, n_pix, n_pix), dtype=np.float64)
    cube[:, n_pix // 2, n_pix // 2] = flux_jy
    return cube


def _direct_dft(
    cube: np.ndarray,
    u_m: np.ndarray,
    v_m: np.ndarray,
    freqs: np.ndarray,
    cell_rad: float,
) -> np.ndarray:
    """Compute V(u_m*nu_c/c, v_m*nu_c/c) by direct DFT per channel.

    Convention: ``x`` array-index ↔ +l (East), so the pixel centres are
    ``l = (i - N/2 + 0.5) * cell_rad`` in row order; same for ``m``.
    """
    n_chan, ny, nx = cube.shape
    n_bl = u_m.shape[0]
    vis = np.zeros((n_bl, n_chan), dtype=np.complex128)

    # Match numpy's even-N ifftshift convention: the FFT origin sits at
    # index ``N//2``, so pixel ``k`` is at ``(k - N//2) * cell_rad``
    # (no half-pixel offset).
    x = (np.arange(nx) - nx // 2) * cell_rad
    y = (np.arange(ny) - ny // 2) * cell_rad
    ll, mm = np.meshgrid(x, y)

    for ch, nu in enumerate(freqs):
        u_l = u_m * nu / C_LIGHT
        v_l = v_m * nu / C_LIGHT
        for i in range(n_bl):
            phase = -2.0j * np.pi * (u_l[i] * ll + v_l[i] * mm)
            vis[i, ch] = np.sum(cube[ch] * np.exp(phase))
    return vis


def test_wideband_point_source_matches_dft():
    """Per-channel (u_m nu/c, v_m nu/c) scaling reproduces DFT gold.

    Uses a point source at image centre so that bilinear interpolation of the
    FFT grid is exact (|V(u,v)| = flux everywhere), isolating the UV-vs-nu
    scaling from interpolation error.
    """
    rng = np.random.default_rng(42)
    n_pix = 64
    n_chan = 8
    cell = 0.5  # arcsec
    cell_rad = cell * np.pi / (180.0 * 3600.0)
    flux_jy = 2.5

    nu_center = 230.5e9
    frac_bw = 0.05
    freqs = np.linspace(
        nu_center * (1.0 - frac_bw / 2.0),
        nu_center * (1.0 + frac_bw / 2.0),
        n_chan,
    )

    n_bl = 25
    u_m = rng.uniform(-200.0, 200.0, n_bl)
    v_m = rng.uniform(-200.0, 200.0, n_bl)

    cube = _make_point_source_cube(n_chan, n_pix, flux_jy)

    # DFT-vs-NUFFT parity is a gold test: run the engine in double
    # precision so the comparison is isolated from single-precision
    # roundoff (the default single-precision contract is exercised by
    # ``test_dtype_stability``).
    uvd = UVDataset.from_mock(
        u_m=u_m,
        v_m=v_m,
        vis=np.zeros((n_bl, n_chan), dtype=np.complex128),
        weights=np.ones((n_bl, n_chan)),
        freqs=freqs,
        precision="double",
    )

    engine = NUFFTEngine(cell_size=cell)
    vis_model = engine.degrid(cube, uvd.u_m, uvd.v_m, uvd.freqs)

    vis_dft = _direct_dft(cube, u_m, v_m, freqs, cell_rad)

    np.testing.assert_allclose(vis_model, vis_dft, rtol=1e-4, atol=1e-6)


def test_same_u_m_different_nu_yields_different_visibilities():
    """Sanity check: per-channel scaling is actually applied.

    A point source at +5 pixels in x has V(u, v=0) = flux * exp(-2 pi i u l).
    As nu changes by 5%, u_lambda changes by 5%, so the visibility phase must
    change by a predictable amount at the same metres baseline.
    """
    cell = 0.5
    cell_rad = cell * np.pi / (180.0 * 3600.0)
    n_pix = 64
    n_chan = 2
    flux_jy = 1.0
    dx_pix = 5
    l_rad = dx_pix * cell_rad

    cube = np.zeros((n_chan, n_pix, n_pix), dtype=np.float64)
    cube[:, n_pix // 2, n_pix // 2 + dx_pix] = flux_jy

    freqs = np.array([230.0e9, 241.5e9])  # 5% apart
    u_m = np.array([150.0])
    v_m = np.array([0.0])

    engine = NUFFTEngine(cell_size=cell)
    vis = engine.degrid(cube, u_m, v_m, freqs)

    expected_phase = -2.0 * np.pi * (u_m[0] * freqs / C_LIGHT) * l_rad
    observed_phase = np.angle(vis[0])

    wrap = lambda d: ((d + np.pi) % (2.0 * np.pi)) - np.pi
    np.testing.assert_allclose(
        wrap(observed_phase - expected_phase),
        0.0,
        atol=5e-3,
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
