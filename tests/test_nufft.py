"""Tests for :class:`uvfit.nufft.NUFFTEngine`.

Uses the canonical KinMS-compatible convention: cube is Jy per pixel per
channel, ``NUFFTEngine.degrid(cube, u_m, v_m, freqs)`` returns visibilities
in Jy with per-channel spatial-frequency scaling ``(u_m, v_m) * nu_c / c``.
"""

from __future__ import annotations

import numpy as np
import pytest

from uvfit.nufft import NUFFTEngine

_C_LIGHT_MPS = 299_792_458.0


class TestNUFFTEngine:
    def test_unit_flux_point_source(self):
        """A centered point source with total flux F Jy has |V(0,0)| = F."""
        nx = ny = 32
        n_chan = 4
        cube = np.zeros((n_chan, ny, nx), dtype=np.float64)
        cube[:, ny // 2, nx // 2] = 1.0  # each channel contributes 1 Jy

        engine = NUFFTEngine(cell_size=0.5)
        freqs = np.linspace(230e9, 231e9, n_chan)
        vis = engine.degrid(
            cube,
            u_m=np.array([0.0]),
            v_m=np.array([0.0]),
            freqs=freqs,
        )
        np.testing.assert_allclose(np.abs(vis[0]), 1.0, rtol=1e-6)

    def test_point_source_flat_amplitude(self):
        """A centered point source gives a flat |V(u,v)| equal to its flux."""
        nx = ny = 32
        n_chan = 4
        cell_size = 0.5
        flux_jy = 2.0

        cube = np.zeros((n_chan, ny, nx))
        cube[:, ny // 2, nx // 2] = flux_jy

        rng = np.random.default_rng(123)
        cell_rad = cell_size * np.pi / (180.0 * 3600.0)
        u_lam_max = 0.4 / cell_rad
        nu_mid = 230.5e9
        max_baseline_m = u_lam_max * _C_LIGHT_MPS / nu_mid
        n_bl = 50
        u_m = rng.uniform(-max_baseline_m, max_baseline_m, n_bl)
        v_m = rng.uniform(-max_baseline_m, max_baseline_m, n_bl)
        freqs = np.linspace(230e9, 231e9, n_chan)

        engine = NUFFTEngine(cell_size=cell_size)
        vis = engine.degrid(cube, u_m, v_m, freqs)

        np.testing.assert_allclose(np.abs(vis), flux_jy, rtol=1e-3, atol=1e-4)

    def test_degrid_vs_direct_dft(self):
        """NUFFT output matches direct per-channel DFT of a Gaussian cube."""
        nx = ny = 16
        n_chan = 2
        cell_size = 1.0
        cell_rad = cell_size * np.pi / (180.0 * 3600.0)

        x = (np.arange(nx) - nx // 2) * cell_size
        y = (np.arange(ny) - ny // 2) * cell_size
        xx, yy = np.meshgrid(x, y)
        sigma = 2.0
        image = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
        image /= image.sum()  # 1 Jy per channel sum
        cube = np.stack([image, image * 0.5])  # 0.5 Jy in channel 1

        u_m = np.array([5.0, 30.0, -20.0, 0.0])
        v_m = np.array([10.0, -5.0, 25.0, 0.0])
        freqs = np.array([230e9, 231e9])

        engine = NUFFTEngine(cell_size=cell_size)
        vis = engine.degrid(cube, u_m, v_m, freqs)

        x_rad = x * np.pi / (180.0 * 3600.0)
        y_rad = y * np.pi / (180.0 * 3600.0)
        ll, mm = np.meshgrid(x_rad, y_rad)

        dft = np.zeros((u_m.size, n_chan), dtype=np.complex128)
        for ch, nu in enumerate(freqs):
            u_lam = u_m * nu / _C_LIGHT_MPS
            v_lam = v_m * nu / _C_LIGHT_MPS
            for i in range(u_m.size):
                phase = -2.0 * np.pi * (u_lam[i] * ll + v_lam[i] * mm)
                dft[i, ch] = np.sum(cube[ch] * np.exp(1j * phase))

        # Coarse 16x16 grid + bilinear interpolation imposes a ~15% tolerance;
        # :func:`tests.test_wideband_trace.test_wideband_point_source_matches_dft`
        # is the tight (1e-4) per-point test.
        np.testing.assert_allclose(np.abs(vis), np.abs(dft), rtol=0.15)

    def test_zero_cube_gives_zero_vis(self):
        cube = np.zeros((4, 16, 16))
        u_m = np.array([10.0, 20.0])
        v_m = np.array([15.0, 25.0])
        freqs = np.linspace(230e9, 231e9, 4)

        engine = NUFFTEngine(cell_size=1.0)
        vis = engine.degrid(cube, u_m, v_m, freqs)

        np.testing.assert_allclose(vis, 0.0, atol=1e-15)

    def test_output_shape_and_dtype(self):
        n_bl, n_chan = 30, 8
        cube = np.random.default_rng(0).standard_normal((n_chan, 16, 16)).astype(np.float32)
        u_m = np.random.default_rng(1).uniform(-100, 100, n_bl).astype(np.float32)
        v_m = np.random.default_rng(2).uniform(-100, 100, n_bl).astype(np.float32)
        freqs = np.linspace(230e9, 231e9, n_chan)

        engine = NUFFTEngine(cell_size=1.0)
        vis = engine.degrid(cube, u_m, v_m, freqs)

        assert vis.shape == (n_bl, n_chan)
        assert vis.dtype == np.complex64

    def test_channel_mismatch_raises(self):
        cube = np.zeros((4, 16, 16))
        engine = NUFFTEngine(cell_size=1.0)
        with pytest.raises(ValueError, match="freqs length"):
            engine.degrid(
                cube,
                u_m=np.array([0.0]),
                v_m=np.array([0.0]),
                freqs=np.linspace(230e9, 231e9, 5),
            )
