#!/usr/bin/env python
"""Generate mock 3D visibility data for uvfit testing.

Creates a 3D Gaussian emission cube (Jy per pixel per channel),
simulates visibilities at random (u_m, v_m) metres baselines at each
channel's centre frequency using a direct channel-by-channel FFT +
bilinear interpolation (same convention as ``NUFFTEngine``), then
saves a ``.npz`` that matches the current ``UVDataset`` schema.

Canonical schema (single precision, no compat shim):

    cube         : (n_chan, ny, nx) float32, Jy/pixel/channel
    u_m, v_m     : (n_baseline,) float32, metres
    vis          : (n_baseline, n_chan) complex64, Jy
    weights      : (n_baseline, n_chan) float32, 1/Jy^2
    freqs        : (n_chan,) float64, Hz
    truth_<name> : scalar truth values for tests
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

_C_LIGHT_MPS = 299_792_458.0


def make_gaussian_cube(
    nx: int = 32,
    ny: int = 32,
    n_chan: int = 16,
    cell_size: float = 0.5,
    x0: float = 0.0,
    y0: float = 0.0,
    fwhm_spatial: float = 2.0,
    fwhm_spectral: float = 4.0,
    v0_chan: float = 8.0,
    total_flux_jy: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Build a Gaussian source in Jy/pixel/channel.

    The cube is normalised so that ``cube.sum()`` (channels × pixels) is
    ``total_flux_jy``, i.e. the integrated line flux across the whole
    frequency axis is ``total_flux_jy * n_chan^0`` Jy per channel sum. For
    simplicity the spectral profile is also normalised so that every
    channel's Jy content follows the Gaussian; ``max_chan_flux`` is
    reported in the truth dict.
    """
    sigma_s = fwhm_spatial / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_v = fwhm_spectral / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    x = (np.arange(nx) - nx // 2) * cell_size
    y = (np.arange(ny) - ny // 2) * cell_size
    xx, yy = np.meshgrid(x, y)

    spatial = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * sigma_s**2))
    spatial /= spatial.sum()  # unit sum per channel (Jy per pixel, channel weight below)

    channels = np.arange(n_chan, dtype=np.float64)
    spectral = np.exp(-((channels - v0_chan) ** 2) / (2.0 * sigma_v**2))

    cube = spatial[None, :, :] * spectral[:, None, None]
    cube *= total_flux_jy / cube.sum()  # total cube integral = total_flux_jy

    truth = {
        "x0": x0, "y0": y0,
        "fwhm_spatial": fwhm_spatial,
        "fwhm_spectral": fwhm_spectral,
        "v0_chan": v0_chan,
        "total_flux_jy": total_flux_jy,
        "cell_size": cell_size,
        "nx": nx, "ny": ny, "n_chan": n_chan,
    }
    return cube, truth


def simulate_visibilities(
    cube: np.ndarray,
    cell_size: float,
    freqs: np.ndarray,
    n_baselines: int = 200,
    max_baseline_m: float = 500.0,
    noise_sigma: float = 0.001,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate visibilities at metres baselines using per-channel FFTs."""
    rng = np.random.default_rng(seed)
    n_chan, ny, nx = cube.shape
    cell_rad = cell_size * np.pi / (180.0 * 3600.0)

    u_m = rng.uniform(-max_baseline_m, max_baseline_m, size=n_baselines)
    v_m = rng.uniform(-max_baseline_m, max_baseline_m, size=n_baselines)

    u_grid = np.fft.fftshift(np.fft.fftfreq(nx, d=cell_rad))
    v_grid = np.fft.fftshift(np.fft.fftfreq(ny, d=cell_rad))

    vis = np.zeros((n_baselines, n_chan), dtype=np.complex128)
    for ch, nu in enumerate(freqs):
        u_lam = u_m * nu / _C_LIGHT_MPS
        v_lam = v_m * nu / _C_LIGHT_MPS

        ft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(cube[ch])))

        interp_re = RegularGridInterpolator(
            (v_grid, u_grid), ft.real,
            method="linear", bounds_error=False, fill_value=0.0,
        )
        interp_im = RegularGridInterpolator(
            (v_grid, u_grid), ft.imag,
            method="linear", bounds_error=False, fill_value=0.0,
        )
        points = np.stack([v_lam, u_lam], axis=-1)
        vis[:, ch] = interp_re(points) + 1j * interp_im(points)

    noise = noise_sigma * (
        rng.standard_normal(vis.shape) + 1j * rng.standard_normal(vis.shape)
    )
    vis_noisy = vis + noise
    weights = np.full(vis_noisy.shape, 1.0 / noise_sigma**2, dtype=np.float64)

    return u_m, v_m, vis_noisy, weights


def main() -> None:
    p = argparse.ArgumentParser(description="Generate mock uvfit data")
    p.add_argument("-o", "--output", default="tests/data/mock_data.npz")
    p.add_argument("--nx", type=int, default=32)
    p.add_argument("--ny", type=int, default=32)
    p.add_argument("--nchan", type=int, default=16)
    p.add_argument("--nbl", type=int, default=200)
    p.add_argument("--noise", type=float, default=1e-3)
    p.add_argument("--flux", type=float, default=1.0)
    p.add_argument("--frac-bw", type=float, default=0.01, help="Fractional bandwidth around 230 GHz")
    args = p.parse_args()

    cube, truth = make_gaussian_cube(
        nx=args.nx, ny=args.ny, n_chan=args.nchan, total_flux_jy=args.flux,
    )

    nu0 = 230.538e9
    freqs = np.linspace(
        nu0 * (1.0 - args.frac_bw / 2.0),
        nu0 * (1.0 + args.frac_bw / 2.0),
        args.nchan,
    )

    u_m, v_m, vis, weights = simulate_visibilities(
        cube, truth["cell_size"], freqs,
        n_baselines=args.nbl, noise_sigma=args.noise,
    )

    # Cast once at the boundary so consumers (UVDataset, ms2uvfit loaders)
    # read back the canonical single-precision schema without silently
    # upcasting in the hot path.
    cube = cube.astype(np.float32, copy=False)
    u_m = u_m.astype(np.float32, copy=False)
    v_m = v_m.astype(np.float32, copy=False)
    vis = vis.astype(np.complex64, copy=False)
    weights = weights.astype(np.float32, copy=False)
    freqs = np.asarray(freqs, dtype=np.float64)

    outpath = Path(args.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        outpath,
        cube=cube,
        u_m=u_m, v_m=v_m, vis=vis, weights=weights, freqs=freqs,
        **{f"truth_{k}": v for k, v in truth.items()},
    )
    print(f"Saved to {outpath}")
    print(f"  Cube shape: {cube.shape}  sum={cube.sum():.4f} Jy")
    print(f"  Vis shape : {vis.shape}  max|V|={np.abs(vis).max():.4f}")
    print(f"  Freqs     : {freqs.min()/1e9:.3f}-{freqs.max()/1e9:.3f} GHz")


if __name__ == "__main__":
    main()
