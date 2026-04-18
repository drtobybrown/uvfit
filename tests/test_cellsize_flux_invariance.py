"""Cell-size FFT flux invariance under the Jy/pixel convention.

Two identical Gaussian sources with the same **integrated Jy flux** but
different pixel grids must produce the same zero-spacing visibility and
agree on the UV amplitude profile.

Under the KinMS-compatible convention, the cube stores Jy per pixel
(``sum(cube) == total_flux_jy``), so the *amplitude* of the Gaussian per
pixel is not fixed — it scales with pixel area. The appropriate
cell-size invariance to test is therefore that the total flux (and the
normalised UV amplitude profile) are preserved when ``total_flux_jy``
is held fixed.
"""

from __future__ import annotations

import numpy as np

from uvfit.nufft import NUFFTEngine


def _make_gaussian_cube(
    nx: int,
    ny: int,
    n_chan: int,
    cell_size: float,
    fwhm_arcsec: float = 2.0,
    total_flux_jy: float = 1.0,
) -> np.ndarray:
    """Gaussian source cube, normalised to ``total_flux_jy`` integrated flux."""
    sigma = fwhm_arcsec / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    x = (np.arange(nx) - nx // 2) * cell_size
    y = (np.arange(ny) - ny // 2) * cell_size
    xx, yy = np.meshgrid(x, y)
    image = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    image *= total_flux_jy / image.sum()  # each channel integrates to total_flux_jy
    return np.stack([image] * n_chan)


class TestCellSizeFluxInvariance:
    def test_total_flux_invariant_to_cellsize(self):
        n_chan = 2
        fwhm = 2.0

        configs = [
            {"cell": 0.1, "nx": 128, "ny": 128},
            {"cell": 0.3, "nx": 48, "ny": 48},
        ]
        u_m = np.array([0.0, 50.0, 150.0])
        v_m = np.array([0.0, 0.0, 0.0])
        freqs = np.array([230.538e9, 231.0e9])

        fluxes = []
        for cfg in configs:
            cube = _make_gaussian_cube(
                cfg["nx"], cfg["ny"], n_chan,
                cell_size=cfg["cell"], fwhm_arcsec=fwhm,
                total_flux_jy=1.0,
            )
            engine = NUFFTEngine(cell_size=cfg["cell"])
            vis = engine.degrid(cube, u_m, v_m, freqs)
            fluxes.append(float(np.abs(vis[0, 0])))

        # Both grids integrate to 1 Jy; |V(0,0)| must equal that to ≤ 2%.
        np.testing.assert_allclose(fluxes[0], 1.0, rtol=0.02)
        np.testing.assert_allclose(fluxes[1], 1.0, rtol=0.02)
        np.testing.assert_allclose(
            fluxes[0], fluxes[1], rtol=0.02,
            err_msg=(
                f"Total flux varies with cell size: "
                f"cell=0.1\" → {fluxes[0]:.6e}, cell=0.3\" → {fluxes[1]:.6e}"
            ),
        )

    def test_uv_amplitude_profile_invariant(self):
        n_chan = 1
        configs = [
            {"cell": 0.1, "nx": 128, "ny": 128},
            {"cell": 0.3, "nx": 48, "ny": 48},
        ]
        u_m = np.array([0.0, 30.0, 80.0, 150.0])
        v_m = np.zeros(4)
        freqs = np.array([230.538e9])

        profiles = []
        for cfg in configs:
            cube = _make_gaussian_cube(
                cfg["nx"], cfg["ny"], n_chan,
                cell_size=cfg["cell"], total_flux_jy=1.0,
            )
            engine = NUFFTEngine(cell_size=cfg["cell"])
            vis = engine.degrid(cube, u_m, v_m, freqs)
            profiles.append(np.abs(vis[:, 0]))

        profiles = [p / p[0] for p in profiles]
        # Coarse-grid bilinear interpolation of the FT accounts for up to
        # ~15% amplitude difference between cellsize=0.1" and 0.3" grids.
        np.testing.assert_allclose(profiles[0], profiles[1], rtol=0.15)
