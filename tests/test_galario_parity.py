"""
2D single-channel parity test: uvfit.NUFFTEngine vs galario.sampleImage.

Galario is the *de facto* benchmark for 2D continuum visibility modelling
in the sub-mm community (`Tazzari, Beaujean & Testi 2018
<https://academic.oup.com/mnras/article/476/4/4527/4959220>`_). A parity
check against galario on a single channel anchors our 3D spectral-line
transform to a result the community already trusts.

This test is opt-in:

* It uses :func:`pytest.importorskip("galario")` — the file becomes a
  no-op when galario is not installed (CI skips it by design).
* A small :math:`128\\times 128` Gaussian source is transformed at a
  handful of synthetic UV samples in metres.  We assert agreement on
  the real and imaginary parts to ``rtol=1e-3`` at moderate SNR,
  accounting for galario (direct sinc interpolation on the gridded FFT)
  vs uvfit (bilinear interpolation) differing at the ~0.1% level.

Run locally with::

    pip install galario   # or conda install -c conda-forge galario
    pytest tests/test_galario_parity.py -v
"""

from __future__ import annotations

import numpy as np
import pytest


galario = pytest.importorskip("galario", reason="galario not installed; parity test skipped")
# galario exposes a double-precision CPU backend; prefer that for parity
try:
    from galario.double import sampleImage as galario_sampleImage
except ImportError:  # pragma: no cover - environment-specific
    pytest.skip("galario.double.sampleImage unavailable", allow_module_level=True)


from uvfit.nufft import NUFFTEngine  # noqa: E402

_C_LIGHT_MPS = 299_792_458.0


def _gaussian_image(n: int, cell_arcsec: float, sigma_arcsec: float, peak: float = 1.0) -> np.ndarray:
    """Return a centred 2D Gaussian (``ny=nx=n``), Jy/pixel/channel units."""
    ax = (np.arange(n) - n // 2) * cell_arcsec
    xx, yy = np.meshgrid(ax, ax, indexing="xy")
    img = peak * np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma_arcsec ** 2))
    return img.astype(np.float64)


def test_uvfit_matches_galario_on_gaussian():
    """Real/imag parts of V(u,v) match galario to <~1e-3 at moderate baselines."""
    n = 128
    cell_arcsec = 0.1
    sigma_arcsec = 0.3
    nu_hz = 230.0e9

    img = _gaussian_image(n, cell_arcsec, sigma_arcsec, peak=1.0)
    cube = img[None, :, :]  # (n_chan=1, ny, nx)

    rng = np.random.default_rng(7)
    n_bl = 32
    # Baselines in metres: O(100 m) — well within the FFT Nyquist on this grid
    u_m = rng.uniform(-150.0, 150.0, n_bl).astype(np.float64)
    v_m = rng.uniform(-150.0, 150.0, n_bl).astype(np.float64)
    freqs = np.array([nu_hz], dtype=np.float64)

    # ---- uvfit --------------------------------------------------------------
    engine = NUFFTEngine(cell_size=cell_arcsec)
    vis_uvfit = engine.degrid(cube, u_m=u_m, v_m=v_m, freqs=freqs).ravel()

    # ---- galario ------------------------------------------------------------
    # galario samples the FFT of a 2D image at (u, v) in wavelengths.
    # duv (metres-per-FFT-cell in uv plane) is NOT an input for sampleImage;
    # the pixel size is what enters the transform.  See galario docs:
    #   https://mtazzari.github.io/galario/py_api.html#galario.double.sampleImage
    # `dxy` is the pixel size in radians, (u, v) in units of wavelengths.
    dxy_rad = cell_arcsec * np.pi / (180.0 * 3600.0)
    u_lam = (u_m * nu_hz / _C_LIGHT_MPS).astype(np.float64)
    v_lam = (v_m * nu_hz / _C_LIGHT_MPS).astype(np.float64)
    # dRA = dDec = 0 (source on phase centre). galario wants `dxy` as pixel
    # size in radians; no phase shift requested.
    vis_galario = galario_sampleImage(
        img, dxy_rad, u_lam, v_lam, dRA=0.0, dDec=0.0,
    )

    # The Gaussian's analytic peak of |V(0,0)| is the total flux in Jy. Check
    # the *same* quantity matches between the two codes; accept small
    # interpolation-scheme differences at finite q.
    np.testing.assert_allclose(
        vis_uvfit.real, vis_galario.real, rtol=1e-3, atol=1e-4,
        err_msg="Real part disagrees with galario.sampleImage",
    )
    np.testing.assert_allclose(
        vis_uvfit.imag, vis_galario.imag, rtol=1e-3, atol=1e-4,
        err_msg="Imag part disagrees with galario.sampleImage",
    )


def test_uvfit_matches_galario_with_phase_offset():
    """Fourier phase ramp (dx, dy) in uvfit agrees with galario dRA, dDec."""
    n = 128
    cell_arcsec = 0.1
    sigma_arcsec = 0.3
    nu_hz = 230.0e9
    dx_arcsec = 0.25
    dy_arcsec = -0.15

    img = _gaussian_image(n, cell_arcsec, sigma_arcsec, peak=1.0)
    cube = img[None, :, :]

    rng = np.random.default_rng(11)
    n_bl = 24
    u_m = rng.uniform(-120.0, 120.0, n_bl).astype(np.float64)
    v_m = rng.uniform(-120.0, 120.0, n_bl).astype(np.float64)
    freqs = np.array([nu_hz], dtype=np.float64)

    engine = NUFFTEngine(cell_size=cell_arcsec)
    vis_uvfit = engine.degrid(
        cube, u_m=u_m, v_m=v_m, freqs=freqs,
        phase_shift_arcsec=(dx_arcsec, dy_arcsec),
    ).ravel()

    dxy_rad = cell_arcsec * np.pi / (180.0 * 3600.0)
    u_lam = (u_m * nu_hz / _C_LIGHT_MPS).astype(np.float64)
    v_lam = (v_m * nu_hz / _C_LIGHT_MPS).astype(np.float64)
    # galario uses dRA, dDec in radians.  Sign convention: galario applies
    # V' = V * exp(2πi (u·dRA + v·dDec)); uvfit applies V' = V * exp(-2πi
    # (u·dl + v·dm)).  To match uvfit's (dx, dy) we pass -dx, -dy.
    dra_rad = -dx_arcsec * np.pi / (180.0 * 3600.0)
    ddec_rad = -dy_arcsec * np.pi / (180.0 * 3600.0)
    vis_galario = galario_sampleImage(
        img, dxy_rad, u_lam, v_lam, dRA=dra_rad, dDec=ddec_rad,
    )

    np.testing.assert_allclose(
        vis_uvfit.real, vis_galario.real, rtol=2e-3, atol=1e-4,
        err_msg="Real part disagrees with galario after phase offset",
    )
    np.testing.assert_allclose(
        vis_uvfit.imag, vis_galario.imag, rtol=2e-3, atol=1e-4,
        err_msg="Imag part disagrees with galario after phase offset",
    )
