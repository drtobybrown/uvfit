"""NUFFT / degridding engine for uvfit.

Transforms a 3D image cube into model visibilities at arbitrary baselines
``(u_m, v_m)`` (metres) sampled per channel frequency.  For each channel
``c`` with frequency :math:`\\nu_c`, the cube's 2D FFT is sampled at
:math:`(u_\\lambda, v_\\lambda)_c = (u_m, v_m)\\,\\nu_c/c`, i.e. the
physically correct wavelength-dependent spatial frequency.

Convention (locked and asserted):

* Cube axis ordering is ``(n_chan, ny, nx)``.
* Array-x increasing corresponds to **+l (East)**, array-y increasing
  to **+m (North)** — matches galario ``origin='upper'`` and CASA UVW.
* Cube is in **Jy / pixel / channel** (KinMS ``normalise_cube``
  convention). The FFT is *not* multiplied by pixel solid angle; for a
  cube whose channel sum is ``F`` Jy, ``|V(0,0)| = F``.

Precision (Plan Section D):

* Cube, baselines, weights and interpolation work arrays are kept in the
  precision of the input cube (``float32`` by default, ``float64`` when
  ``precision="double"`` is explicitly requested by the model).
* Scalar unit conversions (``cell_rad``, ``ν/c``, ``arcsec_to_rad``)
  are computed in float64 and cast once at the boundary — a float64
  guardrail that costs nothing and avoids ULP-level phase bias.
* The output visibilities follow the cube: ``complex64`` for float32
  cubes, ``complex128`` otherwise.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

_C_LIGHT_MPS = np.float64(299_792_458.0)  # exact SI, float64 guardrail
_PI = np.float64(np.pi)


def _arcsec_to_rad(arcsec: float) -> np.float64:
    """Scalar arcsec → rad conversion in float64 (plan guardrail).

    The ``π/(180·3600)`` constant and the per-fit scalar offset are
    precomputed in float64 so each phase ramp uses a single, round-once
    constant rather than amplifying ULP error across every row.
    """
    return np.float64(arcsec) * _PI / (np.float64(180.0) * np.float64(3600.0))


class NUFFTEngine:
    """Degrid a 3D cube to model visibilities at metres baselines.

    Parameters
    ----------
    cell_size : float
        Image pixel size in arcseconds (same in x and y).
    """

    def __init__(self, cell_size: float):
        self._cell_size = float(cell_size)

    def degrid(
        self,
        cube: np.ndarray,
        u_m: np.ndarray,
        v_m: np.ndarray,
        freqs: np.ndarray,
        phase_shift_arcsec: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """Compute model visibilities from ``cube`` at baselines ``(u_m, v_m)``.

        Parameters
        ----------
        cube : ndarray, shape ``(n_chan, ny, nx)``
            Image cube in Jy per pixel per channel, centred at image centre.
        u_m, v_m : ndarray, shape ``(n_baseline,)``
            Baseline components in metres (frequency-independent).
        freqs : ndarray, shape ``(n_chan,)``
            Channel centre frequencies in Hz. ``len(freqs)`` must equal
            ``cube.shape[0]`` — raises ``ValueError`` otherwise.
        phase_shift_arcsec : tuple ``(dx, dy)``, optional
            Per-channel phase ramp applied after degridding, equivalent to
            shifting the model image by ``(dx, dy)`` arcseconds.

        Returns
        -------
        model_vis : ndarray, shape ``(n_baseline, n_chan)``, complex
            ``complex64`` if ``cube.dtype == float32`` else ``complex128``.
        """
        n_chan, ny, nx = cube.shape
        if freqs.shape[0] != n_chan:
            raise ValueError(
                f"freqs length {freqs.shape[0]} does not match cube channels {n_chan}"
            )
        n_bl = u_m.shape[0]

        # Respect the cube's precision end-to-end. The cube is the single
        # "precision source of truth" inside the hot path — baselines are
        # cast to match so the interpolator does not silently upcast.
        if cube.dtype == np.float32:
            fdtype, cdtype = np.float32, np.complex64
        else:
            fdtype, cdtype = np.float64, np.complex128

        # Scalar unit conversions in float64, cast once at the boundary.
        cell_rad = np.float64(self._cell_size) * _PI / (np.float64(180.0) * np.float64(3600.0))
        # FFT grid (wavelengths, cycles per radian on the sky). Kept in
        # fdtype because RegularGridInterpolator needs matching dtypes to
        # stay in single precision throughout.
        u_grid = np.fft.fftshift(np.fft.fftfreq(nx, d=cell_rad)).astype(fdtype)
        v_grid = np.fft.fftshift(np.fft.fftfreq(ny, d=cell_rad)).astype(fdtype)

        model_vis = np.empty((n_bl, n_chan), dtype=cdtype)

        # Baselines in the engine precision; per-channel scale is a scalar
        # computed in float64 then cast.
        u_m_eng = np.ascontiguousarray(u_m, dtype=fdtype)
        v_m_eng = np.ascontiguousarray(v_m, dtype=fdtype)
        freqs64 = np.asarray(freqs, dtype=np.float64)

        if phase_shift_arcsec is not None:
            dx_a, dy_a = phase_shift_arcsec
            dx_rad = fdtype(_arcsec_to_rad(float(dx_a)))
            dy_rad = fdtype(_arcsec_to_rad(float(dy_a)))
            apply_phase = bool(float(dx_a) != 0.0 or float(dy_a) != 0.0)
        else:
            dx_rad = fdtype(0.0)
            dy_rad = fdtype(0.0)
            apply_phase = False

        two_pi = fdtype(2.0 * float(_PI))

        for ch in range(n_chan):
            # Per-channel spatial-frequency scaling: compute ν/c in
            # float64 (scalar) then multiply the engine-precision u_m/v_m.
            scale = fdtype(freqs64[ch] / _C_LIGHT_MPS)
            u_lam = u_m_eng * scale
            v_lam = v_m_eng * scale

            # np.fft.fft2 of a float32 array returns complex64 (numpy>=1.17).
            ft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(cube[ch])))
            # Belt-and-braces: enforce the per-precision complex dtype.
            if ft.dtype != cdtype:
                ft = ft.astype(cdtype, copy=False)

            interp_re = RegularGridInterpolator(
                (v_grid, u_grid),
                ft.real,
                method="linear",
                bounds_error=False,
                fill_value=fdtype(0.0),
            )
            interp_im = RegularGridInterpolator(
                (v_grid, u_grid),
                ft.imag,
                method="linear",
                bounds_error=False,
                fill_value=fdtype(0.0),
            )
            points = np.stack([v_lam, u_lam], axis=-1)
            re = interp_re(points).astype(fdtype, copy=False)
            im = interp_im(points).astype(fdtype, copy=False)

            # Assemble the complex vector in cdtype without triggering a
            # Python-complex (complex128) upcast.
            vis_ch = np.empty(re.shape, dtype=cdtype)
            vis_ch.real = re
            vis_ch.imag = im

            if apply_phase:
                phase = -two_pi * (u_lam * dx_rad + v_lam * dy_rad)
                # cos/sin stay in fdtype; the complex assembly stays in cdtype.
                phase_ramp = np.empty(phase.shape, dtype=cdtype)
                phase_ramp.real = np.cos(phase)
                phase_ramp.imag = np.sin(phase)
                vis_ch *= phase_ramp

            model_vis[:, ch] = vis_ch

        return model_vis
