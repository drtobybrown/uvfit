# UV + image conventions (uvfit)

Single page of conventions shared by `uvfit`, `ms2uvfit`, and `uvkin`.
Every fit depends on these being consistent; changes here must be
regression-tested against `tests/test_wideband_trace.py` and the
`docs/diagnostics/` scripts.

## Baselines and frequencies

- `u_m, v_m`: baseline components in **metres**, per baseline
  (frequency-independent).
- `freqs`: channel centre frequencies in **Hz**.
- Spatial frequency in wavelengths at channel `c`:
  `(u_λ, v_λ)_c = (u_m, v_m) · ν_c / c`, where
  `c = 299 792 458 m/s`.

There is **one** canonical schema everywhere: `u_m`, `v_m`, `freqs`.
No "wavelengths at reference frequency" field exists; any code that
needs `u_λ` derives it from `u_m` and `freqs`.

## Visibility sign and image orientation

`V(u, v) = ∫ I(l, m) e^(-2πi (u l + v m)) dl dm`

- `l` increases East (toward +RA).  Array index `x` increasing ↔ `l`
  increasing, i.e. galario `origin='upper'` / CASA UVW / standard sky
  convention.
- `m` increases North (toward +Dec).  Array index `y` increasing ↔ `m`
  increasing.
- `ifftshift + fft2` places the FFT origin at image index `(N//2,
  N//2)` for even `N`.  Pixel `(i, j)` sits at sky offset
  `((i - N//2) · cell_rad, (j - N//2) · cell_rad)`; no half-pixel
  offset is used anywhere.

`NUFFTEngine` asserts this by construction (see
`docs/diagnostics/orientation.py`).

## Cube units and FFT normalisation

Cubes are **Jy per pixel per channel** (KinMS `normalise_cube`
convention).  `NUFFTEngine.degrid` computes
`fftshift(fft2(ifftshift(cube[c])))` with **no** pixel-solid-angle
factor; for any cube whose channel sum is `F` Jy, `|V(0,0)| = F`.  A
unit flux test enforces this
(`tests/test_nufft.py::test_unit_flux_point_source`).

## Phase-centre shift

`dx, dy` are phase-centre offsets in arcseconds, applied in the
Fourier domain:

`V'(u, v)_c = V(u, v)_c · exp(-2π i · (u_λ_c · Δl + v_λ_c · Δm))`

with `Δl = dx · π / (180 · 3600)` and likewise for `Δm`.  The same
phase ramp is used by `uvfit.Fitter._objective` and by uvkin's
`apply_phase_center_shift`; `dx, dy` are MCMC parameters of
`KinMSModel` and `gNFWKinMSModel`.

## Precision contract

Storage + arithmetic are **float32 / complex64** by default.  Two
float64 guardrails are kept:

- χ² accumulation: the final sum in `VisibilityLikelihood.chi_squared`
  is `.sum(dtype=float64)` and returns a Python `float`.
- Scalar unit conversions (`nu_c/c`, `arcsec_to_rad`, `π`) are
  computed in float64 and cast to float32 afterwards.

`UVDataset` stores `u_m, v_m, weights` as float32 and `vis_data` as
complex64 by default (`precision="single"`).  `precision="double"` is
available for debugging only.

## Channel alignment

`NUFFTEngine.degrid` requires `len(freqs) == cube.shape[0]` and raises
`ValueError` on mismatch.  The corresponding check on the data side
(`tests/test_wideband_trace.py::test_same_u_m_different_nu_yields_different_visibilities`)
exercises per-channel spatial-frequency scaling.
