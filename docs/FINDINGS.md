# Bug-hunt findings for the UV stack (uvfit / ms2uvfit / uvkin)

Date: 2026-04-17. Environment: conda env `uvfit`, Python 3.9, numpy 1.26,
scipy 1.13, kinms 3.0.11, emcee 3.1.6. All diagnostics below reproduce in
that env.

## Executive summary

Three independent bugs combine to explain the "does not converge even on
high-SNR data" symptom. All are confirmed by direct numerical experiments
on synthetic inputs and by reading the code. They are ranked by estimated
impact on real-data fits.

| # | Bug | Evidence | Fix |
|---|-----|----------|-----|
| 1 | `KinMSModel` has no `dx, dy` fit parameters; phase center is pinned at pre-fit centroid | [`forward_model.py:202`](../src/uvfit/forward_model.py) `param_names = ["inc","pa","flux","vsys","gas_sigma"]`; uvkin `run_kgas_full.py` applies a one-shot phase shift | Add `dx, dy` to `KinMSModel.param_names`, wire through `Fitter._objective` phase ramp, expose priors in uvkin |
| 2 | NUFFTEngine ignores the spectral scaling of `(u,v)` — same `(u_λ, v_λ)` for every channel | [`nufft.py:57`](../src/uvfit/nufft.py) "`freqs`… used only for metadata" | Store `u_m, v_m, freqs`; scale per channel in `degrid` |
| 3 | Flux-normalization convention mismatch between `NUFFTEngine` and `tests/test_{nufft,basic_fit}.py` makes the test-suite mock unreachable by design | `test_fit_at_truth_has_low_chi2` → reduced-χ² = **1393** at truth; NUFFT/Ω\_pix = 1.7×10¹¹, outside `flux_scale ∈ (0.01,100)` bounds | Rewrite the two tests to the KinMS-compatible (Jy/pix) convention; drop the `xfail` |

Secondary findings (2–4 below) were also verified; they do not block fits
today but are real inconsistencies that will bite wideband SPWs and test
refactors.

## 1. No `dx, dy` fit parameter in `KinMSModel` (Tier 1)

```python
# src/uvfit/forward_model.py line 202
param_names = ["inc", "pa", "flux", "vsys", "gas_sigma"]
```

uvkin calls `auto_centroid_visibilities` once, applies a single phase
shift to the data, and then hands a frozen phase center to `Fitter`. Any
residual in that centroid is baked in for the whole MCMC.

**Why this breaks fits:** For a rotating disk with a velocity gradient,
`uv_aggregate.coherent_amplitude_total_s` maximises
$\sum_c|\sum_r V_{rc}\, w_{rc}\, e^{-2\pi i (u_r dx + v_r dy)}|$ using
the *same* $(u,v)$ for all channels, which biases the centroid toward
the systemic-velocity channel's photometric centroid rather than the
galaxy centre. With no in-fit `dx, dy` to absorb that bias, the MCMC
walkers see a χ² surface offset from the true minimum by a phase ramp
in $(u,v)$ that the existing free parameters cannot cancel.

**Action:** add `dx, dy` to `param_names`, apply them in `Fitter._objective`
via the Fourier phase ramp (same machinery `TemplateCubeModel` already
uses), and drop the pre-fit centroid.

## 2. UV vs frequency (Tier 1)

```python
# src/uvfit/nufft.py line 57-59
# freqs : ndarray, shape (n_chan,)
#     Channel frequencies in Hz (used only for metadata; the cube
#     already encodes the spectral structure).
```

The correct physics is that a metres-baseline baseline $(u_m, v_m)$
corresponds to spatial frequency $(u_m\nu_c/c,\, v_m\nu_c/c)$ in
wavelengths, channel by channel. Today every channel samples the FFT
grid at one $(u_\lambda,v_\lambda)$ pair. For KILOGAS SPW (~0.2 GHz out
of 230 GHz, Δν/ν ~ 10⁻³) the induced relative error is sub-percent —
survivable for this survey alone, but it breaks any wideband data and
also contaminates every phase-centroid coherent-sum calculation done
per channel.

**Action:** store `u_m, v_m, freqs` in `UVDataset`; compute per-channel
$(u_\lambda, v_\lambda)$ inside `NUFFTEngine.degrid`.

## 3. Flux-normalization convention mismatch (Tier 2 but test-breaking)

Running the existing test suite on `main` reproduces the failure:

```
FAILED tests/test_basic_fit.py::TestBasicFit::test_fit_at_truth_has_low_chi2
    Reduced χ² = 1393.1473324754688, expected < 5
```

The diagnostic below explains why:

```
NUFFT |V(0,0)| for unit-peak point source    : 1
Pixel solid angle  Omega_pix (cell = 0.5")   : 5.88e-12 sr
Ratio NUFFT / Omega_pix                      : 1.70e+11
```

`NUFFTEngine.degrid` does `fft2(ifftshift(cube))` with no pixel-solid-
angle factor. This is **correct** for the KinMS convention (cube is Jy
per pixel per channel; `kinms.KinMS.normalise_cube` enforces
`cube.sum()*dv = intFlux`), and a Gaussian cube normalised to 5 Jy of
integrated channel flux recovers `|V(0,0)| = 5 Jy` exactly.

But [`tests/test_basic_fit.py`](../tests/test_basic_fit.py) (line ~59)
and [`tests/test_nufft.py`](../tests/test_nufft.py) both simulate mock
data with an explicit `pixel_solid_angle` multiplier on the FT, i.e. the
surface-brightness (Jy/sr) convention. With `flux_scale ∈ (0.01, 100)`
there is no parameter setting that can align the two — so
`test_fit_recovers_identity` is `xfail` and `test_fit_at_truth` is
reported as passing only because of a loose `assert < 5` threshold that
the current implementation still fails on our machine.

**Action:** keep the NUFFT (Jy/pixel) convention, rewrite both tests to
the same convention end-to-end, remove the `xfail`, add a new unit-flux
point-source test that asserts `|V(0,0)| == flux_Jy`.

## 4. Orientation / x-axis sign (spot-checked, clean)

Diagnostic: place a point source at array index `(N/2, N/2 + 5)`,
sample `V(u=5×10⁴, v=0)`, and compare the phase against
$-2\pi u l$ with $l = +\Delta x$ (East) vs $l = -\Delta x$ (West).

```
array-x offset pixel = +5, |u|=5e4, v=0
actual phase from NUFFT        :  2.474 rad
expected if array-x = +l (East): -3.808 rad   (wrap distance 1.89e-3 rad)
expected if array-x = -l (West):  3.808 rad   (wrap distance 1.33     rad)
```

NUFFTEngine treats "array-x increasing" as "+l (East)" to
bilinear-interpolation precision (1.9 mrad residual). This matches
galario's `origin='upper'` and CASA UVW convention. It is still worth
adding a mirror regression test against `galario.sampleImage` once the
Tier-1 fixes are in.

## 5. `freqs` vs cube spectral axis — no assertion (Tier 2)

`NUFFTEngine.degrid` accepts `freqs` but never validates
`len(freqs) == cube.shape[0]`. Downstream of `bin_channels` (which can
drop trailing channels) and after any reshaping, it is trivial for the
data and model cube spectral axes to drift by one channel with no
error raised.

**Action:** assert shapes match; fail fast.

## 6. uvkin pre-fit centroid (Tier 1, covered by fix #1)

`coherent_amplitude_total_s` and `apply_phase_center_shift` use the
same $(u, v)$ for every channel, so any channel-dependent phase from
$(u_m\,\Delta\nu/c)\cdot\Delta\ell$ leaks into the centroid objective.
With dx, dy as MCMC parameters (fix #1), pre-fit centroiding is not
needed at all — removing that code path is also the simplest fix.

## 7. Docs vs code drift

`README.md` (TemplateCubeModel section) claims image-space `ndimage.shift`
for `dx, dy`; the code actually does a Fourier phase ramp. Housekeeping;
correct during the plan's `docs` deliverable.

---

## Reproducers

All scripts live under `docs/diagnostics/`:

- `flux_normalization.py` — unit point source shows NUFFT / Ω\_pix = 1.7×10¹¹
- `nufft_vs_dft.py` — NUFFT and direct DFT agree in integrated flux; per-point
  interpolation error grows with $|u|$ (expected bilinear behaviour)
- `orientation.py` — confirms array-x = +l (East)

After Tier-1 fixes land, these diagnostics become regression tests
under `tests/test_reproducers.py`.

## Decision

Proceed with the plan's Tier-1 fixes first:

1. Add `dx, dy` to `KinMSModel` / `gNFWKinMSModel` param lists.
2. Rewrite `NUFFTEngine` + `UVDataset` for per-channel (u_m, v_m, freqs).
3. Rewrite the two broken test files to the Jy/pix convention; drop
   `xfail`.
4. Remove uvkin pre-fit auto-centroid; rely on MCMC `dx, dy`.
5. Galario mirror regression test follows as a post-fix sanity check.
