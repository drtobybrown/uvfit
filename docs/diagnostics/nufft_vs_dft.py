"""NUFFTEngine vs direct DFT on a narrow 2D Gaussian.

Confirms integrated-flux correctness of NUFFT at u=v=0 and documents the
expected bilinear-interpolation error at high |u|.
"""

from __future__ import annotations

import numpy as np

from uvfit.nufft import NUFFTEngine


def main() -> None:
    rng = np.random.default_rng(1)
    cell = 0.5
    cell_rad = cell * np.pi / (180.0 * 3600.0)
    N = 64

    x = (np.arange(N) - N // 2) * cell_rad
    y = (np.arange(N) - N // 2) * cell_rad
    xx, yy = np.meshgrid(x, y)
    sigma = 2.0 * cell_rad
    cube = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)[None, :, :].astype(np.float64)
    total_flux = 5.0
    cube *= total_flux / cube.sum()

    eng = NUFFTEngine(cell_size=cell)
    freqs = np.array([2.3e11])

    vis0 = eng.degrid(cube, np.array([0.0]), np.array([0.0]), freqs)
    print(f"NUFFT |V(0,0)| (expect {total_flux:g} Jy): {abs(vis0[0, 0]):.6g}")

    nu = 10
    u = rng.uniform(-1e5, 1e5, nu)
    v = rng.uniform(-1e5, 1e5, nu)
    vis_nufft = eng.degrid(cube, u, v, freqs)

    vis_dft = np.zeros(nu, dtype=complex)
    for i in range(nu):
        phase = -2j * np.pi * (u[i] * xx + v[i] * yy)
        vis_dft[i] = np.sum(cube[0] * np.exp(phase))

    rel = np.abs(vis_nufft[:, 0] - vis_dft) / np.abs(vis_dft)
    print(
        "|V| means: "
        f"NUFFT={np.mean(np.abs(vis_nufft[:, 0])):.4f}  "
        f"DFT={np.mean(np.abs(vis_dft)):.4f}  "
        f"max rel error per point (bilinear) = {rel.max():.3e}"
    )


if __name__ == "__main__":
    main()
