"""Flux-normalization diagnostic for NUFFTEngine vs test mock data.

Shows that NUFFTEngine uses the KinMS (Jy per pixel per channel) convention
while tests/test_{nufft,basic_fit}.py multiply the FT by pixel solid angle,
producing a ~10^12 scale mismatch.
"""

from __future__ import annotations

import numpy as np

from uvfit.nufft import NUFFTEngine


def main() -> None:
    cell = 0.5
    cell_rad = cell * np.pi / (180.0 * 3600.0)
    psa = cell_rad**2
    N = 32
    cube = np.zeros((1, N, N))
    cube[0, N // 2, N // 2] = 1.0

    eng = NUFFTEngine(cell_size=cell)
    vis = eng.degrid(
        cube,
        np.array([0.0]),
        np.array([0.0]),
        np.array([2.3e11]),
    )
    print(f"NUFFT |V(0,0)| for unit-peak point source : {abs(vis[0, 0]):.6g}")
    print(f"Pixel solid angle Omega_pix (cell=0.5\")    : {psa:.6g} sr")
    print(f"Ratio NUFFT / Omega_pix                    : {abs(vis[0, 0]) / psa:.6g}")


if __name__ == "__main__":
    main()
