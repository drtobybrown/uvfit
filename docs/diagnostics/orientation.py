"""Diagnostic: confirm the x-axis sign convention of NUFFTEngine.

Conclusion: NUFFTEngine treats "array-x increasing" as "+l (East)", to
bilinear interpolation accuracy (~1 mrad). This matches galario origin='upper'
and CASA UVW convention.
"""

from __future__ import annotations

import numpy as np

from uvfit.nufft import NUFFTEngine


def main() -> None:
    cell = 0.5
    cell_rad = cell * np.pi / (180.0 * 3600.0)
    N = 64
    cube = np.zeros((1, N, N))

    dx_pix = 5
    cube[0, N // 2, N // 2 + dx_pix] = 1.0

    eng = NUFFTEngine(cell_size=cell)
    l_rad = dx_pix * cell_rad
    u = np.array([5e4])
    vis = eng.degrid(cube, u, np.array([0.0]), np.array([2.3e11]))

    actual = np.angle(vis[0, 0])
    ph_east = -2.0 * np.pi * u[0] * l_rad
    ph_west = +2.0 * np.pi * u[0] * l_rad
    wrap = lambda d: abs(((d + np.pi) % (2.0 * np.pi)) - np.pi)

    print(f"Actual phase           : {actual: .6f} rad")
    print(f"Expected if +x = +East : {ph_east: .6f} rad   (wrap {wrap(actual - ph_east):.3e})")
    print(f"Expected if +x = -East : {ph_west: .6f} rad   (wrap {wrap(actual - ph_west):.3e})")


if __name__ == "__main__":
    main()
