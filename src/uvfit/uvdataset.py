"""UVDataset — container for interferometric visibility data.

Canonical schema (single, no compat shims):

- ``u_m``, ``v_m`` : baselines in **metres** (per row, frequency-independent)
- ``freqs``        : channel centre frequencies in **Hz**
- ``vis_data``     : complex visibilities, shape ``(n_baseline, n_chan)``
- ``weights``      : statistical weights (1 / variance), shape ``(n_baseline, n_chan)``

Per-channel spatial frequencies are derived on demand as
``(u_m, v_m) * nu_c / c`` in :meth:`u_lambda` / :meth:`v_lambda` and
directly inside :class:`~uvfit.nufft.NUFFTEngine`.

Precision contract (Plan Section D): ``u_m, v_m, weights`` are stored as
``float32`` and ``vis_data`` as ``complex64`` by default; ``freqs`` is
kept in ``float64`` (short vector, ~1e11 Hz magnitude) and used for
scalar unit conversions inside the hot loop. ``precision="double"``
is available for debugging only.

The constructor enforces this strictly: passing ``numpy.ndarray``
with the wrong dtype raises :class:`TypeError` so that silent float64
upcasts cannot leak into the hot loop. :meth:`UVDataset.from_mock` /
:meth:`UVDataset.from_xradio` are the supported "cast once at the
boundary" entry points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

_C_LIGHT_MPS = 299_792_458.0  # exact SI; kept in float64 for scalar use

_PRECISION_DTYPES = {
    "single": (np.float32, np.complex64),
    "double": (np.float64, np.complex128),
}


@dataclass
class UVDataset:
    """Interferometric visibility data in the canonical metres + Hz schema.

    Parameters
    ----------
    u_m, v_m : array-like, shape ``(n_baseline,)``
        Baseline components in metres.
    vis_data : array-like, shape ``(n_baseline, n_chan)``, complex
        Observed visibilities.
    weights : array-like, shape ``(n_baseline, n_chan)``
        Statistical weights (1 / variance).
    freqs : array-like, shape ``(n_chan,)``
        Channel centre frequencies in Hz.
    precision : str, optional
        ``"single"`` (default): float32 / complex64. ``"double"``:
        float64 / complex128 (debug only).
    """

    u_m: np.ndarray
    v_m: np.ndarray
    vis_data: np.ndarray
    weights: np.ndarray
    freqs: np.ndarray
    precision: str = "single"

    def __post_init__(self) -> None:
        if self.precision not in _PRECISION_DTYPES:
            raise ValueError(
                f"precision must be 'single' or 'double', got {self.precision!r}"
            )
        fdtype, cdtype = _PRECISION_DTYPES[self.precision]

        # Strict dtype contract (Plan Section D): callers must cast once at
        # the boundary — we refuse silent casting here so that hidden float64
        # arrays cannot creep into the likelihood hot loop and blow up memory.
        self.u_m = self._require_array("u_m", self.u_m, fdtype)
        self.v_m = self._require_array("v_m", self.v_m, fdtype)
        self.vis_data = self._require_array("vis_data", self.vis_data, cdtype)
        self.weights = self._require_array("weights", self.weights, fdtype)
        # freqs is a short 1-D vector whose magnitude reaches ~1e11 Hz and
        # feeds every per-channel conversion; keep it in float64 for stable
        # scalar arithmetic (cast-on-use inside NUFFTEngine).
        self.freqs = self._require_array("freqs", self.freqs, np.float64)

        n_bl = self.u_m.shape[0]
        n_ch = self.freqs.shape[0]
        if self.v_m.shape[0] != n_bl:
            raise ValueError(
                f"u_m and v_m must have same length, got {n_bl} and {self.v_m.shape[0]}"
            )
        if self.vis_data.shape != (n_bl, n_ch):
            raise ValueError(
                f"vis_data shape {self.vis_data.shape} does not match "
                f"(n_baseline={n_bl}, n_chan={n_ch})"
            )
        if self.weights.shape != (n_bl, n_ch):
            raise ValueError(
                f"weights shape {self.weights.shape} does not match "
                f"(n_baseline={n_bl}, n_chan={n_ch})"
            )

    @staticmethod
    def _require_array(name: str, arr, expected_dtype) -> np.ndarray:
        """Return ``arr`` unchanged when its dtype matches ``expected_dtype``.

        Lists / tuples / 0-d Python objects (``None`` excluded) are accepted
        and coerced once — that is the "cast once at the boundary" escape
        hatch for small constants and literal inputs. Real ndarrays with a
        non-matching dtype raise a ``TypeError`` so upstream callers are
        forced to cast on the outside rather than silently paying the
        conversion every ingest.
        """
        if arr is None:
            raise TypeError(f"{name} is required (got None)")
        if isinstance(arr, np.ndarray):
            if arr.dtype != expected_dtype:
                raise TypeError(
                    f"{name} must be {np.dtype(expected_dtype).name}, got "
                    f"{arr.dtype.name}. Cast once at the boundary "
                    f"(e.g. arr.astype(np.{np.dtype(expected_dtype).name}))."
                )
            return arr
        return np.asarray(arr, dtype=expected_dtype)

    # ------------------------------------------------------------------
    # Convenience views
    # ------------------------------------------------------------------

    @property
    def n_baseline(self) -> int:
        return int(self.u_m.shape[0])

    @property
    def n_chan(self) -> int:
        return int(self.freqs.shape[0])

    def u_lambda(self) -> np.ndarray:
        """Per-channel u in wavelengths, shape ``(n_baseline, n_chan)``."""
        scale = (self.freqs / _C_LIGHT_MPS).astype(self.u_m.dtype)
        return self.u_m[:, None] * scale[None, :]

    def v_lambda(self) -> np.ndarray:
        """Per-channel v in wavelengths, shape ``(n_baseline, n_chan)``."""
        scale = (self.freqs / _C_LIGHT_MPS).astype(self.v_m.dtype)
        return self.v_m[:, None] * scale[None, :]

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_mock(
        cls,
        u_m: np.ndarray,
        v_m: np.ndarray,
        vis: np.ndarray,
        weights: np.ndarray,
        freqs: np.ndarray,
        *,
        precision: str = "single",
    ) -> "UVDataset":
        """Construct from raw NumPy arrays (tests, synthetic data).

        Inputs are cast to the precision contract here (the "boundary");
        the resulting :class:`UVDataset` honours the strict dtype check
        downstream.
        """
        fdtype, cdtype = _PRECISION_DTYPES[precision]
        return cls(
            u_m=np.asarray(u_m, dtype=fdtype),
            v_m=np.asarray(v_m, dtype=fdtype),
            vis_data=np.asarray(vis, dtype=cdtype),
            weights=np.asarray(weights, dtype=fdtype),
            freqs=np.asarray(freqs, dtype=np.float64),
            precision=precision,
        )

    @classmethod
    def from_xradio(cls, xds, *, precision: str = "single") -> "UVDataset":
        """Construct from an xradio (MSv4) xarray Dataset.

        ``UVW`` is taken in metres and stored as such; channel frequencies
        in Hz. No conversion to wavelengths is performed here — that now
        happens per-channel inside :class:`~uvfit.nufft.NUFFTEngine`.
        """
        fdtype, cdtype = _PRECISION_DTYPES[precision]
        try:
            uvw = xds["UVW"].values
            if uvw.ndim == 3:
                uvw = uvw.reshape(-1, 3)
            u_m = uvw[:, 0]
            v_m = uvw[:, 1]

            freqs = xds.coords["frequency"].values

            vis = xds["VISIBILITY"].values
            while vis.ndim > 2:
                if vis.shape[-1] <= 4:
                    vis = vis[..., 0]
                else:
                    vis = vis[0]

            wgt = xds["WEIGHT"].values
            while wgt.ndim > 2:
                if wgt.shape[-1] <= 4:
                    wgt = wgt[..., 0]
                else:
                    wgt = wgt[0]

            # Boundary cast to the precision contract.
            return cls(
                u_m=np.asarray(u_m, dtype=fdtype),
                v_m=np.asarray(v_m, dtype=fdtype),
                vis_data=np.asarray(vis, dtype=cdtype),
                weights=np.asarray(wgt, dtype=fdtype),
                freqs=np.asarray(freqs, dtype=np.float64),
                precision=precision,
            )
        except KeyError as e:
            raise ValueError(
                f"xarray Dataset does not contain expected MSv4 variable: {e}"
            ) from e
