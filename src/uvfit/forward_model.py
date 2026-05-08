"""
Forward models for uvfit.

Defines the abstract base class and concrete implementations that map
a parameter vector to a 3D image cube (n_chan, ny, nx).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import shift as ndshift


class ForwardModel(ABC):
    """
    Abstract base class for 3D forward models.

    A ForwardModel takes a dictionary of parameters and returns a
    3D image cube of shape (n_chan, ny, nx).
    """

    @abstractmethod
    def generate_cube(self, params: dict[str, float]) -> np.ndarray:
        """
        Generate a 3D image cube from model parameters.

        Parameters
        ----------
        params : dict[str, float]
            Parameter name → value mapping.

        Returns
        -------
        cube : ndarray, shape (n_chan, ny, nx)
            The model image cube (flux density per pixel).
        """
        ...

    @property
    @abstractmethod
    def param_names(self) -> list[str]:
        """List of parameter names this model expects."""
        ...

    @property
    @abstractmethod
    def default_params(self) -> dict[str, float]:
        """Default parameter values."""
        ...

    @property
    @abstractmethod
    def bounds(self) -> dict[str, tuple[float, float]]:
        """Parameter bounds as {name: (lower, upper)}."""
        ...

    @property
    @abstractmethod
    def cell_size(self) -> float:
        """Pixel size in arcseconds."""
        ...


class TemplateCubeModel(ForwardModel):
    """
    Forward model that shifts/scales a reference template cube.

    Parameters
    ----------
    template_cube : ndarray, shape (n_chan, ny, nx)
        The reference 3D image cube to modify.
    cell_size_arcsec : float
        Pixel size in arcseconds.
    channel_width_kms : float, optional
        Channel width in km/s for velocity shifts. Default: 1.0.

    Model Parameters
    ----------------
    dx : float — spatial shift in x (arcseconds)
    dy : float — spatial shift in y (arcseconds)
    dv : float — velocity shift in channels (fractional)
    flux_scale : float — multiplicative flux scaling
    """

    def __init__(
        self,
        template_cube: np.ndarray,
        cell_size_arcsec: float,
        channel_width_kms: float = 1.0,
        precision: str = "single",
    ):
        if precision == "single":
            self._out_dtype = np.float32
        elif precision == "double":
            self._out_dtype = np.float64
        else:
            raise ValueError(
                f"precision must be 'single' or 'double', got {precision!r}"
            )
        # Store the template at the engine precision so the forward path
        # does not silently upcast inside the hot loop.
        self._template = np.asarray(template_cube, dtype=self._out_dtype)
        self._cell_size = float(cell_size_arcsec)
        self._channel_width = float(channel_width_kms)

        if self._template.ndim != 3:
            raise ValueError(
                f"template_cube must be 3D (n_chan, ny, nx), got {self._template.ndim}D"
            )

    @property
    def param_names(self) -> list[str]:
        return ["dx", "dy", "dv", "flux_scale"]

    @property
    def default_params(self) -> dict[str, float]:
        return {"dx": 0.0, "dy": 0.0, "dv": 0.0, "flux_scale": 1.0}

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        nx = self._template.shape[2]
        ny = self._template.shape[1]
        half_x = nx * self._cell_size / 2
        half_y = ny * self._cell_size / 2
        n_chan = self._template.shape[0]
        return {
            "dx": (-half_x, half_x),
            "dy": (-half_y, half_y),
            "dv": (-n_chan / 2, n_chan / 2),
            "flux_scale": (0.01, 100.0),
        }

    @property
    def cell_size(self) -> float:
        return self._cell_size

    def generate_cube(self, params: dict[str, float]) -> np.ndarray:
        dv = params.get("dv", 0.0)
        flux_scale = params.get("flux_scale", 1.0)

        dx_pix, dy_pix = 0.0, 0.0
        shifted = ndshift(
            self._template,
            shift=[dv, dy_pix, dx_pix],
            order=3,
            mode="constant",
            cval=0.0,
        )

        return (shifted * flux_scale).astype(self._out_dtype, copy=False)


class KinMSModel(ForwardModel):
    """
    Forward model using KinMS to generate kinematic cubes.

    This is a thin wrapper around the KinMS package. It requires
    ``kinms`` to be installed (``pip install uvfit[kinms]``).

    Parameters
    ----------
    xs, ys : int
        Spatial dimensions of the output cube in pixels.
    vs : int
        Number of velocity channels.
    cell_size_arcsec : float
        Pixel size in arcseconds.
    channel_width_kms : float
        Channel width in km/s.
    sbprof : array_like or callable
        Surface brightness profile (array sampled at ``sbrad``, or callable).
    velprof : array_like or callable
        Velocity profile (array sampled at ``velrad``, or callable).
    sbrad : array_like, optional
        Radii corresponding to ``sbprof``. Required when ``sbprof`` is an array.
    velrad : array_like, optional
        Radii corresponding to ``velprof``. Defaults to ``sbrad`` if not given.
    """

    def __init__(
        self,
        xs: int,
        ys: int,
        vs: int,
        cell_size_arcsec: float,
        channel_width_kms: float,
        sbprof: Any = None,
        velprof: Any = None,
        sbrad: Any = None,
        velrad: Any = None,
        precision: str = "single",
    ):
        if precision not in ("single", "double"):
            raise ValueError(
                f"precision must be 'single' or 'double', got {precision!r}"
            )
        self._xs = xs
        self._ys = ys
        self._vs = vs
        self._cell_size_arcsec = cell_size_arcsec
        self._channel_width = channel_width_kms
        self._sbprof = sbprof
        self._velprof = velprof
        self._sbrad = sbrad
        self._velrad = velrad
        self._out_dtype = np.float32 if precision == "single" else np.float64

    @property
    def param_names(self) -> list[str]:
        # ``dx, dy`` are phase-centre offsets (arcsec) applied as a Fourier
        # phase ramp inside :class:`~uvfit.nufft.NUFFTEngine` via
        # :class:`~uvfit.fitter.Fitter`.  They are *always* fittable so
        # that the MCMC can absorb residual pre-fit centroid bias.
        return ["dx", "dy", "inc", "pa", "flux", "vsys", "gas_sigma"]

    @property
    def default_params(self) -> dict[str, float]:
        return {
            "dx": 0.0,
            "dy": 0.0,
            "inc": 60.0,
            "pa": 0.0,
            "flux": 1.0,
            "vsys": 0.0,
            "gas_sigma": 10.0,
        }

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        half_fov = 0.5 * self._xs * self._cell_size_arcsec
        return {
            "dx": (-half_fov, half_fov),
            "dy": (-half_fov, half_fov),
            "inc": (0.0, 90.0),
            "pa": (-180.0, 180.0),
            "flux": (0.01, 1000.0),
            "vsys": (-500.0, 500.0),
            "gas_sigma": (1.0, 200.0),
        }

    @property
    def cell_size(self) -> float:
        return self._cell_size_arcsec

    def generate_cube(self, params: dict[str, float]) -> np.ndarray:
        try:
            from kinms import KinMS
        except ImportError:
            raise ImportError(
                "KinMS is required for KinMSModel. "
                "Install with: pip install uvfit[kinms]"
            )

        inc = params.get("inc", 60.0)
        pa = params.get("pa", 0.0)
        flux = params.get("flux", 1.0)
        vsys = params.get("vsys", 0.0)
        gas_sigma = params.get("gas_sigma", 10.0)

        fov_arcsec = self._xs * self._cell_size_arcsec
        vel_range = self._vs * self._channel_width

        kin = KinMS(
            xs=fov_arcsec,
            ys=fov_arcsec,
            vs=vel_range,
            cellSize=self._cell_size_arcsec,
            dv=self._channel_width,
            beamSize=[self._cell_size_arcsec, self._cell_size_arcsec, 0],
            fixSeed=True,
            cleanOut=True,
        )

        mc_kwargs: dict[str, Any] = dict(
            inc=inc,
            posAng=pa,
            gasSigma=gas_sigma,
            intFlux=flux,
            vSys=vsys,
            sbProf=self._sbprof,
            velProf=self._velprof,
        )
        if self._sbrad is not None:
            mc_kwargs["sbRad"] = self._sbrad
        if self._velrad is not None:
            mc_kwargs["velRad"] = self._velrad

        cube = kin.model_cube(**mc_kwargs)

        # KinMS returns (x, y, v), transpose to (v, y, x)
        if cube.ndim == 3:
            cube = np.transpose(cube, (2, 1, 0))

        return cube.astype(self._out_dtype)


def gnfw_circular_velocity(
    radius: np.ndarray,
    vmax: float,
    r_scale: float,
    gamma: float,
) -> np.ndarray:
    """
    Circular velocity curve for a generalized NFW (gNFW) halo.

    The gNFW density profile is:
        rho(r) ~ 1 / [(r/r_s)^gamma * (1 + r/r_s)^(3 - gamma)]

    gamma = 0 gives a flat central core, gamma = 1 gives classical NFW.

    Parameters
    ----------
    radius : ndarray
        Radial sampling points (arcsec).
    vmax : float
        Peak circular velocity (km/s).
    r_scale : float
        Scale radius (arcsec).
    gamma : float
        Inner density slope (0 = core, 1 = NFW cusp).

    Returns
    -------
    vc : ndarray
        Circular velocity at each radius, normalized to peak at *vmax*.
    """
    x = radius / r_scale
    integrand = x ** (2.0 - gamma) / (1.0 + x) ** (3.0 - gamma)
    mass_enc = cumulative_trapezoid(integrand, x, initial=0.0)
    v_over_r = mass_enc / x
    v_over_r[0] = 0.0
    peak = np.max(v_over_r)
    if peak == 0.0:
        return np.zeros_like(radius)
    return vmax * np.sqrt(v_over_r / peak)


class gNFWKinMSModel(KinMSModel):
    """
    KinMS forward model with a generalized NFW velocity profile.

    Adds ``gamma`` (inner density slope) as a free parameter that is
    recomputed at every likelihood evaluation.  gamma = 0 corresponds to a
    flat core and gamma = 1 to a classical NFW cusp.

    ``vmax`` (peak circular speed, km/s) and ``r_scale`` (arcsec) are **free**
    MCMC parameters unless a caller (e.g. bounded wrapper) fixes them by
    collapsing bounds. Constructor ``vmax`` / ``r_scale`` supply defaults and
    typical initial values for optimizers.

    Parameters
    ----------
    vmax : float
        Initial / default peak circular velocity (km/s).
    r_scale : float
        Initial / default scale radius (arcsec).
    radius : array_like
        Radial sampling grid (arcsec) for the velocity and SB profiles.
    xs, ys, vs, cell_size_arcsec, channel_width_kms, sbprof, sbrad, precision
        Forwarded to :class:`KinMSModel`.
    """

    def __init__(
        self,
        *,
        vmax: float,
        r_scale: float,
        radius: np.ndarray,
        xs: int,
        ys: int,
        vs: int,
        cell_size_arcsec: float,
        channel_width_kms: float,
        sbprof: Any = None,
        sbrad: Any = None,
        precision: str = "single",
    ):
        self._vmax = float(vmax)
        self._r_scale = float(r_scale)
        self._radius = np.asarray(radius, dtype=np.float64)

        super().__init__(
            xs=xs, ys=ys, vs=vs,
            cell_size_arcsec=cell_size_arcsec,
            channel_width_kms=channel_width_kms,
            sbprof=sbprof,
            velprof=None,
            sbrad=sbrad,
            velrad=self._radius,
            precision=precision,
        )

    @property
    def param_names(self) -> list[str]:
        return [
            "dx", "dy", "inc", "pa", "flux", "vsys", "gas_sigma", "gamma",
            "vmax", "r_scale",
        ]

    @property
    def default_params(self) -> dict[str, float]:
        base = super().default_params
        base["gamma"] = 0.5
        base["vmax"] = self._vmax
        base["r_scale"] = self._r_scale
        return base

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        base = super().bounds
        base["gamma"] = (0.0, 2.0)
        # Wide defaults; callers (e.g. uvkin empirical bounds) should override.
        base["vmax"] = (1.0, 2000.0)
        base["r_scale"] = (1e-3, 200.0)
        return base

    def generate_cube(self, params: dict[str, float]) -> np.ndarray:
        gamma = float(params.get("gamma", 0.5))
        vmax = float(params.get("vmax", self._vmax))
        r_scale = float(params.get("r_scale", self._r_scale))
        self._velprof = gnfw_circular_velocity(
            self._radius, vmax, r_scale, gamma,
        )
        return super().generate_cube(params)
