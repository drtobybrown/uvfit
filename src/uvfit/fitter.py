"""
Fitter — orchestrates the forward-modeling fitting loop.

Supports three optimization strategies:
- "L-BFGS-B" / "Nelder-Mead" / etc. via scipy.optimize.minimize
- "emcee" — MCMC sampling via the emcee package (full posterior)
- "dynesty" — nested sampling (optional, for Bayesian evidence)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from scipy.optimize import minimize

from uvfit.forward_model import ForwardModel
from uvfit.likelihood import VisibilityLikelihood
from uvfit.nufft import NUFFTEngine
from uvfit.uvdataset import UVDataset

_log = logging.getLogger(__name__)


def _emcee_initial_positions(
    p0: np.ndarray,
    param_names: list[str],
    bounds: dict[str, tuple[float, float]],
    n_walkers: int,
    rng: np.random.Generator,
    ball_fraction: float,
) -> np.ndarray:
    """
    Gaussian ball around *p0* per dimension, scaled by box width × ball_fraction.

    Walkers are clipped slightly inside ``(lo, hi)`` so flat box priors are not
    immediately -inf.
    """
    n_dim = len(param_names)
    pos = np.empty((n_walkers, n_dim), dtype=np.float64)
    eps = 1e-7
    for j, name in enumerate(param_names):
        center = float(p0[j])
        if name in bounds:
            lo, hi = (float(bounds[name][0]), float(bounds[name][1]))
            span = hi - lo
            if span > 0.0 and ball_fraction > 0.0:
                scale = ball_fraction * span
            else:
                scale = 1e-4 * max(abs(center), 1.0)
            row = center + scale * rng.standard_normal(n_walkers)
            if span > 0.0:
                margin = eps * span
                row = np.clip(row, lo + margin, hi - margin)
        else:
            scale = 1e-4 * max(abs(center), 1.0)
            row = center + scale * rng.standard_normal(n_walkers)
        pos[:, j] = row
    return pos


@dataclass
class FitResult:
    """
    Result of a fitting run.

    Attributes
    ----------
    params : dict[str, float]
        Best-fit parameter values.
    chi2 : float
        Chi-squared at the best-fit.
    reduced_chi2 : float
        Reduced chi-squared (χ²/ν).
    n_iter : int
        Number of iterations / function evaluations.
    success : bool
        Whether the optimizer reported convergence.
    method : str
        Optimization method used.
    chains : ndarray or None
        MCMC chains, shape (n_steps, n_walkers, n_params). None for
        non-MCMC methods.
    log_prob : ndarray or None
        Log-probability for each MCMC sample. None for non-MCMC methods.
    raw_result : Any
        The raw result object from the backend optimizer.
    """

    params: dict[str, float]
    chi2: float
    reduced_chi2: float
    n_iter: int
    success: bool
    method: str
    chains: np.ndarray | None = None
    log_prob: np.ndarray | None = None
    raw_result: Any = None
    autocorr_time: np.ndarray | None = None
    converged: bool | None = None


class Fitter:
    """
    Orchestrator for visibility-space model fitting.

    Composes ForwardModel → NUFFTEngine → VisibilityLikelihood into a
    single objective function, then optimizes.

    Parameters
    ----------
    uvdata : UVDataset
        The observed visibility data.
    forward_model : ForwardModel
        The model to fit.

    Examples
    --------
    >>> fitter = Fitter(uvdata=data, forward_model=model)
    >>> result = fitter.fit(initial_params={"dx": 0.1, "dy": -0.1})
    >>> print(result.params, result.reduced_chi2)
    """

    def __init__(
        self,
        uvdata: UVDataset,
        forward_model: ForwardModel,
        weight_scale_factor: float = 1.0,
    ):
        self.uvdata = uvdata
        self.forward_model = forward_model
        self.engine = NUFFTEngine(cell_size=forward_model.cell_size)
        self.likelihood = VisibilityLikelihood(
            weight_scale_factor=weight_scale_factor,
        )

    def _objective(self, param_vector: np.ndarray, param_names: list[str]) -> float:
        """
        The χ² objective function: params → cube → degrid → χ².
        """
        params = dict(zip(param_names, param_vector))

        # Forward model: params → 3D cube
        cube = self.forward_model.generate_cube(params)

        # Sub-pixel spatial shift via Fourier phase ramp (preserves high-freq info)
        phase_shift = (
            (params.get("dx", 0.0), params.get("dy", 0.0))
            if ("dx" in params or "dy" in params)
            else None
        )

        # Degrid: cube + per-channel (u_m nu/c, v_m nu/c) → model visibilities
        model_vis = self.engine.degrid(
            cube=cube,
            u_m=self.uvdata.u_m,
            v_m=self.uvdata.v_m,
            freqs=self.uvdata.freqs,
            phase_shift_arcsec=phase_shift,
        )

        # Likelihood: model_vis vs observed → χ²
        chi2 = self.likelihood.chi_squared(
            model_vis=model_vis,
            observed_vis=self.uvdata.vis_data,
            weights=self.uvdata.weights,
        )

        return chi2

    def _log_prob(
        self,
        param_vector: np.ndarray,
        param_names: list[str],
        bounds: dict[str, tuple[float, float]],
        priors: dict[str, Callable] | None,
    ) -> float:
        """
        Log-posterior for MCMC: log_prior + log_likelihood.
        """
        params = dict(zip(param_names, param_vector))

        # Flat prior within bounds
        for name, value in params.items():
            if name in bounds:
                lo, hi = bounds[name]
                if not (lo <= value <= hi):
                    return -np.inf

        # Custom priors (additive log-probability)
        log_prior = 0.0
        if priors is not None:
            for name, prior_fn in priors.items():
                if name in params:
                    log_prior += prior_fn(params[name])

        # Log-likelihood
        chi2 = self._objective(param_vector, param_names)
        log_like = -0.5 * chi2

        return log_prior + log_like

    def fit(
        self,
        initial_params: dict[str, float] | None = None,
        method: str = "L-BFGS-B",
        priors: dict[str, Callable] | None = None,
        # MCMC-specific options
        n_walkers: int = 32,
        n_steps: int = 500,
        n_burn: int = 100,
        n_processes: int = 1,
        initial_ball_fraction: float = 1e-4,
        # Tau-based convergence (emcee only)
        converge: bool = False,
        check_interval: int = 500,
        tau_factor: float = 50.0,
        tau_rtol: float = 0.01,
        max_steps: int = 10000,
        **kwargs,
    ) -> FitResult:
        """
        Run the fitting procedure.

        Parameters
        ----------
        initial_params : dict, optional
            Starting parameter values. Uses model defaults if not provided.
        method : str
            Optimization method:
            - Any scipy method: "L-BFGS-B", "Nelder-Mead", "Powell", etc.
            - "emcee": MCMC sampling (requires ``emcee`` package)
            - "dynesty": Nested sampling (requires ``dynesty`` package)
        priors : dict, optional
            Custom prior functions {param_name: callable(value) → log_prob}.
            Only used for MCMC/Bayesian methods.
        n_walkers : int
            Number of MCMC walkers (emcee only). Default: 32.
        n_steps : int
            Number of MCMC steps when *converge* is False (emcee only).
        n_burn : int
            Burn-in steps to discard when *converge* is False (emcee only).
        n_processes : int
            Parallel processes for walker evaluation (emcee only).
        initial_ball_fraction : float
            For emcee, Gaussian spread of initial walkers around *initial_params*
            as a fraction of each parameter's box width ``(hi - lo)`` when that
            bound exists and has positive width. Default ``1e-4`` recovers the
            legacy tiny ball; increase (e.g. ``0.05``) for coarser exploration.
        converge : bool
            If True, run emcee until the integrated autocorrelation time
            (tau) stabilises, ignoring *n_steps* and *n_burn*.
        check_interval : int
            Steps between convergence checks (emcee + converge only).
        tau_factor : float
            Require total steps > tau_factor * max(tau).
        tau_rtol : float
            Require relative change in tau < tau_rtol between checks.
        max_steps : int
            Hard safety cap on total steps (emcee + converge only).
        **kwargs
            Additional keyword arguments passed to the optimizer.

        Returns
        -------
        FitResult
        """
        if initial_params is None:
            initial_params = self.forward_model.default_params.copy()

        param_names = list(initial_params.keys())
        p0 = np.array([initial_params[n] for n in param_names], dtype=np.float64)
        bounds = self.forward_model.bounds

        if method.lower() == "emcee":
            return self._fit_emcee(
                p0, param_names, bounds, priors,
                n_walkers=n_walkers, n_steps=n_steps, n_burn=n_burn,
                n_processes=n_processes,
                initial_ball_fraction=initial_ball_fraction,
                converge=converge,
                check_interval=check_interval,
                tau_factor=tau_factor,
                tau_rtol=tau_rtol,
                max_steps=max_steps,
                **kwargs,
            )
        elif method.lower() == "dynesty":
            return self._fit_dynesty(
                p0, param_names, bounds, priors, **kwargs
            )
        else:
            return self._fit_scipy(
                p0, param_names, bounds, method=method, **kwargs
            )

    def _fit_scipy(
        self,
        p0: np.ndarray,
        param_names: list[str],
        bounds: dict[str, tuple[float, float]],
        method: str = "L-BFGS-B",
        **kwargs,
    ) -> FitResult:
        """Optimize with scipy.optimize.minimize."""
        scipy_bounds = [bounds.get(n, (None, None)) for n in param_names]

        result = minimize(
            self._objective,
            p0,
            args=(param_names,),
            method=method,
            bounds=scipy_bounds if method in ("L-BFGS-B", "SLSQP", "trust-constr") else None,
            **kwargs,
        )

        best_params = dict(zip(param_names, result.x))
        chi2 = float(result.fun)
        n_data = 2 * self.uvdata.vis_data.size
        dof = max(n_data - len(param_names), 1)

        return FitResult(
            params=best_params,
            chi2=chi2,
            reduced_chi2=chi2 / dof,
            n_iter=int(result.nfev),
            success=bool(result.success),
            method=method,
            raw_result=result,
        )

    def _fit_emcee(
        self,
        p0: np.ndarray,
        param_names: list[str],
        bounds: dict[str, tuple[float, float]],
        priors: dict[str, Callable] | None,
        n_walkers: int = 32,
        n_steps: int = 500,
        n_burn: int = 100,
        n_processes: int = 1,
        initial_ball_fraction: float = 1e-4,
        converge: bool = False,
        check_interval: int = 500,
        tau_factor: float = 50.0,
        tau_rtol: float = 0.01,
        max_steps: int = 10000,
        **kwargs,
    ) -> FitResult:
        """
        MCMC sampling with emcee.

        When *converge* is True, the sampler runs in chunks of
        *check_interval* steps and checks the integrated autocorrelation
        time (tau) after each chunk.  Sampling stops when both criteria
        are met: ``total_steps > tau_factor * max(tau)`` **and** tau has
        stabilised to within *tau_rtol* between consecutive checks.
        Burn-in is automatically set to ``2 * max(tau)``.

        When *converge* is False, the sampler runs for a fixed *n_steps*
        and discards *n_burn* as burn-in (original behaviour).
        """
        try:
            import emcee
        except ImportError:
            raise ImportError(
                "emcee is required for MCMC fitting. "
                "Install with: pip install emcee"
            )

        n_dim = len(param_names)

        rng = kwargs.pop("rng", np.random.default_rng(42))
        pos = _emcee_initial_positions(
            p0, param_names, bounds, n_walkers, rng, initial_ball_fraction,
        )
        _log.info(
            "emcee initial ball: fraction of box width per dim = %g",
            initial_ball_fraction,
        )

        pool = None
        if n_processes > 1:
            from multiprocessing import Pool
            pool = Pool(n_processes)

        tau_est: np.ndarray | None = None
        did_converge: bool | None = None

        try:
            sampler = emcee.EnsembleSampler(
                n_walkers,
                n_dim,
                self._log_prob,
                args=(param_names, bounds, priors),
                pool=pool,
                **kwargs,
            )

            if converge:
                old_tau = np.full(n_dim, np.inf)
                total_steps = 0

                while total_steps < max_steps:
                    chunk = min(check_interval, max_steps - total_steps)
                    sampler.run_mcmc(
                        pos if total_steps == 0 else None,
                        chunk, progress=True,
                    )
                    total_steps += chunk

                    try:
                        tau = sampler.get_autocorr_time(quiet=True)
                    except emcee.autocorr.AutocorrError:
                        continue

                    enough_steps = total_steps > tau_factor * np.max(tau)
                    if np.all(np.isfinite(old_tau)) and np.all(old_tau > 0.0):
                        tau_stable = bool(
                            np.all(np.abs(tau - old_tau) / old_tau < tau_rtol)
                        )
                    else:
                        tau_stable = False

                    # Prior-wall pressure on the last chunk (helps diagnose
                    # truncated / too-tight box priors before wasting full max_steps).
                    n_tail = min(chunk, total_steps)
                    tail = sampler.get_chain()[-n_tail:].reshape(-1, n_dim)
                    for j, name in enumerate(param_names):
                        if name not in bounds:
                            continue
                        lo, hi = bounds[name]
                        w = hi - lo
                        if w <= 0.0:
                            continue
                        frac_lo = float(np.mean(tail[:, j] <= lo + 0.05 * w))
                        frac_hi = float(np.mean(tail[:, j] >= hi - 0.05 * w))
                        if max(frac_lo, frac_hi) > 0.25:
                            _log.warning(
                                "emcee: strong prior-wall pressure on %r "
                                "(last %d steps): frac_near_lo=%.2f frac_near_hi=%.2f "
                                "bounds=(%g, %g) — widen priors or fix seeds.",
                                name,
                                n_tail,
                                frac_lo,
                                frac_hi,
                                lo,
                                hi,
                            )

                    if enough_steps and tau_stable:
                        did_converge = True
                        tau_est = tau
                        break

                    old_tau = tau.copy()

                if did_converge is None:
                    did_converge = False
                    warnings.warn(
                        f"emcee did not converge within {max_steps} steps. "
                        "Consider increasing --max-steps.",
                        stacklevel=2,
                    )
                    try:
                        tau_est = sampler.get_autocorr_time(quiet=True)
                    except emcee.autocorr.AutocorrError:
                        tau_est = None

                if tau_est is not None:
                    n_burn = int(2 * np.max(tau_est))
                else:
                    n_burn = total_steps // 5
                n_steps = total_steps
            else:
                sampler.run_mcmc(pos, n_steps, progress=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()

        chains = sampler.get_chain(discard=n_burn)
        log_prob_chain = sampler.get_log_prob(discard=n_burn)

        flat_chains = sampler.get_chain(discard=n_burn, flat=True)
        flat_log_prob = sampler.get_log_prob(discard=n_burn, flat=True)
        best_idx = np.argmax(flat_log_prob)
        best_params = dict(zip(param_names, flat_chains[best_idx]))

        chi2 = self._objective(flat_chains[best_idx], param_names)
        n_data = 2 * self.uvdata.vis_data.size
        dof = max(n_data - n_dim, 1)

        return FitResult(
            params=best_params,
            chi2=chi2,
            reduced_chi2=chi2 / dof,
            n_iter=n_steps * n_walkers,
            success=True,
            method="emcee",
            chains=chains,
            log_prob=log_prob_chain,
            raw_result=sampler,
            autocorr_time=tau_est,
            converged=did_converge,
        )

    def _fit_dynesty(
        self,
        p0: np.ndarray,
        param_names: list[str],
        bounds: dict[str, tuple[float, float]],
        priors: dict[str, Callable] | None,
        **kwargs,
    ) -> FitResult:
        """Nested sampling with dynesty (placeholder for future implementation)."""
        raise NotImplementedError(
            "Dynesty nested sampling is planned but not yet implemented. "
            "Use method='emcee' for Bayesian posterior estimation."
        )
