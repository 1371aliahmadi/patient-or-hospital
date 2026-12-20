"""Worst realistic ordering shift (analysis plan section 6, exploratory).

A realistic shift is a mixture of real hospitals' habits: a point in the convex
hull of their log-rate profiles. We search that hull for the mixture that moves
the model most, with Bayesian optimisation (Gaussian process, expected
improvement) over the mixture weights.

The search is generic: `objective(weights) -> float` can be any model. The
stress script supplies one that replays MIMIC-IV TEST stays under the mixed
profile and returns mean |delta logit|.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

EPS_PER_DAY = 0.01  # added before taking logs, so a lab a hospital never orders stays finite


def mix_profiles(weights: np.ndarray, profiles: pd.DataFrame, eps: float = EPS_PER_DAY) -> pd.Series:
    """Weighted geometric mixture of hospital profiles (sites x labs, tests per patient-day).

    log(rate + eps) is averaged with `weights` (non-negative, summing to 1), so
    mixing 'orders lactate 4x as often' with 'as often' gives 'twice as often'.
    """
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(profiles),) or (w < 0).any() or not np.isclose(w.sum(), 1.0):
        raise ValueError("weights must be a probability vector, one weight per site")
    logp = np.log(profiles.to_numpy(float) + eps)
    rates = np.exp(w @ logp) - eps
    return pd.Series(np.clip(rates, 0.0, None), index=profiles.columns, name="mixture")


def expected_improvement(mu: np.ndarray, sd: np.ndarray, best: float, xi: float = 0.01) -> np.ndarray:
    """Expected improvement over `best` for maximisation."""
    sd = np.maximum(sd, 1e-12)
    z = (mu - best - xi) / sd
    return (mu - best - xi) * norm.cdf(z) + sd * norm.pdf(z)


@dataclass
class SimplexSearch:
    """Bayesian optimisation over mixture weights on the probability simplex.

    Known points (for example each single hospital, already replayed by the
    stress test) can be added with `tell` before the search; they cost no new
    evaluations. New points are chosen by expected improvement among random
    candidates: Dirichlet draws spread over the whole simplex plus small
    perturbations of the current best.
    """

    n_sites: int
    seed: int = 0
    n_candidates: int = 4000
    X: list[np.ndarray] = field(default_factory=list)
    y: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def tell(self, weights: np.ndarray, value: float) -> None:
        self.X.append(np.asarray(weights, dtype=float))
        self.y.append(float(value))

    def _random(self, n: int, alpha: float = 1.0) -> np.ndarray:
        return self.rng.dirichlet(np.full(self.n_sites, alpha), size=n)

    def ask(self, n_random_first: int = 10) -> np.ndarray:
        """Next weights to evaluate. The first `n_random_first` searched points are random."""
        n_searched = sum(1 for x in self.X if x.max() < 1.0 - 1e-9)  # interior points told so far
        if n_searched < n_random_first or len(self.y) < 3:
            return self._random(1)[0]
        X, y = np.vstack(self.X), np.asarray(self.y)
        scale = y.std() if y.std() > 0 else 1.0
        kernel = ConstantKernel(1.0) * Matern(length_scale=0.5, nu=2.5) + WhiteKernel(1e-2)
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # noise level at its bound is fine here
            gp.fit(X, (y - y.mean()) / scale)
        best_x = X[np.argmax(y)]
        local = self.rng.dirichlet(best_x * 50 + 0.5, size=self.n_candidates // 4)
        cand = np.vstack([self._random(self.n_candidates - len(local), alpha=0.5), local])
        mu, sd = gp.predict(cand, return_std=True)
        ei = expected_improvement(mu, sd, (y.max() - y.mean()) / scale)
        return cand[int(np.argmax(ei))]

    def history(self) -> pd.DataFrame:
        h = pd.DataFrame(np.vstack(self.X), columns=[f"w{k}" for k in range(self.n_sites)])
        h["value"] = self.y
        return h


def search_worst(objective, n_sites: int, n_eval: int = 60, known=(), n_random_first: int = 10, seed: int = 0):
    """Run `n_eval` new evaluations; `known` is an iterable of (weights, value) already computed.

    Returns (best weights, best value among the new evaluations and known points, history).
    """
    s = SimplexSearch(n_sites, seed=seed)
    for w, v in known:
        s.tell(w, v)
    for _ in range(n_eval):
        w = s.ask(n_random_first)
        s.tell(w, objective(w))
    h = s.history()
    i = int(h["value"].idxmax())
    return h.iloc[i, :n_sites].to_numpy(float), float(h.loc[i, "value"]), h
