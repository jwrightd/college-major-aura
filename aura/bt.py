"""Bradley-Terry ratings with an order effect, fit by penalised Newton steps.

Model, for a judgment where major `a` is listed first and `b` second:

    logit P(a wins) = theta[a] - theta[b] + gamma

`gamma` soaks up any preference for the first-listed option. A weak Gaussian
prior on theta (sd `prior_sd` in log-odds) keeps undefeated majors finite and
pins the mean rating at zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

ELO_BASE = 1500.0
ELO_SCALE = 400.0 / np.log(10.0)  # Elo points per unit of log-odds
PRIOR_SD = 4.0


@dataclass
class BTFit:
    codes: np.ndarray
    theta: np.ndarray  # log-odds strength, mean zero
    gamma: float  # first-position advantage, log-odds
    se: np.ndarray  # asymptotic standard error of theta
    n_iter: int

    @property
    def elo(self) -> np.ndarray:
        return to_elo(self.theta)

    def frame(self) -> pd.DataFrame:
        out = pd.DataFrame({"code": self.codes, "theta": self.theta, "elo": self.elo, "elo_se": self.se * ELO_SCALE})
        out["rank"] = out["elo"].rank(ascending=False, method="min").astype(int)
        return out


def to_elo(theta: np.ndarray) -> np.ndarray:
    return ELO_BASE + ELO_SCALE * theta


@dataclass
class Counts:
    """Judgments aggregated to ordered pairs (first, second)."""

    ia: np.ndarray  # index of first-listed major
    ib: np.ndarray  # index of second-listed major
    wins: np.ndarray  # times the first-listed major won
    trials: np.ndarray
    pair: np.ndarray  # id of the unordered pair, for cluster resampling
    n_pairs: int


def aggregate(matches: pd.DataFrame, codes: np.ndarray) -> Counts:
    idx = {int(c): i for i, c in enumerate(codes)}
    a = matches["code_a"].map(idx).to_numpy()
    b = matches["code_b"].map(idx).to_numpy()
    g = (
        pd.DataFrame({"a": a, "b": b, "y": matches["first_won"].to_numpy()})
        .groupby(["a", "b"], as_index=False)
        .agg(wins=("y", "sum"), trials=("y", "size"))
    )
    lo, hi = np.minimum(g["a"], g["b"]), np.maximum(g["a"], g["b"])
    pair_ids, pair = np.unique(lo.to_numpy() * len(codes) + hi.to_numpy(), return_inverse=True)
    return Counts(
        ia=g["a"].to_numpy(),
        ib=g["b"].to_numpy(),
        wins=g["wins"].to_numpy(dtype=float),
        trials=g["trials"].to_numpy(dtype=float),
        pair=pair,
        n_pairs=len(pair_ids),
    )


def _newton(
    c: Counts,
    n: int,
    weights: np.ndarray | None,
    prior_sd: float,
    order_effect: bool,
    theta0: np.ndarray | None = None,
    gamma0: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float, np.ndarray, int]:
    lam = 1.0 / prior_sd**2
    wins = c.wins if weights is None else c.wins * weights
    trials = c.trials if weights is None else c.trials * weights
    theta = np.zeros(n) if theta0 is None else theta0.copy()
    gamma = gamma0 if order_effect else 0.0
    ia, ib = c.ia, c.ib
    eye = np.eye(n)

    def objective(th: np.ndarray, ga: float) -> float:
        z = th[ia] - th[ib] + ga
        return float(np.sum(wins * z - trials * np.logaddexp(0.0, z)) - 0.5 * lam * np.sum(th**2))

    obj = objective(theta, gamma)
    for it in range(1, max_iter + 1):
        p = expit(theta[ia] - theta[ib] + gamma)
        resid = wins - trials * p
        w = trials * p * (1.0 - p)

        grad = np.zeros(n + 1)
        np.add.at(grad, ia, resid)
        np.add.at(grad, ib, -resid)
        grad[:n] -= lam * theta
        grad[n] = resid.sum()

        hess = np.zeros((n + 1, n + 1))
        np.add.at(hess, (ia, ia), w)
        np.add.at(hess, (ib, ib), w)
        np.add.at(hess, (ia, ib), -w)
        np.add.at(hess, (ib, ia), -w)
        hess[:n, :n] += lam * eye
        np.add.at(hess[:, n], ia, w)
        np.add.at(hess[:, n], ib, -w)
        hess[n, :n] = hess[:n, n]
        hess[n, n] = w.sum() + 1e-9
        if not order_effect:
            hess[n, :] = 0.0
            hess[:, n] = 0.0
            hess[n, n] = 1.0
            grad[n] = 0.0

        step = np.linalg.solve(hess, grad)
        # Backtrack if the full Newton step overshoots. This matters when a
        # resample leaves a major nearly undefeated and the likelihood is flat.
        t = 1.0
        while True:
            new_theta, new_gamma = theta + t * step[:n], gamma + t * step[n]
            new_obj = objective(new_theta, new_gamma)
            if new_obj >= obj - 1e-12 or t < 1e-6:
                break
            t *= 0.5
        theta, gamma, obj = new_theta, new_gamma, new_obj
        if t * np.max(np.abs(step)) < tol:
            break

    cov = np.linalg.inv(hess)
    return theta, float(gamma), cov, it


def fit_counts(c: Counts, n: int, prior_sd: float = PRIOR_SD, order_effect: bool = True):
    return _newton(c, n, None, prior_sd, order_effect)


def fit_bt(
    matches: pd.DataFrame,
    codes: np.ndarray,
    prior_sd: float = PRIOR_SD,
    order_effect: bool = True,
) -> BTFit:
    """Fit ratings from a table of judgments (code_a, code_b, first_won)."""
    codes = np.asarray(codes)
    c = aggregate(matches, codes)
    theta, gamma, cov, n_iter = _newton(c, len(codes), None, prior_sd, order_effect)
    se = np.sqrt(np.clip(np.diag(cov)[: len(codes)], 0.0, None))
    return BTFit(codes=codes, theta=theta, gamma=gamma, se=se, n_iter=n_iter)


def bootstrap(
    matches: pd.DataFrame,
    codes: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    prior_sd: float = PRIOR_SD,
    order_effect: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster bootstrap over unique pairs.

    Every judgment of a pair (both orders, all judges) is resampled together,
    since those judgments are not independent. Returns (theta draws with shape
    [n_boot, n_majors], gamma draws).
    """
    codes = np.asarray(codes)
    n = len(codes)
    c = aggregate(matches, codes)
    rng = np.random.default_rng(seed)
    theta_hat, gamma_hat, _, _ = _newton(c, n, None, prior_sd, order_effect)
    thetas = np.empty((n_boot, n))
    gammas = np.empty(n_boot)
    for b in range(n_boot):
        counts = rng.multinomial(c.n_pairs, np.full(c.n_pairs, 1.0 / c.n_pairs))
        w = counts[c.pair].astype(float)
        thetas[b], gammas[b], _, _ = _newton(c, n, w, prior_sd, order_effect, theta0=theta_hat, gamma0=gamma_hat)
    return thetas, gammas


def predict(theta: np.ndarray, gamma: float, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """P(first-listed major wins)."""
    return expit(theta[ia] - theta[ib] + gamma)


def online_elo(matches: pd.DataFrame, codes: np.ndarray, k: float = 16.0, seed: int = 0) -> np.ndarray:
    """Classic sequential Elo over a shuffled match order.

    Only used for the rating-trajectory chart. Returns ratings after every
    judgment, shape [n_judgments + 1, n_majors]. The reported ratings come
    from the Bradley-Terry fit, which does not depend on match order.
    """
    idx = {int(c): i for i, c in enumerate(codes)}
    order = np.random.default_rng(seed).permutation(len(matches))
    a = matches["code_a"].map(idx).to_numpy()[order]
    b = matches["code_b"].map(idx).to_numpy()[order]
    y = matches["first_won"].to_numpy()[order]
    r = np.full(len(codes), ELO_BASE)
    hist = np.empty((len(order) + 1, len(codes)))
    hist[0] = r
    for t in range(len(order)):
        expect = 1.0 / (1.0 + 10 ** ((r[b[t]] - r[a[t]]) / 400.0))
        delta = k * (y[t] - expect)
        r[a[t]] += delta
        r[b[t]] -= delta
        hist[t + 1] = r
    return hist
