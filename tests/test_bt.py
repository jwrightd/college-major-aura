import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

from aura.bt import ELO_BASE, aggregate, bootstrap, fit_bt, online_elo
from aura.schedule import greedy_matching, make_rounds


def simulate(n=40, games_per_pair=4, gamma=0.3, seed=0, frac_pairs=0.4):
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 1.2, n)
    theta -= theta.mean()
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() > frac_pairs:
                continue
            for g in range(games_per_pair):
                a, b = (i, j) if g % 2 == 0 else (j, i)
                y = rng.random() < expit(theta[a] - theta[b] + gamma)
                rows.append((a, b, int(y)))
    matches = pd.DataFrame(rows, columns=["code_a", "code_b", "first_won"])
    return matches, np.arange(n), theta


def test_recovers_known_strengths_and_order_effect():
    matches, codes, theta = simulate(seed=1)
    fit = fit_bt(matches, codes)
    assert spearmanr(fit.theta, theta)[0] > 0.93
    assert abs(fit.gamma - 0.3) < 0.12
    assert abs(fit.theta.mean()) < 1e-6


def test_undefeated_item_stays_finite():
    matches, codes, _ = simulate(n=12, seed=2, frac_pairs=1.0)
    # Make item 0 win every game it plays.
    is_a, is_b = matches["code_a"] == 0, matches["code_b"] == 0
    matches.loc[is_a, "first_won"] = 1
    matches.loc[is_b, "first_won"] = 0
    fit = fit_bt(matches, codes)
    assert np.isfinite(fit.theta).all()
    assert fit.theta.argmax() == 0


def test_elo_is_centred_and_order_invariant():
    matches, codes, _ = simulate(seed=3)
    fit = fit_bt(matches, codes)
    shuffled = matches.sample(frac=1.0, random_state=0)
    again = fit_bt(shuffled, codes)
    assert abs(fit.elo.mean() - ELO_BASE) < 1e-4
    assert np.allclose(fit.theta, again.theta, atol=1e-6)


def test_bootstrap_brackets_the_estimate():
    matches, codes, theta = simulate(seed=4)
    fit = fit_bt(matches, codes)
    draws, _ = bootstrap(matches, codes, n_boot=200, seed=0)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    assert ((lo <= fit.theta) & (fit.theta <= hi)).mean() > 0.95
    # Intervals should cover the true strengths most of the time.
    assert ((lo <= theta) & (theta <= hi)).mean() > 0.8


def test_aggregate_keeps_pairs_together():
    matches, codes, _ = simulate(n=10, seed=5, frac_pairs=1.0)
    c = aggregate(matches, codes)
    assert c.n_pairs == 45
    assert c.trials.sum() == len(matches)


def test_online_elo_conserves_points():
    matches, codes, _ = simulate(n=10, seed=6, frac_pairs=1.0)
    hist = online_elo(matches, codes)
    assert np.allclose(hist.sum(axis=1), ELO_BASE * len(codes))


def test_rounds_never_repeat_a_pair():
    rng = np.random.default_rng(0)
    first = make_rounds(31, 6, rng, seen=set())
    theta = rng.normal(size=31)
    second = make_rounds(31, 6, rng, seen=set(first), theta=theta)
    all_pairs = first + second
    assert len(all_pairs) == len(set(all_pairs)) == 12 * 15
    assert greedy_matching([0, 1, 2, 3], {(0, 1)}) == [(0, 2), (1, 3)]


def test_swiss_rounds_pair_close_ratings():
    rng = np.random.default_rng(1)
    theta = np.sort(rng.normal(size=60))
    swiss = make_rounds(60, 3, rng, seen=set(), theta=theta)
    rand = make_rounds(60, 3, rng, seen=set())
    gap = lambda pairs: np.mean([abs(theta[i] - theta[j]) for i, j in pairs])
    assert gap(swiss) < 0.5 * gap(rand)


def test_bootstrap_survives_lopsided_data():
    # Very decisive judges: most games are blowouts and several items go
    # undefeated in some resamples. The solver has to stay finite.
    rng = np.random.default_rng(7)
    n = 30
    theta = rng.normal(0, 4.0, n)
    rows = []
    for i in range(n):
        for j in rng.choice([k for k in range(n) if k != i], size=4, replace=False):
            for a, b in ((i, j), (j, i)):
                rows.append((a, b, int(rng.random() < expit(theta[a] - theta[b]))))
    matches = pd.DataFrame(rows, columns=["code_a", "code_b", "first_won"])
    draws, gammas = bootstrap(matches, np.arange(n), n_boot=100, seed=1)
    assert np.isfinite(draws).all() and np.isfinite(gammas).all()
