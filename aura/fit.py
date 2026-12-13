"""Fit the aura ratings and write results/ratings.csv.

    python -m aura.fit                 # all judgments collected so far
    python -m aura.fit --boot 2000     # more bootstrap draws

Output columns: pooled Elo with a 95% interval, rank with a 95% interval,
tier, win/loss record, and the Elo each judge and each framing gives alone.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from aura import RESULTS
from aura.bt import bootstrap, fit_bt, to_elo
from aura.data import load_majors
from aura.ingest import load_matches
from aura.prompts import JUDGES, VARIANT_ORDER

TIERS = ["S", "A", "B", "C", "D", "F"]


def natural_breaks(values: np.ndarray, k: int, n_iter: int = 200) -> np.ndarray:
    """1-D k-means. Returns a label per value, 0 = highest cluster."""
    centers = np.quantile(values, np.linspace(0.05, 0.95, k))
    for _ in range(n_iter):
        labels = np.abs(values[:, None] - centers[None, :]).argmin(axis=1)
        new = np.array([values[labels == j].mean() if (labels == j).any() else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    order = np.argsort(-centers)
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return remap[labels]


def records(matches: pd.DataFrame, codes: np.ndarray) -> pd.DataFrame:
    wins = matches["winner"].value_counts().reindex(codes, fill_value=0)
    losses = matches["loser"].value_counts().reindex(codes, fill_value=0)
    return pd.DataFrame({"code": codes, "wins": wins.to_numpy(), "losses": losses.to_numpy()})


def build_ratings(matches: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    majors = load_majors()
    codes = majors["code"].to_numpy()

    fit = fit_bt(matches, codes)
    draws, gammas = bootstrap(matches, codes, n_boot=n_boot, seed=seed)
    elo_draws = to_elo(draws)
    # Rank within each bootstrap draw: 1 = most aura.
    rank_draws = (-elo_draws).argsort(axis=1).argsort(axis=1) + 1

    out = majors[["code", "major", "category"]].copy()
    out["elo"] = fit.elo
    out["elo_lo"], out["elo_hi"] = np.percentile(elo_draws, [2.5, 97.5], axis=0)
    out["rank"] = out["elo"].rank(ascending=False, method="first").astype(int)
    out["rank_lo"], out["rank_hi"] = np.percentile(rank_draws, [2.5, 97.5], axis=0).round().astype(int)
    out["tier"] = [TIERS[i] for i in natural_breaks(fit.elo, len(TIERS))]

    rec = records(matches, codes)
    out["wins"], out["losses"] = rec["wins"], rec["losses"]
    out["win_rate"] = out["wins"] / (out["wins"] + out["losses"]).replace(0, np.nan)

    for judge in JUDGES:
        sub = matches[matches["judge"] == judge]
        if len(sub):
            out[f"elo_{judge}"] = fit_bt(sub, codes).elo
    for variant in VARIANT_ORDER:
        sub = matches[matches["variant"] == variant]
        if len(sub):
            out[f"elo_{variant}"] = fit_bt(sub, codes).elo

    out = out.sort_values("rank").reset_index(drop=True)
    info = {
        "n_judgments": int(len(matches)),
        "n_pairs": int(matches[["code_a", "code_b"]].apply(lambda r: tuple(sorted(r)), axis=1).nunique()),
        "phases": sorted(int(p) for p in matches["phase"].unique()),
        "order_effect_log_odds": fit.gamma,
        "order_effect_ci": [float(x) for x in np.percentile(gammas, [2.5, 97.5])],
        "first_option_win_prob_at_parity": float(1 / (1 + np.exp(-fit.gamma))),
        "n_boot": n_boot,
        "newton_iterations": fit.n_iter,
        "elo_sd": float(np.std(fit.elo)),
    }
    return out, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--tag", default="", help="suffix for output files, e.g. _phase1")
    args = parser.parse_args()

    matches = load_matches()
    ratings, info = build_ratings(matches, n_boot=args.boot)
    RESULTS.mkdir(exist_ok=True)
    ratings.round(3).to_csv(RESULTS / f"ratings{args.tag}.csv", index=False)
    (RESULTS / f"model{args.tag}.json").write_text(json.dumps(info, indent=2) + "\n")

    print(f"{info['n_judgments']} judgments over {info['n_pairs']} pairs; order effect {info['order_effect_log_odds']:+.3f} log-odds")
    show = ratings[["rank", "major", "elo", "elo_lo", "elo_hi", "tier", "wins", "losses"]]
    print(show.head(15).round(0).to_string(index=False))
    print("...")
    print(show.tail(10).round(0).to_string(index=False))


if __name__ == "__main__":
    main()
