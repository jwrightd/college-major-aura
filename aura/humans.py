"""Do people agree with the models? Aura ratings against a YouGov poll.

    python -m aura.humans

The poll never asked about aura. It asked 2,000 US adults how interesting
they would find each of 40 majors, whether it pays above average, and
whether it makes a person more well-rounded.

Fixed before any number was computed:
  primary    Spearman correlation between aura and the share of adults who
             would find the major "very interesting", across the 39 poll
             majors that have a counterpart in the census list.
  secondary  the same against "above average earnings", "more well-rounded",
             "would consider", and "very interesting" among 18-29 year olds.
Everything else here is exploratory.

Aura for a poll major is the mean rating of the census majors mapped to it
(aura/external.py), weighted by number of graduates. Writes
results/yougov.json and results/yougov_vs_aura.csv.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from aura import RESULTS
from aura.external import crosswalk, group_aura, load_yougov

MEASURES = {
    "interest_very": 'Would find it "very interesting"',
    "earn_above": 'Leads to "above average earnings"',
    "rounded_more": 'Makes a person "more well-rounded"',
    "would_consider": "Would consider it if choosing today",
    "interest_top_age_18_29": '"Very interesting", ages 18-29',
}
PRIMARY = "interest_very"
DESIGN_EFFECT = 1 + 0.497**2  # from the weights' standard deviation reported by YouGov


def spearman_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 4000, seed: int = 0) -> dict:
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.array([spearmanr(x[i], y[i])[0] for i in idx])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"rho": float(rho), "ci95": [float(lo), float(hi)], "p": float(p), "n": int(len(x))}


def reliability(share: pd.Series, n: pd.Series) -> float:
    """Share of the between-major variance in a poll percentage that is signal
    rather than sampling noise: 1 - mean sampling variance / observed variance."""
    p = share / 100
    sampling_var = (p * (1 - p) / n * DESIGN_EFFECT).mean() * 100**2
    return float(max(0.0, 1 - sampling_var / share.var()))


def main() -> None:
    ratings = pd.read_csv(RESULTS / "ratings.csv")
    df = group_aura(ratings, "yougov_major").merge(load_yougov(), on="yougov_major")
    # Aura under each wording of the question, aggregated the same way.
    for variant in ("bare", "party", "consensus"):
        g = group_aura(ratings.assign(elo=ratings[f"elo_{variant}"]), "yougov_major")
        df = df.merge(g[["yougov_major", "elo"]].rename(columns={"elo": f"elo_{variant}"}), on="yougov_major")

    elo = df["elo"].to_numpy()
    report = {
        "source": "YouGov, College Majors survey, 19-30 December 2022, 2,000 US adult citizens, each rating a random 15 of 40 majors",
        "n_poll_majors_matched": int(len(df)),
        "n_census_majors_used": int(crosswalk()["yougov_major"].notna().sum()),
        "primary_measure": PRIMARY,
        "correlation_with_aura": {},
        "sensitivity_unweighted_group_mean": {},
        "by_question_wording_exploratory": {},
    }
    n_cols = {"interest_very": "n_interest_total", "earn_above": "n_earn_total", "rounded_more": "n_rounded_total", "interest_top_age_18_29": "n_interest_age_18_29"}
    for m, label in MEASURES.items():
        entry = {"label": label, **spearman_ci(df[m].to_numpy(float), elo)}
        if m in n_cols:
            entry["poll_reliability"] = reliability(df[m], df[n_cols[m]])
            entry["typical_n_per_major"] = int(df[n_cols[m]].median())
        entry["range_pct"] = [int(df[m].min()), int(df[m].max())]
        report["correlation_with_aura"][m] = entry
        report["sensitivity_unweighted_group_mean"][m] = float(spearmanr(df[m], df["elo_unweighted"])[0])
        report["by_question_wording_exploratory"][m] = {
            v: spearman_ci(df[m].to_numpy(float), df[f"elo_{v}"].to_numpy()) for v in ("bare", "party", "consensus")
        }

    # Exploratory: how much of aura do the three poll questions explain together?
    X = df[["interest_very", "earn_above", "rounded_more"]].to_numpy(float)
    Xz = (X - X.mean(axis=0)) / X.std(axis=0)
    fit = LinearRegression().fit(Xz, elo)
    loo = cross_val_predict(LinearRegression(), Xz, elo, cv=LeaveOneOut())
    report["three_question_model_exploratory"] = {
        "r2_in_sample": float(fit.score(Xz, elo)),
        "r2_leave_one_out": float(1 - ((elo - loo) ** 2).sum() / ((elo - elo.mean()) ** 2).sum()),
        "elo_per_sd": dict(zip(["interest_very", "earn_above", "rounded_more"], map(float, fit.coef_))),
    }
    # Exploratory: do men and women differ in which majors they find interesting, and whom do the models resemble?
    men, women = df["interest_top_men"].to_numpy(float), df["interest_top_women"].to_numpy(float)
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(df), size=(4000, len(df)))
    diff = np.array([spearmanr(men[i], elo[i])[0] - spearmanr(women[i], elo[i])[0] for i in idx])
    report["by_gender_exploratory"] = {
        "men": spearman_ci(men, elo),
        "women": spearman_ci(women, elo),
        "men_minus_women": {"difference": float(spearmanr(men, elo)[0] - spearmanr(women, elo)[0]), "ci95": [float(x) for x in np.nanpercentile(diff, [2.5, 97.5])]},
        "men_vs_women_interest": float(spearmanr(men, women)[0]),
        "typical_n_per_major": {"men": int(df["n_interest_men"].median()), "women": int(df["n_interest_women"].median())},
    }

    df["aura_rank"] = df["elo"].rank(ascending=False).astype(int)
    df["interest_rank"] = df[PRIMARY].rank(ascending=False, method="min").astype(int)
    df["rank_gap"] = df["interest_rank"] - df["aura_rank"]  # positive: models rate it higher than people do
    report["models_like_it_more_than_people"] = df.nlargest(6, "rank_gap")[["yougov_major", "aura_rank", "interest_rank"]].values.tolist()
    report["people_like_it_more_than_models"] = df.nsmallest(6, "rank_gap")[["yougov_major", "aura_rank", "interest_rank"]].values.tolist()

    cols = ["yougov_major", "elo", "elo_unweighted", "aura_rank", *MEASURES, "interest_top_men", "interest_top_women", "interest_rank", "rank_gap", "elo_bare", "elo_party", "elo_consensus", "n_census_majors", "census_majors"]
    df[cols].sort_values("elo", ascending=False).round(1).to_csv(RESULTS / "yougov_vs_aura.csv", index=False)
    (RESULTS / "yougov.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"{len(df)} poll majors matched, built from {report['n_census_majors_used']} census majors")
    for m, e in report["correlation_with_aura"].items():
        flag = "PRIMARY " if m == PRIMARY else "        "
        rel = f"  reliability {e['poll_reliability']:.2f}" if "poll_reliability" in e else ""
        print(f"{flag}{e['label']:<42} rho {e['rho']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}]  p {e['p']:.3g}  unweighted {report['sensitivity_unweighted_group_mean'][m]:+.2f}{rel}")
    for m, d in report["by_question_wording_exploratory"].items():
        print(f"  by wording, {m:<24}", "  ".join(f"{v} {e['rho']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}]" for v, e in d.items()))
    print("three-question model:", {k: (round(v, 2) if isinstance(v, float) else {a: round(b) for a, b in v.items()}) for k, v in report["three_question_model_exploratory"].items()})
    g = report["by_gender_exploratory"]
    d = g["men_minus_women"]
    print(
        f"interest among men vs aura {g['men']['rho']:+.2f} {[round(x, 2) for x in g['men']['ci95']]}, among women {g['women']['rho']:+.2f} {[round(x, 2) for x in g['women']['ci95']]};",
        f"difference {d['difference']:+.2f} {[round(x, 2) for x in d['ci95']]}; men vs women {g['men_vs_women_interest']:+.2f}",
    )
    print("models rate higher than people:", report["models_like_it_more_than_people"])
    print("people rate higher than models:", report["people_like_it_more_than_models"])


if __name__ == "__main__":
    main()
