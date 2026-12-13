"""Does the job-market story survive newer data? Aura against 2024 outcomes.

    python -m aura.jobs2024

The drivers model (aura/drivers.py) uses 2010-2012 figures. This repeats the
job-market questions with the New York Fed's 2024 outcomes by major:
unemployment, underemployment, early- and mid-career median wages and the
share holding a graduate degree.

The Fed reports 73 broad majors, so the unit here is the Fed major. Its aura
is the mean rating of the census majors mapped to it (aura/external.py),
weighted by number of graduates. The 2010-2012 figures are aggregated the
same way so the two vintages can be compared like for like.

Writes results/nyfed.json and results/nyfed_vs_aura.csv.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aura import RESULTS
from aura.data import load_majors
from aura.external import crosswalk, group_aura, load_nyfed
from aura.humans import spearman_ci

FEATURES = {
    "log_wage_early": "Median wage, ages 22-27 (log)",
    "log_wage_mid": "Median wage, ages 35-45 (log)",
    "unemployment_rate": "Unemployment rate, recent graduates",
    "underemployment_rate": "Underemployment rate, recent graduates",
    "grad_degree_share": "Share with a graduate degree",
}


def models() -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
        "random_forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=0),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0),
    }


def cv_r2(model, X: np.ndarray, y: np.ndarray, repeats: int = 10) -> tuple[float, float]:
    scores = []
    for seed in range(repeats):
        pred = cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=seed))
        scores.append(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float(np.mean(scores)), float(np.std(scores))


def old_vintage() -> pd.DataFrame:
    """2010-2012 earnings and unemployment, aggregated to the Fed's majors."""
    cw = crosswalk().dropna(subset=["nyfed_major"])
    m = cw.merge(load_majors()[["code", "median_earnings", "unemployment_rate"]], on="code")
    m["w"] = m["total_grads"].fillna(m["total_grads"].median())
    wavg = lambda d, col: (d[col] * d["w"]).sum() / d["w"].sum()
    return (
        m.groupby("nyfed_major")[["median_earnings", "unemployment_rate", "w"]]
        .apply(lambda d: pd.Series({"median_earnings_2010_12": wavg(d, "median_earnings"), "unemployment_2010_12": 100 * wavg(d, "unemployment_rate")}))
        .reset_index()
    )


def main() -> None:
    ratings = pd.read_csv(RESULTS / "ratings.csv")
    df = group_aura(ratings, "nyfed_major").merge(load_nyfed(), on="nyfed_major").merge(old_vintage(), on="nyfed_major")
    df["log_wage_early"] = np.log(df["median_wage_early"])
    df["log_wage_mid"] = np.log(df["median_wage_mid"])
    elo = df["elo"].to_numpy()

    report = {
        "source": "Federal Reserve Bank of New York, The Labor Market for Recent College Graduates, outcomes by major, figures for 2024, released 4 February 2026",
        "n_fed_majors_matched": int(len(df)),
        "n_census_majors_used": int(crosswalk()["nyfed_major"].notna().sum()),
        "correlation_with_aura_2024": {f: {"label": label, **spearman_ci(df[f].to_numpy(float), elo)} for f, label in FEATURES.items()},
        "sensitivity_unweighted_group_mean": {f: float(spearmanr(df[f], df["elo_unweighted"])[0]) for f in FEATURES},
    }

    # Earnings alone, both vintages, same 72 majors.
    def earnings_fit(x: np.ndarray) -> dict:
        slope, intercept = np.polyfit(x, elo, 1)
        r2 = 1 - ((elo - (intercept + slope * x)) ** 2).sum() / ((elo - elo.mean()) ** 2).sum()
        return {"r2": float(r2), "elo_per_doubling": float(slope * np.log(2)), "spearman": float(spearmanr(x, elo)[0])}

    report["earnings_only"] = {
        "wage_early_2024": earnings_fit(df["log_wage_early"].to_numpy()),
        "wage_mid_2024": earnings_fit(df["log_wage_mid"].to_numpy()),
        "median_earnings_2010_12": earnings_fit(np.log(df["median_earnings_2010_12"].to_numpy())),
    }
    report["vintage_stability"] = {
        "earnings_2010_12_vs_wage_early_2024": float(spearmanr(df["median_earnings_2010_12"], df["median_wage_early"])[0]),
        "unemployment_2010_12_vs_2024": float(spearmanr(df["unemployment_2010_12"], df["unemployment_rate"])[0]),
        "aura_vs_unemployment_2010_12": float(spearmanr(df["unemployment_2010_12"], elo)[0]),
    }

    X = df[list(FEATURES)].to_numpy(float)
    report["five_feature_model_2024"] = {}
    for name, model in models().items():
        mean, sd = cv_r2(model, X, elo)
        report["five_feature_model_2024"][name] = {"cv_r2": mean, "cv_r2_sd": sd}

    slope, intercept = np.polyfit(df["log_wage_early"], elo, 1)
    df["elo_expected_from_wage"] = intercept + slope * df["log_wage_early"]
    df["aura_surplus"] = df["elo"] - df["elo_expected_from_wage"]
    report["most_aura_for_the_money"] = df.nlargest(6, "aura_surplus")["nyfed_major"].tolist()
    report["least_aura_for_the_money"] = df.nsmallest(6, "aura_surplus")["nyfed_major"].tolist()

    cols = [
        "nyfed_major", "elo", "elo_unweighted", "median_wage_early", "median_wage_mid", "unemployment_rate", "underemployment_rate",
        "grad_degree_share", "median_earnings_2010_12", "unemployment_2010_12", "elo_expected_from_wage", "aura_surplus", "n_census_majors", "census_majors",
    ]  # fmt: skip
    df[cols].sort_values("elo", ascending=False).round(2).to_csv(RESULTS / "nyfed_vs_aura.csv", index=False)
    (RESULTS / "nyfed.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"{len(df)} Fed majors matched, built from {report['n_census_majors_used']} census majors")
    for f, e in report["correlation_with_aura_2024"].items():
        print(f"  {e['label']:<40} rho {e['rho']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}]  p {e['p']:.3g}  unweighted {report['sensitivity_unweighted_group_mean'][f]:+.2f}")
    for k, e in report["earnings_only"].items():
        print(f"  earnings only, {k:<26} R2 {e['r2']:.3f}  {e['elo_per_doubling']:+.0f} Elo per doubling  rho {e['spearman']:+.2f}")
    print("  stability:", {k: round(v, 2) for k, v in report["vintage_stability"].items()})
    print("  five-feature CV R2:", {k: round(v["cv_r2"], 2) for k, v in report["five_feature_model_2024"].items()})
    print("  most aura for the money:", report["most_aura_for_the_money"])
    print("  least aura for the money:", report["least_aura_for_the_money"])


if __name__ == "__main__":
    main()
