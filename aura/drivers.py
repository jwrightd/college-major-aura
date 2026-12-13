"""What predicts aura? Regress the ratings on job-market features.

    python -m aura.drivers

Writes results/drivers.json (cross-validated fit, correlations, SHAP
importances), results/shap_values.csv, results/category_summary.csv and
results/aura_vs_earnings.csv.

Pre-registered: the job-market model. Exploratory: adding the major's
category, and the aura-for-the-money residuals.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aura import RESULTS
from aura.data import load_majors

FEATURES = {
    "log_median_earnings": "Median earnings (log)",
    "earnings_spread": "Earnings spread (P75-P25)/median",
    "unemployment_rate": "Unemployment rate",
    "share_women": "Share of women",
    "log_total_grads": "Number of graduates (log)",
    "college_job_share": "Share in degree-level jobs",
    "low_wage_share": "Share in low-wage jobs",
    "part_time_share": "Share working part time",
}


def feature_table() -> pd.DataFrame:
    m = load_majors()
    ratings = pd.read_csv(RESULTS / "ratings.csv")[["code", "elo", "elo_lo", "elo_hi", "rank", "tier"]]
    df = m.merge(ratings, on="code")
    df["log_median_earnings"] = np.log(df["median_earnings"])
    df["earnings_spread"] = (df["p75_earnings"] - df["p25_earnings"]) / df["median_earnings"]
    df["log_total_grads"] = np.log(df["total_grads"])
    return df


def models() -> dict:
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=0),
        ),
        "gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=0),
        ),
    }


def cv_scores(X: pd.DataFrame, y: np.ndarray, repeats: int = 10) -> dict:
    """Repeated 5-fold CV. R^2 is computed on pooled out-of-fold predictions per repeat."""
    out = {}
    for name, model in models().items():
        r2s, maes = [], []
        for rep in range(repeats):
            cv = RepeatedKFold(n_splits=5, n_repeats=1, random_state=rep)
            pred = cross_val_predict(model, X, y, cv=cv)
            r2s.append(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
            maes.append(np.mean(np.abs(y - pred)))
        out[name] = {"cv_r2": float(np.mean(r2s)), "cv_r2_sd": float(np.std(r2s)), "cv_mae_elo": float(np.mean(maes))}
    return out


def main() -> None:
    df = feature_table()
    cols = list(FEATURES)
    X, y = df[cols], df["elo"].to_numpy()

    report: dict = {"n_majors": int(len(df)), "target": "Elo (pooled Bradley-Terry rating)"}

    # Simple rank correlations first: transparent, no model.
    report["spearman_with_elo"] = {}
    for c in cols:
        ok = df[c].notna()
        rho, p = spearmanr(df.loc[ok, c], y[ok])
        report["spearman_with_elo"][c] = {"rho": float(rho), "p": float(p)}

    report["job_market_model"] = cv_scores(X, y)

    # Exploratory: how much more does the broad category explain?
    Xcat = pd.concat([X, pd.get_dummies(df["category"], dtype=float)], axis=1)
    report["with_category_exploratory"] = cv_scores(Xcat, y)
    report["category_only_r2_in_sample"] = float(
        1 - df.groupby("category")["elo"].transform(lambda s: ((s - s.mean()) ** 2)).sum() / np.sum((y - y.mean()) ** 2)
    )

    # SHAP on the boosted model fit to all majors.
    imputer = SimpleImputer(strategy="median").fit(X)
    Xi = pd.DataFrame(imputer.transform(X), columns=cols)
    gbr = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=0).fit(Xi, y)
    sv = shap.TreeExplainer(gbr).shap_values(Xi)
    importance = np.abs(sv).mean(axis=0)
    report["shap_mean_abs_elo"] = {c: float(v) for c, v in sorted(zip(cols, importance), key=lambda t: -t[1])}
    report["feature_labels"] = FEATURES

    long = pd.DataFrame(
        {
            "code": np.repeat(df["code"].to_numpy(), len(cols)),
            "major": np.repeat(df["major"].to_numpy(), len(cols)),
            "feature": np.tile(cols, len(df)),
            "value": Xi.to_numpy().ravel(),
            "shap": sv.ravel(),
        }
    )
    long.round(4).to_csv(RESULTS / "shap_values.csv", index=False)

    # Category summary.
    cat = (
        df.groupby("category")
        .agg(n=("elo", "size"), mean_elo=("elo", "mean"), best=("elo", "max"), worst=("elo", "min"), median_earnings=("median_earnings", "median"))
        .sort_values("mean_elo", ascending=False)
    )
    cat["top_major"] = df.loc[df.groupby("category")["elo"].idxmax()].set_index("category")["major"]
    cat["bottom_major"] = df.loc[df.groupby("category")["elo"].idxmin()].set_index("category")["major"]
    cat.round(1).to_csv(RESULTS / "category_summary.csv")

    # Exploratory: aura relative to what earnings alone would predict.
    slope, intercept = np.polyfit(df["log_median_earnings"], y, 1)
    df["elo_expected_from_earnings"] = intercept + slope * df["log_median_earnings"]
    df["aura_surplus"] = df["elo"] - df["elo_expected_from_earnings"]
    rho_e, _ = spearmanr(df["median_earnings"], y)
    report["earnings_only"] = {
        "elo_per_doubling_of_earnings": float(slope * np.log(2)),
        "r2": float(np.corrcoef(df["log_median_earnings"], y)[0, 1] ** 2),
        "spearman": float(rho_e),
    }
    keep = ["code", "major", "category", "median_earnings", "elo", "rank", "tier", "elo_expected_from_earnings", "aura_surplus"]
    df[keep].sort_values("aura_surplus", ascending=False).round(1).to_csv(RESULTS / "aura_vs_earnings.csv", index=False)

    (RESULTS / "drivers.json").write_text(json.dumps(report, indent=2) + "\n")

    print("rank correlation with Elo:")
    for c, v in sorted(report["spearman_with_elo"].items(), key=lambda t: -abs(t[1]["rho"])):
        print(f"  {FEATURES[c]:<36} rho {v['rho']:+.2f}  p {v['p']:.3g}")
    print("cross-validated R^2, job-market features:", {k: round(v["cv_r2"], 3) for k, v in report["job_market_model"].items()})
    print("cross-validated R^2, plus category:", {k: round(v["cv_r2"], 3) for k, v in report["with_category_exploratory"].items()})
    print("category alone, in-sample R^2:", round(report["category_only_r2_in_sample"], 3))
    print("mean |SHAP| in Elo points:", {k: round(v) for k, v in report["shap_mean_abs_elo"].items()})
    print(cat[["n", "mean_elo", "top_major", "bottom_major"]].round(0).to_string())
    print("most aura for the money:", df.nlargest(6, "aura_surplus")["major"].tolist())
    print("least aura for the money:", df.nsmallest(6, "aura_surplus")["major"].tolist())


if __name__ == "__main__":
    main()
