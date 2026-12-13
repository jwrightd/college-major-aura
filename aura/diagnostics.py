"""The checks fixed in PREREGISTRATION.md, plus one exploratory extra.

    python -m aura.diagnostics   # writes results/diagnostics.json

1. Position bias            4. Framing robustness
2. Order consistency        5. Predictive validity (cross-validated)
3. Judge agreement          6. Split-half reliability
Exploratory: circular triads (A beats B beats C beats A).
"""

from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import cohen_kappa_score

from aura import RESULTS
from aura.bt import aggregate, fit_bt, predict
from aura.data import load_majors
from aura.ingest import load_matches
from aura.prompts import JUDGES, VARIANT_ORDER


def with_pair(matches: pd.DataFrame) -> pd.DataFrame:
    out = matches.copy()
    out["lo"] = np.minimum(out["code_a"], out["code_b"])
    out["hi"] = np.maximum(out["code_a"], out["code_b"])
    out["pair"] = out["lo"].astype(str) + "-" + out["hi"].astype(str)
    out["lo_won"] = (out["winner"] == out["lo"]).astype(int)
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def position_bias(matches: pd.DataFrame, codes: np.ndarray) -> dict:
    out = {}
    for judge in JUDGES + ["all"]:
        sub = matches if judge == "all" else matches[matches["judge"] == judge]
        k, n = int(sub["first_won"].sum()), len(sub)
        lo, hi = wilson(k, n)
        out[judge] = {
            "n": n,
            "first_option_rate": k / n,
            "ci95": [lo, hi],
            "order_effect_log_odds": fit_bt(sub, codes).gamma,
        }
    return out


def order_consistency(matches: pd.DataFrame) -> dict:
    """Share of (judge, pair) where the judge picked the same major in both orders."""
    m = with_pair(matches)
    same = m.groupby(["judge", "pair"])["lo_won"].nunique().eq(1)
    out = {judge: float(same.xs(judge, level="judge").mean()) for judge in JUDGES}
    out["all"] = float(same.mean())
    # A judge who always picks the first option scores 0 here; a coin scores 0.5.
    return out


def judge_agreement(matches: pd.DataFrame, codes: np.ndarray) -> dict:
    wide = matches.pivot_table(index=["code_a", "code_b"], columns="judge", values="first_won", aggfunc="first").dropna()
    fits = {j: fit_bt(matches[matches["judge"] == j], codes).theta for j in JUDGES}
    pairs = {}
    for a, b in combinations(JUDGES, 2):
        rho = spearmanr(fits[a], fits[b])[0]
        tau = kendalltau(fits[a], fits[b])[0]
        pairs[f"{a}-{b}"] = {
            "judgment_agreement": float((wide[a] == wide[b]).mean()),
            "cohen_kappa": float(cohen_kappa_score(wide[a], wide[b])),
            "rating_spearman": float(rho),
            "rating_kendall": float(tau),
        }
    m = with_pair(matches)
    votes = m.groupby("pair")["lo_won"].agg(["sum", "size"])
    unanimous = ((votes["sum"] == 0) | (votes["sum"] == votes["size"])).mean()
    return {"pairs": pairs, "unanimous_pair_share": float(unanimous), "n_presentations": int(len(wide))}


def framing_robustness(matches: pd.DataFrame, codes: np.ndarray) -> dict:
    fits = {v: fit_bt(matches[matches["variant"] == v], codes).theta for v in VARIANT_ORDER}
    return {f"{a}-{b}": float(spearmanr(fits[a], fits[b])[0]) for a, b in combinations(VARIANT_ORDER, 2)}


def cross_validate(matches: pd.DataFrame, codes: np.ndarray, k: int = 5, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Hold out whole pairs, fit on the rest, score the held-out judgments."""
    m = with_pair(matches).reset_index(drop=True)
    idx = {int(c): i for i, c in enumerate(codes)}
    pairs = m["pair"].unique()
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(pairs, rng.permutation(len(pairs)) % k))
    fold = m["pair"].map(fold_of).to_numpy()

    prob = np.empty(len(m))
    for f in range(k):
        train, test = m[fold != f], m[fold == f]
        fit = fit_bt(train, codes)
        ia = test["code_a"].map(idx).to_numpy()
        ib = test["code_b"].map(idx).to_numpy()
        prob[fold == f] = predict(fit.theta, fit.gamma, ia, ib)

    y = m["first_won"].to_numpy()
    eps = 1e-12
    hit = (prob > 0.5) == (y == 1)
    logloss = -(y * np.log(prob + eps) + (1 - y) * np.log(1 - prob + eps))

    # Ceiling: the best any per-pair predictor could do, given that judges
    # sometimes disagree with each other and with themselves on a pair.
    votes = m.groupby("pair")["lo_won"].agg(["sum", "size"])
    ceiling = float((np.maximum(votes["sum"], votes["size"] - votes["sum"]).sum()) / votes["size"].sum())

    summary = {
        "folds": k,
        "accuracy": float(hit.mean()),
        "log_loss": float(logloss.mean()),
        "brier": float(np.mean((prob - y) ** 2)),
        "coin_flip_accuracy": 0.5,
        "coin_flip_log_loss": float(np.log(2)),
        "accuracy_ceiling": ceiling,
        "by_phase": {
            int(p): {"accuracy": float(hit[m["phase"] == p].mean()), "log_loss": float(logloss[m["phase"] == p].mean())}
            for p in sorted(m["phase"].unique())
        },
    }
    bins = pd.cut(prob, np.linspace(0, 1, 11), include_lowest=True)
    calib = (
        pd.DataFrame({"bin": bins, "predicted": prob, "observed": y})
        .groupby("bin", observed=True)
        .agg(predicted=("predicted", "mean"), observed=("observed", "mean"), n=("observed", "size"))
        .reset_index(drop=True)
    )
    return summary, calib


def split_half(matches: pd.DataFrame, codes: np.ndarray, n_splits: int = 50, seed: int = 0) -> dict:
    m = with_pair(matches)
    pairs = m["pair"].unique()
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_splits):
        half = set(rng.permutation(pairs)[: len(pairs) // 2])
        mask = m["pair"].isin(half)
        a, b = fit_bt(m[mask], codes).theta, fit_bt(m[~mask], codes).theta
        rhos.append(spearmanr(a, b)[0])
    r = float(np.mean(rhos))
    return {"n_splits": n_splits, "half_spearman": r, "spearman_brown": 2 * r / (1 + r)}


def circular_triads(matches: pd.DataFrame, codes: np.ndarray, n_examples: int = 5) -> dict:
    """Exploratory. Triangles in the comparison graph whose majority results form a cycle."""
    names = load_majors().set_index("code")["major"]
    m = with_pair(matches)
    votes = m.groupby(["lo", "hi"])["lo_won"].agg(["sum", "size"]).reset_index()
    beats: dict[tuple[int, int], float] = {}  # (winner, loser) -> majority share
    nbrs: dict[int, set[int]] = {}
    for row in votes.itertuples():
        share = row.sum / row.size
        if share == 0.5:
            continue
        w, l = (row.lo, row.hi) if share > 0.5 else (row.hi, row.lo)
        beats[(w, l)] = max(share, 1 - share)
        nbrs.setdefault(row.lo, set()).add(row.hi)
        nbrs.setdefault(row.hi, set()).add(row.lo)

    total, cycles = 0, []
    for a in sorted(nbrs):
        for b in sorted(x for x in nbrs[a] if x > a):
            for c in sorted(x for x in nbrs[a] & nbrs[b] if x > b):
                total += 1
                for x, y, z in ((a, b, c), (a, c, b)):
                    if (x, y) in beats and (y, z) in beats and (z, x) in beats:
                        strength = min(beats[(x, y)], beats[(y, z)], beats[(z, x)])
                        cycles.append((strength, x, y, z))
    cycles.sort(reverse=True)
    return {
        "triangles": total,
        "circular": len(cycles),
        "circular_share": len(cycles) / total if total else None,
        "random_judge_share": 0.25,
        "examples": [
            {"cycle": f"{names[x]} > {names[y]} > {names[z]} > {names[x]}", "weakest_majority": round(s, 2)}
            for s, x, y, z in cycles[:n_examples]
        ],
    }


def run_all(matches: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    codes = load_majors()["code"].to_numpy()
    cv, calib = cross_validate(matches, codes)
    report = {
        "n_judgments": int(len(matches)),
        "position_bias": position_bias(matches, codes),
        "order_consistency": order_consistency(matches),
        "judge_agreement": judge_agreement(matches, codes),
        "framing_robustness_spearman": framing_robustness(matches, codes),
        "cross_validation": cv,
        "split_half": split_half(matches, codes),
        "circular_triads_exploratory": circular_triads(matches, codes),
        "by_phase": by_phase(matches),
    }
    return report, calib


def by_phase(matches: pd.DataFrame) -> dict:
    """Bias, consistency and judgment-level agreement, split into random pairs
    (phase 1) and close pairs (phase 2). Ratings are not refit per phase."""
    out = {}
    for phase, sub in matches.groupby("phase"):
        wide = sub.pivot_table(index=["code_a", "code_b"], columns="judge", values="first_won", aggfunc="first").dropna()
        consistency = order_consistency(sub)
        out[int(phase)] = {
            "first_option_rate": {j: float(sub.loc[sub["judge"] == j, "first_won"].mean()) for j in JUDGES},
            "order_consistency": {j: consistency[j] for j in JUDGES},
            "judgment_agreement": {f"{a}-{b}": float((wide[a] == wide[b]).mean()) for a, b in combinations(JUDGES, 2)},
            "cohen_kappa": {f"{a}-{b}": float(cohen_kappa_score(wide[a], wide[b])) for a, b in combinations(JUDGES, 2)},
        }
    return out


def main() -> None:
    matches = load_matches()
    report, calib = run_all(matches)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    calib.round(4).to_csv(RESULTS / "calibration.csv", index=False)

    pb, oc, ja = report["position_bias"], report["order_consistency"], report["judge_agreement"]
    print("position bias (first-option rate):", {j: round(pb[j]["first_option_rate"], 3) for j in pb})
    print("order consistency:", {j: round(v, 3) for j, v in oc.items()})
    for k, v in ja["pairs"].items():
        print(f"  {k}: kappa {v['cohen_kappa']:.2f}, rating rho {v['rating_spearman']:.3f}")
    print("unanimous pairs:", round(ja["unanimous_pair_share"], 3))
    print("framing rho:", {k: round(v, 3) for k, v in report["framing_robustness_spearman"].items()})
    cv = report["cross_validation"]
    print(f"held-out accuracy {cv['accuracy']:.3f} (ceiling {cv['accuracy_ceiling']:.3f}), log loss {cv['log_loss']:.3f} vs {cv['coin_flip_log_loss']:.3f}")
    print("  by phase:", {p: round(v["accuracy"], 3) for p, v in cv["by_phase"].items()})
    sh = report["split_half"]
    print(f"split-half rho {sh['half_spearman']:.3f}, Spearman-Brown {sh['spearman_brown']:.3f}")
    ct = report["circular_triads_exploratory"]
    print(f"circular triads: {ct['circular']} of {ct['triangles']} ({ct['circular_share']:.1%})")
    for ex in ct["examples"]:
        print("  ", ex["cycle"], ex["weakest_majority"])
    for phase, v in report["by_phase"].items():
        print(
            f"phase {phase}: first-option rate {({j: round(x, 2) for j, x in v['first_option_rate'].items()})},",
            f"kappa {({k: round(x, 2) for k, x in v['cohen_kappa'].items()})}",
        )


if __name__ == "__main__":
    main()
