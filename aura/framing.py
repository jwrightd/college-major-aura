"""Exploratory: does the wording of the question change who has aura?

    python -m aura.framing

The pre-registered check only asked whether the three framings give similar
rankings overall. They do, but individual majors move a lot between the
"party" framing (presence, mystique, cool) and the "consensus" framing (what
most students would call impressive). This script puts an interval on each
major's shift, resampling pairs so all three framings share each draw.

Writes results/framing_shift.csv and results/framing.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from aura import RESULTS
from aura.bt import ELO_SCALE, PRIOR_SD, _newton, aggregate
from aura.data import load_majors
from aura.ingest import load_matches
from aura.prompts import VARIANT_ORDER


def main(n_boot: int = 500, seed: int = 0) -> None:
    majors = load_majors()
    codes = majors["code"].to_numpy()
    n = len(codes)
    matches = load_matches()

    counts = {v: aggregate(matches[matches["variant"] == v], codes) for v in VARIANT_ORDER}
    n_pairs = {c.n_pairs for c in counts.values()}
    assert len(n_pairs) == 1, "every pair should be judged under every framing"
    n_pairs = n_pairs.pop()

    point = {v: _newton(c, n, None, PRIOR_SD, True) for v, c in counts.items()}
    rng = np.random.default_rng(seed)
    draws = {v: np.empty((n_boot, n)) for v in VARIANT_ORDER}
    for b in range(n_boot):
        resample = rng.multinomial(n_pairs, np.full(n_pairs, 1.0 / n_pairs))
        for v, c in counts.items():
            w = resample[c.pair].astype(float)
            draws[v][b] = _newton(c, n, w, PRIOR_SD, True, theta0=point[v][0], gamma0=point[v][1])[0]

    out = majors[["code", "major", "category"]].copy()
    for v in VARIANT_ORDER:
        out[f"elo_{v}"] = 1500 + ELO_SCALE * point[v][0]
    shift_draws = ELO_SCALE * (draws["party"] - draws["consensus"])
    out["shift"] = out["elo_party"] - out["elo_consensus"]
    out["shift_lo"], out["shift_hi"] = np.percentile(shift_draws, [2.5, 97.5], axis=0)
    out["clear"] = (out["shift_lo"] > 0) | (out["shift_hi"] < 0)
    out = out.sort_values("shift", ascending=False)
    out.round(1).to_csv(RESULTS / "framing_shift.csv", index=False)

    by_cat = out.groupby("category")["shift"].agg(["mean", "size"]).sort_values("mean", ascending=False)
    report = {
        "definition": "shift = Elo under the party framing minus Elo under the consensus framing",
        "n_boot": n_boot,
        "shift_sd_elo": float(out["shift"].std()),
        "share_of_majors_with_clear_shift": float(out["clear"].mean()),
        "order_effect_log_odds_by_framing": {v: float(point[v][1]) for v in VARIANT_ORDER},
        "mean_shift_by_category": {k: float(v) for k, v in by_cat["mean"].items()},
        "largest_party_gains": out.head(8)[["major", "shift"]].round(0).values.tolist(),
        "largest_consensus_gains": out.tail(8)[["major", "shift"]].round(0).values.tolist()[::-1],
    }
    (RESULTS / "framing.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"shift SD {report['shift_sd_elo']:.0f} Elo; {report['share_of_majors_with_clear_shift']:.0%} of majors shift clearly")
    print("more aura at a party:", [f"{m} (+{s:.0f})" for m, s in report["largest_party_gains"]])
    print("more aura by reputation:", [f"{m} ({s:.0f})" for m, s in report["largest_consensus_gains"]])
    print(by_cat.round(0).to_string())


if __name__ == "__main__":
    main()
