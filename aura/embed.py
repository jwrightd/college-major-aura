"""Independent cross-check: project major names onto an aura axis in
sentence-embedding space (semantic projection, Grand et al. 2022).

    python -m aura.embed

No judge is involved. The axis is the difference between the mean embedding
of high-aura descriptions and the mean embedding of low-aura ones; each major
is scored by where its sentence falls along that axis. Writes
results/embedding.csv and results/embedding.json.

Needs the optional dependency: pip install sentence-transformers
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from aura import RESULTS
from aura.data import load_majors

MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Anchor words were fixed before looking at how the projection correlates
# with the tournament ratings.
HIGH = ["effortlessly cool", "mysterious", "magnetic", "charismatic", "captivating", "iconic", "legendary", "enigmatic", "impressive", "intriguing"]
LOW = ["boring", "forgettable", "awkward", "try-hard", "corny", "bland", "ordinary", "dull", "cringe", "unremarkable"]

ANCHOR_TEMPLATES = ["{}", "That person is {}.", "Their whole vibe is {}."]
MAJOR_TEMPLATES = ["{}", "I am majoring in {}.", "a student who studies {}"]


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main() -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL)
    encode = lambda texts: unit(np.asarray(model.encode(texts, show_progress_bar=False)))

    def anchor_mean(words: list[str]) -> np.ndarray:
        return encode([t.format(w) for w in words for t in ANCHOR_TEMPLATES]).mean(axis=0)

    axis = anchor_mean(HIGH) - anchor_mean(LOW)
    axis /= np.linalg.norm(axis)

    majors = load_majors()[["code", "major"]]
    per_template = np.column_stack([encode([t.format(m) for m in majors["major"]]) @ axis for t in MAJOR_TEMPLATES])
    majors["projection"] = per_template.mean(axis=1)

    ratings = pd.read_csv(RESULTS / "ratings.csv")
    df = ratings.merge(majors[["code", "projection"]], on="code")
    df["projection_rank"] = df["projection"].rank(ascending=False).astype(int)

    rho, p = spearmanr(df["projection"], df["elo"])
    # Uncertainty on rho: bootstrap over majors.
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(df), size=(2000, len(df)))
    boots = [spearmanr(df["projection"].to_numpy()[i], df["elo"].to_numpy()[i])[0] for i in idx]
    lo, hi = np.percentile(boots, [2.5, 97.5])

    report = {
        "model": MODEL,
        "n_majors": int(len(df)),
        "spearman_with_elo": float(rho),
        "spearman_ci95": [float(lo), float(hi)],
        "p_value": float(p),
        "spearman_by_template": {
            t: float(spearmanr(per_template[:, k], ratings.set_index("code").loc[majors["code"], "elo"])[0])
            for k, t in enumerate(MAJOR_TEMPLATES)
        },
        "spearman_by_judge": {
            c.replace("elo_", ""): float(spearmanr(df["projection"], df[c])[0])
            for c in df.columns
            if c.startswith("elo_") and c not in ("elo_lo", "elo_hi")
        },
        "high_anchors": HIGH,
        "low_anchors": LOW,
    }
    out = df[["code", "major", "category", "elo", "rank", "projection", "projection_rank"]].copy()
    out["rank_gap"] = out["rank"] - out["projection_rank"]
    out.round(4).sort_values("projection", ascending=False).to_csv(RESULTS / "embedding.csv", index=False)
    (RESULTS / "embedding.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"Spearman(projection, Elo) = {rho:.3f}  [95% CI {lo:.3f}, {hi:.3f}]  p = {p:.2g}")
    print("by template:", {k: round(v, 3) for k, v in report["spearman_by_template"].items()})
    print("by judge / framing:", {k: round(v, 3) for k, v in report["spearman_by_judge"].items()})
    top = out.sort_values("projection", ascending=False)
    print("embedding top 10:", top["major"].head(10).tolist())
    print("embedding bottom 10:", top["major"].tail(10).tolist())
    print("embedding rates higher than judges:", out.nlargest(6, "rank_gap")["major"].tolist())
    print("judges rate higher than embedding:", out.nsmallest(6, "rank_gap")["major"].tolist())


if __name__ == "__main__":
    main()
