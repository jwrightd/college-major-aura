"""Build the tournament schedule and the batch files judges read.

    python -m aura.schedule phase1   # 12 random rounds
    python -m aura.schedule phase2   # 12 Swiss rounds on phase-1 ratings

Each phase writes data/schedule_p<N>.csv (one row per judgment to collect) and
one text file per batch under data/batches/p<N>/.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from aura import DATA
from aura.data import load_majors
from aura.prompts import BATCH_HEADER, JUDGES, VARIANT_ORDER, VARIANTS

ROUNDS_PER_PHASE = 12
BATCHES_PER_HALF = 2  # each (judge, framing) gets 2 batches per presentation order
SEED = 20261212


def greedy_matching(order: list[int], seen: set[tuple[int, int]]) -> list[tuple[int, int]]:
    """Pair each item with the next unpaired item in `order` it has not met."""
    unpaired = list(order)
    pairs = []
    while len(unpaired) > 1:
        i = unpaired.pop(0)
        for k, j in enumerate(unpaired):
            key = (min(i, j), max(i, j))
            if key not in seen:
                pairs.append(key)
                unpaired.pop(k)
                break
    return pairs


def make_rounds(
    n: int,
    rounds: int,
    rng: np.random.Generator,
    seen: set[tuple[int, int]],
    theta: np.ndarray | None = None,
    noise: float = 0.25,
) -> list[tuple[int, int]]:
    """Rounds of matchings with no repeated pair.

    With `theta` the rounds are Swiss-style: items are sorted by rating plus a
    little noise and paired with their neighbours. Without it they are random.
    With an odd number of items one sits out each round, chosen from those who
    have sat out least.
    """
    seen = set(seen)
    byes = np.zeros(n, dtype=int)
    out: list[tuple[int, int]] = []
    for _ in range(rounds):
        for _attempt in range(200):
            active = np.arange(n)
            bye = None
            if n % 2 == 1:
                candidates = np.flatnonzero(byes == byes.min())
                bye = int(rng.choice(candidates))
                active = active[active != bye]
            if theta is None:
                order = rng.permutation(active)
            else:
                jitter = rng.normal(0.0, noise * np.std(theta), size=n)
                order = active[np.argsort(-(theta + jitter)[active])]
            pairs = greedy_matching([int(i) for i in order], seen)
            if len(pairs) == len(active) // 2:
                break
        else:
            raise RuntimeError("could not build a full round without repeats")
        if bye is not None:
            byes[bye] += 1
        seen.update(pairs)
        out.extend(pairs)
    return out


def build_schedule(pairs: list[tuple[int, int]], codes: np.ndarray, phase: int, rng: np.random.Generator) -> pd.DataFrame:
    """Expand unique pairs into the judgments each judge has to make."""
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    rows = []
    for j, judge in enumerate(JUDGES):
        for g in range(3):
            # Latin square: pair group g gets a different framing for each judge.
            variant = VARIANT_ORDER[(g + j) % 3]
            group = pairs[g::3]
            first_batch = rng.permutation(len(group)) % BATCHES_PER_HALF
            second_batch = rng.permutation(len(group)) % BATCHES_PER_HALF + BATCHES_PER_HALF
            flip = rng.random(len(group)) < 0.5
            for k, (x, y) in enumerate(group):
                a, b = (y, x) if flip[k] else (x, y)
                rows.append((phase, judge, variant, int(first_batch[k]), codes[a], codes[b]))
                rows.append((phase, judge, variant, int(second_batch[k]), codes[b], codes[a]))
    sched = pd.DataFrame(rows, columns=["phase", "judge", "variant", "batch", "code_a", "code_b"])
    # Shuffle within each batch, then number the items.
    sched = sched.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    sched = sched.sort_values(["judge", "variant", "batch"], kind="stable").reset_index(drop=True)
    sched["item"] = sched.groupby(["judge", "variant", "batch"]).cumcount() + 1
    return sched[["phase", "judge", "variant", "batch", "item", "code_a", "code_b"]]


def batch_name(judge: str, variant: str, batch: int) -> str:
    return f"{judge}_{variant}_{batch}.txt"


def write_batches(sched: pd.DataFrame, phase: int) -> int:
    names = load_majors().set_index("code")["major"]
    out_dir = DATA / "batches" / f"p{phase}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (DATA / "answers" / f"p{phase}").mkdir(parents=True, exist_ok=True)
    count = 0
    for (judge, variant, batch), grp in sched.groupby(["judge", "variant", "batch"]):
        lines = [BATCH_HEADER.format(question=VARIANTS[variant])]
        for row in grp.itertuples():
            lines.append(f"{row.item:03d} | A: {names[row.code_a]} | B: {names[row.code_b]}\n")
        (out_dir / batch_name(judge, variant, batch)).write_text("".join(lines))
        count += 1
    return count


def schedule_path(phase: int):
    return DATA / f"schedule_p{phase}.csv"


def existing_pairs(code_to_idx: dict[int, int], phases: list[int]) -> set[tuple[int, int]]:
    seen = set()
    for p in phases:
        s = pd.read_csv(schedule_path(p))
        for a, b in zip(s["code_a"], s["code_b"]):
            i, j = code_to_idx[a], code_to_idx[b]
            seen.add((min(i, j), max(i, j)))
    return seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("phase", choices=["phase1", "phase2"])
    args = parser.parse_args()
    phase = int(args.phase[-1])

    majors = load_majors()
    codes = majors["code"].to_numpy()
    n = len(codes)
    rng = np.random.default_rng(SEED + phase)

    if phase == 1:
        pairs = make_rounds(n, ROUNDS_PER_PHASE, rng, seen=set())
    else:
        from aura.bt import fit_bt
        from aura.ingest import load_matches

        matches = load_matches()
        fit = fit_bt(matches, codes)
        code_to_idx = {int(c): i for i, c in enumerate(codes)}
        seen = existing_pairs(code_to_idx, [1])
        pairs = make_rounds(n, ROUNDS_PER_PHASE, rng, seen=seen, theta=fit.theta)

    sched = build_schedule(pairs, codes, phase, rng)
    sched.to_csv(schedule_path(phase), index=False)
    n_batches = write_batches(sched, phase)
    sizes = sched.groupby(["judge", "variant", "batch"]).size()
    print(
        f"phase {phase}: {len(pairs)} unique pairs, {len(sched)} judgments, "
        f"{n_batches} batches of {sizes.min()}-{sizes.max()} items"
    )


if __name__ == "__main__":
    main()
