"""Validate judges' answer files and merge them into data/matches.csv.

    python -m aura.ingest            # merge every valid batch, report the rest
    python -m aura.ingest --pending  # list batches still waiting on a judge

An answer file is accepted only if it has exactly one A/B answer for every
item in its batch. Anything else is reported and left out, to be re-run.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from aura import DATA
from aura.schedule import batch_name, schedule_path

MATCHES_PATH = DATA / "matches.csv"
ANSWER_LINE = re.compile(r"^\s*(\d{1,4})\s*[|:.,)\-]?\s*([ABab])\s*$")


def parse_answers(path: Path) -> tuple[dict[int, str], list[str]]:
    """Return ({item: 'A' or 'B'}, problems)."""
    answers: dict[int, str] = {}
    problems: list[str] = []
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        m = ANSWER_LINE.match(raw)
        if not m:
            problems.append(f"unreadable line: {raw.strip()[:40]!r}")
            continue
        item, choice = int(m.group(1)), m.group(2).upper()
        if item in answers:
            problems.append(f"item {item} answered twice")
        answers[item] = choice
    return answers, problems


def phases() -> list[int]:
    return [p for p in (1, 2) if schedule_path(p).exists()]


def collect() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Merge all valid batches. Returns (matches, pending batch ids, malformed reports)."""
    frames, pending, malformed = [], [], []
    for phase in phases():
        sched = pd.read_csv(schedule_path(phase))
        for (judge, variant, batch), grp in sched.groupby(["judge", "variant", "batch"]):
            name = batch_name(judge, variant, batch)
            tag = f"p{phase}/{name}"
            path = DATA / "answers" / f"p{phase}" / name
            if not path.exists():
                pending.append(tag)
                continue
            answers, problems = parse_answers(path)
            expected = set(grp["item"])
            missing = expected - set(answers)
            extra = set(answers) - expected
            if missing:
                problems.append(f"{len(missing)} items missing")
            if extra:
                problems.append(f"{len(extra)} unknown items")
            if problems:
                malformed.append(f"{tag}: " + "; ".join(sorted(set(problems))[:4]))
                continue
            out = grp.copy()
            out["first_won"] = out["item"].map(lambda i: int(answers[i] == "A"))
            frames.append(out)
    if frames:
        matches = pd.concat(frames, ignore_index=True)
        first = matches["first_won"] == 1
        matches["winner"] = matches["code_a"].where(first, matches["code_b"])
        matches["loser"] = matches["code_b"].where(first, matches["code_a"])
    else:
        matches = pd.DataFrame()
    return matches, pending, malformed


def load_matches() -> pd.DataFrame:
    return pd.read_csv(MATCHES_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pending", action="store_true", help="only list pending batches")
    args = parser.parse_args()

    matches, pending, malformed = collect()
    if args.pending:
        print("\n".join(pending + [m.split(":")[0] for m in malformed]))
        return
    if len(matches):
        matches.to_csv(MATCHES_PATH, index=False)
    done = matches.groupby(["phase", "judge", "variant", "batch"]).ngroups if len(matches) else 0
    print(f"{len(matches)} judgments from {done} batches merged; {len(pending)} pending; {len(malformed)} malformed")
    for line in malformed:
        print("  malformed", line)


if __name__ == "__main__":
    main()
