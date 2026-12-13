"""The exact wording shown to judges."""

JUDGES = ["haiku", "sonnet", "opus"]

# Three framings of the same question. Kept short on purpose: the judge sees
# the framing once at the top of a batch, then the pairs.
VARIANTS = {
    "bare": "Which of these two college majors has more aura?",
    "party": (
        "Someone at a party tells you what they are majoring in. Aura is the "
        "effortless presence, mystique and cool factor a person gives off. "
        "Which of these two answers gives them more aura?"
    ),
    "consensus": (
        "Think about how US college students in general see different majors. "
        "Which of these two majors would most of them say has more aura, "
        "meaning it comes across as cooler, more impressive and more intriguing?"
    ),
}
VARIANT_ORDER = ["bare", "party", "consensus"]

BATCH_HEADER = """\
QUESTION
{question}

For every numbered pair below, answer A or B. Forced choice: no ties, no skips.

PAIRS
"""

# Instructions given to each judge agent. Paths are filled in per batch.
AGENT_PROMPT = """\
You are a judge in a pairwise-comparison study.

Read this file: {batch_path}

It has one question and {n} numbered pairs of college majors. For every pair,
decide which option better answers the question. Make each call yourself from
your own sense of the two majors. Do not write or run code to decide, do not
search the web, and do not open any other file.

Then write your answers to: {answer_path}

One line per pair, in the same order, formatted as the pair number, a space,
then A or B. Example line: 017 B

Every pair needs exactly one answer. When the file is written, reply with only
the word done and the number of lines you wrote."""
