# Protocol, written before any judgments were collected

This file was committed before the tournament ran. Anything the analysis does
that is not described here is flagged as exploratory in the write-up.

## What is being measured

**Aura**: the effortless presence, mystique and cool factor that a college
major lends the person who says they study it. It is a perception, so the
target is the *consensus perception*, measured reproducibly and with error
bars. It is not a claim about the students or about the worth of any field.

## Items

All 173 majors in FiveThirtyEight's `recent-grads.csv` (American Community
Survey major codes), using the cleaned names in `data/majors.csv`. No major
is dropped, including the vague ones ("Miscellaneous Engineering").

## Judges

Three language models of different sizes, each run as an independent agent
with no memory of other batches: `haiku`, `sonnet`, `opus` (Anthropic Claude
models). Each judgment is a forced choice between two majors. No ties, no
explanations, no scores.

## Design

- **Phase 1, random.** 12 rounds of random matchings over the 173 majors,
  no pair repeated: 1,032 unique pairs, 12 opponents per major.
- **Phase 2, adaptive.** Fit ratings on phase 1, then 12 Swiss-style rounds
  that pair majors with similar ratings and have not met: 1,032 more pairs.
  Close matchups carry the most information about local order.
- **Both orders.** Every pair is shown to every judge twice, once as (A, B)
  and once as (B, A), in different batches.
- **Three framings of the question** (`aura/prompts.py`): bare slang, a party
  scenario with a definition, and a what-would-most-students-say framing.
  Framings rotate across judges in a Latin square, so each pair is judged
  under all three framings and each judge uses each framing equally.
- Total: 2,064 pairs x 2 orders x 3 judges = 12,384 judgments.

## Rating model

Bradley-Terry with an order effect:

    logit P(first-listed major wins) = theta_first - theta_second + gamma

fit by penalised maximum likelihood (weak Gaussian prior on theta so that
undefeated majors stay finite). Ratings are reported on the Elo scale,
`1500 + 400 * log10(e) * theta`. Uncertainty comes from a cluster bootstrap
that resamples unique pairs, so the six judgments of one pair stay together.

## Checks fixed in advance

1. Position bias: how often each judge picks the first-listed major.
2. Order consistency: how often a judge picks the same major in both orders.
3. Judge agreement: per-judge ratings compared by Spearman correlation, and
   judgment-level agreement by Cohen's kappa.
4. Framing robustness: ratings fit separately per framing, compared by
   Spearman correlation.
5. Predictive validity: held-out accuracy and log loss of the rating model
   under cross-validation over pairs, against a coin-flip baseline.
6. Split-half reliability of the final ranking.

## Secondary analyses

- What predicts aura: regress the ratings on job-market features (earnings,
  unemployment, gender split, size, share in degree-level jobs) with
  cross-validation, and report feature attributions.
- Cross-check against an independent measure: projection of major names onto
  an aura axis in sentence-embedding space.

## Exclusions

A batch is re-run only if its answer file is malformed (missing items or
values other than A/B). No judgment is dropped for being surprising.

## Known limitations

- All three judges come from one model family, so shared biases cannot be
  separated from consensus. No human votes yet.
- Judges see only the major's name. Names carry their own connotations.
- The job-market data is from 2010-2012.
