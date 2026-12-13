# college-major-aura

Every college major in the US census list, ranked by aura.

173 majors played a 12,384-game pairwise tournament judged by three Claude
models. A Bradley-Terry model (the statistics behind Elo) turns the wins and
losses into ratings with error bars. The protocol was
[written down and committed](PREREGISTRATION.md) before a single judgment was
collected.

**What this is:** a reproducible measurement of what three language models
collectively think has aura, with honest uncertainty. **What it is not:** an
objective fact, a survey of real students, or a claim about the worth of any
field or the people in it. When the ranking is set beside a real poll of
2,000 US adults, [the two do not line up](#two-outside-checks).

![Top and bottom 20 majors by aura](figures/01_top_and_bottom.png)

## The ranking

Full table of all 173 with intervals: **[RANKING.md](RANKING.md)**
(data: [results/ratings.csv](results/ratings.csv), chart:
[figures/02_all_majors.png](figures/02_all_majors.png)).

| Rank | Major | Elo | 95% interval | Rank range | Record |
|---:|---|---:|---|---|---|
| 1 | Astronomy and Astrophysics | 2661 | 2594 to 2787 | 1 to 1 | 136-8 |
| 2 | Aerospace Engineering | 2452 | 2387 to 2559 | 2 to 4 | 122-22 |
| 3 | Film, Video and Photographic Arts | 2400 | 2307 to 2516 | 2 to 6 | 119-25 |
| 4 | Nuclear Engineering | 2342 | 2247 to 2469 | 3 to 8 | 114-30 |
| 5 | Physics | 2342 | 2251 to 2461 | 3 to 8 | 113-25 |
| 6 | Architecture | 2326 | 2254 to 2425 | 3 to 8 | 113-31 |
| 7 | Music | 2279 | 2219 to 2373 | 5 to 8 | 107-37 |
| 8 | Neuroscience | 2263 | 2198 to 2371 | 4 to 9 | 104-40 |
| 9 | Drama and Theater Arts | 2161 | 2073 to 2274 | 8 to 17 | 96-48 |
| 10 | Fine Arts | 2126 | 2059 to 2202 | 9 to 18 | 112-32 |
| ... | | | | | |
| 169 | Teacher Education: Multiple Levels | 630 | 526 to 707 | 166 to 171 | 24-120 |
| 170 | General Education | 548 | 433 to 625 | 169 to 173 | 24-120 |
| 171 | Early Childhood Education | 539 | 417 to 619 | 169 to 173 | 22-122 |
| 172 | Miscellaneous Education | 532 | 427 to 614 | 169 to 173 | 20-124 |
| 173 | Family and Consumer Sciences | 531 | 413 to 614 | 169 to 173 | 20-124 |

Where some large majors land: Computer Science 20th, Political Science 36th,
Mechanical Engineering 42nd, Economics 50th, Psychology 56th, English 57th,
Finance 63rd, Biology 72nd, Communications 93rd, Nursing 95th, Business
Management 127th, Accounting 145th.

Tiers (natural breaks in the ratings): S 18 majors, A 32, B 33, C 33, D 33,
F 24.

**How precise is it?** Astronomy and Astrophysics is first in every one of
1,000 bootstrap resamples. Below that, positions are fuzzy: the typical 95%
interval is 149 Elo points wide, which is about 16 places. Read "Physics is
5th" as "Physics is somewhere from 3rd to 8th". Last place is a four-way
toss-up: Family and Consumer Sciences finishes bottom in 32% of resamples,
Early Childhood Education and Miscellaneous Education in 25% each, and
General Education in 18%.

The record column is raw wins and losses. It does not decide the order by
itself, because the model accounts for who each major played: phase 2 pairs
majors against opponents of similar strength.

## Findings

### 1. Arts and physical sciences lead, education trails

![Aura by field](figures/06_fields.png)

Mean rating by field runs from Arts (2088) and Physical Sciences (1904) down
to Education (838). The field a major belongs to accounts for about half of
the variation in aura on its own (in-sample R² 0.55 across 16 fields).

### 2. Money barely buys aura

![Aura against median earnings](figures/03_aura_vs_earnings.png)

Median graduate earnings explain 7% of the variation in aura (Spearman 0.22).
The majors with the most aura for their pay are Film, Astronomy, Music, Drama
and Neuroscience. The least: Miscellaneous Education, General Education,
Family and Consumer Sciences and Court Reporting. Petroleum Engineering has
the highest pay in the data ($110K median) and ranks 31st.

### 3. There are two kinds of aura

![Party framing against consensus framing](figures/04_two_kinds_of_aura.png)

The same matchups were asked three ways. Overall rankings agree across
wordings (Spearman 0.83 to 0.93), but individual majors move a lot between
"who has more presence at a party?" and "what would most students say is
impressive?". Art History gains 930 Elo points at the party; Accounting,
Computer Science and Mechanical Engineering each lose about 700. Just over
half of all majors (54%) shift by more than their bootstrap uncertainty.

The headline ranking pools all three wordings equally. This comparison was
not in the pre-registration, so treat it as exploratory.

### 4. Job-market numbers predict about a third of it

![SHAP values for the drivers model](figures/05_what_predicts_aura.png)

Gradient boosting, random forest and ridge regression on eight job-market
features reach a cross-validated R² of 0.31 to 0.37 (10 times repeated
5-fold). Adding the field raises that to 0.46 to 0.51. The rest comes from
somewhere these numbers do not reach, presumably the name and what it evokes.

The largest attributions are the share of graduates working part time
(more part-time work, more aura: the arts effect), median earnings, and the
share of women. That last one deserves a plain statement: majors with more
women get lower aura ratings from these models (Spearman -0.25), driven by
education, health support and administrative majors sitting at the bottom.
That is a fact about the judges and the text they learned from, not about
those majors. These are associations across 173 majors, not causes.

### 5. The smallest judge has a favourite seat

![Judge bias and agreement](figures/07_judges.png)

Haiku picks whichever major is listed first 66% of the time overall, and 71%
when the matchup is close. Sonnet does it 53% of the time and Opus 49%.
Because every pair is shown in both orders and the model has an order term,
this cancels out of the ratings, but it would have wrecked a one-order design.

## Method

1. **Items.** All 173 majors in FiveThirtyEight's
   [recent-grads.csv](https://github.com/fivethirtyeight/data/tree/master/college-majors)
   (American Community Survey 2010-2012), names cleaned in
   [aura/data.py](aura/data.py). None dropped.
2. **Judges.** The Haiku, Sonnet and Opus tiers of Anthropic's Claude, each
   run as a fresh agent per batch of 172 pairs with the instructions in
   [aura/prompts.py](aura/prompts.py). Forced choice, A or B, no ties, no
   explanations.
3. **Phase 1, random.** 12 rounds of random pairings, 1,032 unique pairs.
4. **Phase 2, Swiss.** Ratings fit on phase 1, then 12 more rounds pairing
   majors of similar rating that had not met: 1,032 more pairs. The median
   rating gap dropped from 459 Elo in phase 1 to 111 in phase 2, so these
   games are the ones that settle local order.
5. **Counterbalancing.** Each pair goes to each judge twice, once in each
   order, in different batches. Three wordings of the question rotate across
   judges in a Latin square.
6. **Ratings.** Bradley-Terry with an order effect,
   `logit P(first-listed wins) = theta_first - theta_second + gamma`, fit by
   penalised maximum likelihood ([aura/bt.py](aura/bt.py)) and reported as
   `1500 + 173.7 * theta`. Intervals come from a cluster bootstrap over
   pairs, 1,000 draws, so the six judgments of a pair stay together.

Total: 2,064 pairs x 2 orders x 3 judges = 12,384 judgments. All 72 answer
files were valid on the first pass; nothing was re-run or dropped.

## Does the measurement hold up?

The six checks fixed in advance, run on the full data
([results/diagnostics.json](results/diagnostics.json)):

| Check | Result | Reading |
|---|---|---|
| Position bias | First option picked 56% overall: Haiku 66%, Sonnet 53%, Opus 49%. Order effect +0.42 log-odds. | Real and large for Haiku. Handled by design. |
| Order consistency | Same major picked in both orders 77% of the time: Haiku 64%, Sonnet 79%, Opus 87%. | A quarter of judge-pair verdicts flip with the order. |
| Judge agreement | Per-judge rankings correlate 0.91 to 0.95. Single-judgment kappa 0.31 to 0.36. | Judges agree on the ranking, much less on any one game. |
| Framing robustness | Rankings correlate 0.83 to 0.93 across wordings. | Stable overall, with the systematic shifts in finding 3. |
| Predictive validity | 77.5% held-out accuracy (5-fold over pairs), log loss 0.446 against 0.693 for a coin. Ceiling from the judges' own disagreement: 79.6%. | Close to the best any rating model could do. |
| Split-half reliability | 0.984 between halves, 0.992 after Spearman-Brown. | More games would barely move the ranking. |

![Calibration on held-out pairs](figures/08_calibration.png)

Three things beyond the pre-registration, all exploratory:

- **Close games are close to coin flips.** Split by phase, judge agreement is
  kappa 0.56 to 0.61 on random pairs and 0.05 to 0.12 on the Swiss pairs,
  and held-out accuracy is 86% against 69%. The judges agree that Astronomy
  beats Accounting; they do not agree on Geology against History. This is
  why neighbouring ranks should not be read as ordered.
- **Almost no rock-paper-scissors.** Of 1,391 triangles of majors that all
  played each other, 26 (1.9%) form a cycle. A random judge gives 25%. Aura,
  as these judges see it, behaves like a single scale.
- **An independent method only weakly agrees.** Projecting major names onto
  a high-aura minus low-aura axis in sentence-embedding space
  (all-MiniLM-L6-v2, [aura/embed.py](aura/embed.py)) correlates 0.26 with
  the tournament ratings (95% interval 0.11 to 0.40). Positive, but far too
  weak to count as outside confirmation. The embedding's own top ten
  includes Cosmetology and Theology; it is a crude instrument.

![Running Elo over the tournament](figures/09_elo_race.png)

## Two outside checks

Added after the first write-up, so neither is in the pre-registration. For
the poll, the primary comparison was fixed in the code and committed before
any number was computed ([aura/humans.py](aura/humans.py)). Both datasets
use broader major lists than the census one, so each needed a crosswalk,
written from the names alone before looking at results
([aura/external.py](aura/external.py),
[data/external/crosswalk.csv](data/external/crosswalk.csv)). A broad
major's aura is the mean rating of the census majors mapped to it, weighted
by number of graduates.

### Do people agree? Not on this evidence

![Aura against what people find interesting](figures/10_people_vs_models.png)

YouGov asked 2,000 US adults in December 2022 about 40 majors: how
interesting they would find it, whether it leads to above-average earnings,
and whether it makes a person more well-rounded. It did not ask about aura.
39 of the 40 have a counterpart here.

| Poll measure | Rank correlation with aura | 95% interval |
|---|---:|---|
| Would find it "very interesting" (primary) | +0.04 | -0.27 to +0.35 |
| Leads to "above average earnings" | +0.23 | -0.11 to +0.52 |
| Makes a person "more well-rounded" | -0.02 | -0.35 to +0.31 |
| Would consider it if choosing today | -0.18 | -0.51 to +0.17 |
| "Very interesting", ages 18 to 29 | +0.08 | -0.27 to +0.41 |

Every interval includes zero. The poll is not too noisy to show a link:
about 87% of the variation between majors in the primary measure is signal
rather than sampling error (the 18 to 29 figure is much noisier, at 47%).
All three questions together predict aura worse than guessing the average
(leave-one-out R² of -0.13).

The disagreements are large. People's favourites are History (40% say very
interesting), Psychology (36%) and Criminal Justice (33%); the models put
those 19th, 18th and 24th of 39. The models' favourites are Physics,
Architecture, Performing Arts and Philosophy; people put those 18th, 18th,
33rd and 31st. Business is 4th for people and 36th for the models.

What this does and does not show: "would I find this interesting to study"
is not the same question as "does this have aura", so the poll cannot say
the ranking is wrong. It does mean there is still no human evidence that
the ranking is right.

Two patterns found while looking, both exploratory and unadjusted for the
number of comparisons made:

- **The models lean towards what men find interesting.** Aura correlates
  +0.37 with the share of men who find a major very interesting (interval
  +0.06 to +0.63) and -0.27 with the share of women (-0.51 to +0.02). The
  gap of 0.64 has an interval of 0.26 to 0.98. Men's and women's interest
  rankings are themselves unrelated (+0.02). This fits the share-of-women
  result in finding 4.
- **"What would most students say" follows perceived pay.** Aura under the
  consensus wording correlates +0.57 with the share of people who think a
  major pays above average (+0.29 to +0.77). Under the party wording the
  figure is -0.10 (-0.42 to +0.23). This fits finding 3.

### Does the job-market story survive 2024 data? Mostly

![Aura against 2024 pay and unemployment](figures/11_jobs_2024.png)

The New York Fed publishes 2024 outcomes for 73 majors; 72 could be matched,
covering 142 of the 173 census majors.

- **Starting pay still explains about 8% of aura.** Median wage at ages 22
  to 27 correlates +0.23 with aura (interval -0.02 to +0.46), R² 0.079. The
  2010-2012 earnings give R² 0.078 on the same 72 majors. Pay rankings
  barely moved between the two vintages (correlation 0.90).
- **Mid-career pay matters more.** Median wage at ages 35 to 45 correlates
  +0.45 (+0.21 to +0.66), R² 0.28. Aura follows where a major ends up more
  than where it starts.
- **Majors with more unemployment have more aura.** Correlation +0.52 (+0.29
  to +0.71). Physics, Anthropology, Computer Engineering and Fine Arts
  graduates are unemployed at 6% to 8%; most teaching degrees are under 3%.
  Treat the size with care: unemployment by major is unstable between
  vintages (correlation 0.22), and the 2010-2012 figure gives +0.34.
- **Underemployment and graduate-degree share do not matter** (+0.01 and
  +0.14).

Five 2024 features together reach a cross-validated R² of 0.38 to 0.48
across 72 majors. Most aura for the pay: Performing Arts, Architecture,
Anthropology, Physics, Fine Arts. Least: Family and Consumer Sciences and
four education majors.

## Limitations

- **One model family.** All three judges are Claude models. Their high
  agreement shows a consistent shared view, which is not the same as being
  right about what people think. Biases they share are invisible here.
- **No human evidence for the ranking.** Nobody was asked to rate aura. The
  one human dataset compared here, a poll about interest, pay and
  well-roundedness, shows no relationship with the ranking, and the
  embedding check is weak.
- **Names only.** Judges saw the census name of each major and nothing else.
  "Astronomy and Astrophysics" may simply be a better name than
  "Miscellaneous Education". Vague catch-all names are penalised.
- **The judges carry stereotypes.** See the share-of-women result above.
- **Judgments within a batch share a context.** Each agent answered 172
  pairs in one sitting, so those answers are not fully independent. The
  bootstrap resamples pairs and treats the three judges as fixed, so the
  intervals describe "these judges, other matchups", not "other judges".
- **Exact model versions were not recorded**, only the tier names. The
  judging ran in December 2026.
- **Old job data in the main drivers model.** Its figures are from
  2010-2012. The 2024 re-check uses 72 broader majors instead of 173.
- **Hand-built crosswalks.** Matching census majors to the poll's 40 and the
  Fed's 73 is a judgment call. 59 census majors have no poll counterpart
  and 31 have no clear Fed counterpart; those are left out, not guessed.
  The Fed's own grouping is not published on its data page.
- **Tiers are a convenience.** The breaks are k-means cuts on a continuous
  scale, and majors next to a boundary could sit on either side.

## Reproduce

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,embed]"
```

Everything downstream of the judgments is deterministic and re-runs from the
committed answer files:

```bash
python -m aura.ingest          # data/answers/ -> data/matches.csv
python -m aura.fit             # ratings + 1,000-draw bootstrap
python -m aura.diagnostics     # the six checks
python -m aura.drivers         # regressions + SHAP
python -m aura.framing         # party vs consensus shift
python -m aura.embed           # embedding cross-check (downloads a ~90 MB model)
python -m aura.humans          # aura vs the YouGov poll
python -m aura.jobs2024        # aura vs NY Fed 2024 outcomes
python -m aura.plots           # figures/
python -m aura.report          # RANKING.md
pytest                         # 14 tests
```

The cleaned poll and Fed tables are committed in `data/external/`. The
source files themselves are not redistributed; to rebuild the tables,
download them from the links in [aura/external.py](aura/external.py) and run
`python -m aura.external` (needs `pdftotext`).

The judging step is the part a script cannot replay. Each file in
`data/batches/` was handed to one Claude agent with the prompt in
`aura/prompts.py`, and its reply was saved to the matching file in
`data/answers/`. To collect fresh judgments, build a schedule with
`python -m aura.schedule phase1`, have a model answer each batch in the same
`NNN A` / `NNN B` format, and run the steps above. Expect different judges
to give different numbers.

## Layout

```
PREREGISTRATION.md   protocol, committed before any judgments
RANKING.md           all 173 majors with intervals and tiers
aura/                data, schedule, prompts, ingest, Bradley-Terry, checks, models, plots
data/batches/        the exact text each judge saw
data/answers/        the judges' raw answers
data/matches.csv     12,384 judgments, one per row
data/external/       cleaned YouGov poll, NY Fed 2024 table, crosswalk
results/             ratings, checks, model outputs (every figure's table twin)
figures/             charts
tests/               tests for the rating model, scheduler, poll parser and crosswalks
```

## Sources

- Major list and 2010-2012 job-market data: FiveThirtyEight, "The Economic
  Guide To Picking A College Major", from the American Community Survey
  2010-2012 PUMS.
- Poll: YouGov, "College Majors" survey, 19-30 December 2022, 2,000 US adult
  citizens.
  [Article](https://yougov.com/en-us/articles/45458-americans-rankings-40-college-majors-poll).
- 2024 outcomes: Federal Reserve Bank of New York, "The Labor Market for
  Recent College Graduates", outcomes by major, released 4 February 2026.
  [Page](https://www.newyorkfed.org/research/college-labor-market).
