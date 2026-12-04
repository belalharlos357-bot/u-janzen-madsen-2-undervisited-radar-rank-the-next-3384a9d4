# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/belalharlos357-bot/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/belalharlos357-bot/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun competition [u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): read one snapshot of game records and rank the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days, at most 10 picks, likeliest first. A week where nothing breaks out must be answered with an empty list.

## Method

`main.py` (pure Python standard library) plus `model.json` (fitted weights, a text data file). For each case the program reads `/input/<id>.in` (or `MAKEFUN_INPUT_DIR`) and writes `{"ranked":[...]}` to `/output/<id>.out` (or `MAKEFUN_OUTPUT_DIR`); `python3 main.py <in> <out>` also works.

**Features (30 per eligible game).** Winsorised log-growth slopes (full-window least squares, Theil–Sen, last-7, last-4) measured against the constant daily growth that would exactly reach 100,000 in 30 days from the recent level; two 30-day projection ratios (damped growth, and growth decaying toward platform drift with a staying-power half-life); staying-power signals (shrunk favorites rate, log session length, and their composite); spike robustness (spike share, spike gap, post-peak decay, up-day consistency, acceleration, coefficient of variation); young-launch interactions (age ≤ 4); platform drift (median slope of established ≥25k games) and slope × staying-power; flat-game late-riser terms; last-day ratio, 14-day share of total visits, log days-to-need; and within-snapshot percentile ranks of projection and level.

**Model.** A probability ensemble fitted on the 12 public practice snapshots (2,325 eligible games, 68 breakouts): 0.45 × gradient-boosted trees on hard labels (3 seeds averaged) + 0.20 × GBM on soft labels from final-visits distance + 0.20 × logistic (hard) + 0.15 × logistic (soft). GBMs use 140 depth-3 trees, learning rate 0.07, 24 quantile bins.

**Decision policy.** A two-branch empty gate detects no-breakout weeks from platform drift: output `[]` when drift < −0.018, or when drift < −0.016 and the top-5 (temperature-adjusted) probabilities sum below 1.0. Practice drifts separate cleanly: empty weeks −0.0218/−0.0231/−0.0246, quiet weeks −0.0102/−0.0031/−0.0118, normal ≈ 0, viral ≈ +0.026. Otherwise the shortlist length (0–10, floored to 1 outside the gate) maximises the exact expected contest points: subsets of the picks give the DCG gain, a Poisson-binomial over the remaining games counts missed breakouts, and the expectation averages the 0.2/0.4/0.6 bars at 6 points with the empty-week 5 points. Ties break by game id; output is compact JSON plus a newline, byte-identical across runs.

## Validation

Honest estimate is leave-one-snapshot-out (LOSO) on the 12 practice weeks; the shipped model is refit on all 12, so its practice scores are in-sample.

| week | kind | LOSO score | final-model score (in-sample) |
|---|---|---|---|
| p01 | quiet | 0.387 | 0.613 |
| p02 | quiet | 0.469 | 0.765 |
| p03 | quiet | 0.469 | 0.765 |
| p04 | normal | 0.454 | 0.775 |
| p05 | normal | 0.601 | 0.832 |
| p06 | normal | 0.577 | 0.746 |
| p07 | viral | 0.619 | 0.905 |
| p08 | viral | 0.863 | 1.000 |
| p09 | viral | 0.760 | 1.000 |
| p10–p12 | empty | 1.000 (empty) | 1.000 (empty) |

- LOSO hidden-style points: **57/69** (9 breakout weeks × 6 + 3 empty × 5); every breakout week clears the 0.2 bar, 8/9 clear 0.4. LOSO dev-bar (0.4) practice: 88/96.
- Kit checker on the shipped program: **100/100 dev points** (ex1 exact `["g114"]`, all 12 practice snapshots pass; in-sample).
- Determinism: two runs byte-identical on all 13 public cases, including across `PYTHONHASHSEED` values and between env-dir and argv invocation.
- Timing: slowest public case 0.60 s locally, 0.29 s pinned to one CPU — cap is 2 s per case.
- Behaviour probes: a steady grower is the sole pick ahead of a faded one-day spike; the empty gate holds in the hard drift band even for breakout-grade candidates (top-5 sum 1.040), releases in the soft band once the top-5 sum reaches 1.443, and stays off above the band; degenerate snapshots (no games, none eligible, zero counts, age-1 game) exit 0 with valid JSON.

## Files

- `main.py` — entrypoint (Python 3.13, standard library only).
- `model.json` — fitted ensemble weights read by `main.py`.
- `LICENSE` — MIT.
- `.makefun/owner.json` — wallet claim file.
