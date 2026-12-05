# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/belalharlos357-bot/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/belalharlos357-bot/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun competition [u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): rank the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days, at most 10 picks, likeliest first; a week where nothing breaks out is answered with an empty list.

## Method

One file, `main.py`, Python standard library only, with the fitted model embedded as text constants. It reads `/input/<id>.in` (or `MAKEFUN_INPUT_DIR`) and writes `{"ranked":[...]}` to `/output/<id>.out` (or `MAKEFUN_OUTPUT_DIR`); `python3 main.py <in> <out>` works too.

**Features (40 per eligible game).** Log-growth slopes (least squares over the full window, Theil–Sen, last 7, last 4, and a shrinkage slope that pulls young launches toward platform drift), each measured against the constant daily growth that would exactly reach 100,000 in 30 days; two 30-day projection ratios (clamped growth, and growth decaying toward drift with a staying-power time constant); staying-power signals (shrunk favorites rate, log session length, composite); spike robustness (spike share and gap, up-day fraction, variation, post-peak decay, peak recency, acceleration); young-launch interactions; age, visits and share terms; platform drift from established games; and within-snapshot percentile ranks.

**Model.** A probability blend fitted on the 12 public practice snapshots (2,325 eligible games, 68 breakouts): 0.7 × gradient-boosted trees on hard labels (90 depth-3 trees, learning rate 0.08, min leaf 20) + 0.3 × logistic regression on soft labels from final-visits distance.

**Policy.** An empty gate from platform drift: answer `[]` when drift < −0.018, or drift < −0.015 with the top-5 probabilities summing below 1.0. Otherwise the list length maximises exact expected contest points (subset enumeration over the picks, Poisson-binomial over the rest, bars 0.2/0.4/0.6 at 2 points each, empty week 5 points), taking the longest list within 0.25 expected points of the optimum. Ties break by game id; output is compact JSON plus a newline.

## Validation

Leave-one-snapshot-out over the 12 practice weeks, scored hidden-style (breakout weeks earn 2/4/6 points at bars 0.2/0.4/0.6, empty weeks 5 points):

| week | kind | LOSO score | pts |
|---|---|---|---|
| p01 | quiet | 0.387 | 2 |
| p02 | quiet | 1.000 | 6 |
| p03 | quiet | 0.765 | 6 |
| p04 | normal | 0.562 | 4 |
| p05 | normal | 0.805 | 6 |
| p06 | normal | 0.601 | 6 |
| p07 | viral | 0.714 | 6 |
| p08 | viral | 0.797 | 6 |
| p09 | viral | 0.890 | 6 |
| p10–p12 | empty | 1.000 (empty list) | 5 each |

- LOSO total: **63/69**, with every week's points at or above the previous shipped version (59/69).
- Dev set: **100/100** on two independent runs, outputs byte-identical across runs and `PYTHONHASHSEED` values; example case returns exactly `["g114"]`.
- Runtime on a single CPU: slowest public case 0.28 s, a synthetic 340-game stress snapshot 0.19 s — the per-case cap is 2 s.
- Degenerate inputs (no games, none eligible, a one-day-old game) all exit 0 with valid JSON.

## Files

- `main.py` — entrypoint; model embedded as constants, Python standard library only.
- `LICENSE` — MIT.
- `.makefun/owner.json` — wallet claim file.
