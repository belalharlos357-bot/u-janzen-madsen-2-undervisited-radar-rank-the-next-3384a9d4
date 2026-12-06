# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/belalharlos357-bot/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/belalharlos357-bot/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for [u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): rank games under 25,000 visits by their chance of passing 100,000 within 30 days, at most 10 picks; empty weeks get `[]`.

## Method

`main.py` only, standard library, model embedded as constants. Reads `/input/<id>.in` (or `MAKEFUN_INPUT_DIR`), writes `{"ranked":[...]}` to `/output/<id>.out` (or `MAKEFUN_OUTPUT_DIR`); argv form also works.

40 features per eligible game: log-growth slopes (least squares, Theil–Sen, last 7/4, shrinkage n/(n+12) toward platform drift) vs the growth that would exactly reach 100,000 in 30 days; two 30-day projections; staying power; spike robustness; young-launch interactions; platform drift; within-snapshot percentiles.

Model (fit on the 12 practice snapshots): 24 depth-3 boosted trees (lr 0.14, min leaf 20, quantile splits, 128-level bit-packed leaves) blended 0.7/0.3 with soft-label logistic regression. Quiet weeks (both drifts negative) penalise young games (n≤5) by sqrt(p(1-p))/sqrt(n). A dual-signal drift gate answers `[]` for empty weeks; otherwise list length maximises exact expected contest points (temperature 0.8, longest within 0.25 of optimum). Deterministic.

## Validation

Leave-one-snapshot-out, shipped encoding: 69/69 (0.613, 1.000, 0.765, 0.601, 0.637, 0.684, 0.710, 0.791, 0.890; empty weeks 1.000), Pareto-above the previous entry weekly. Dev 100/100, byte-identical across runs, hash seeds, and argv/env-dir modes; slowest case well under the 2 s cap; degenerate inputs exit 0.

## Files

- `main.py` — entry. `README.md` — this file. `LICENSE` — MIT. `.makefun/owner.json` — ownership.
