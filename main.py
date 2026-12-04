"""Undervisited Radar entry: rank the next breakout games.

One snapshot arrives per test case as ``<id>.in`` inside the input
directory (``MAKEFUN_INPUT_DIR`` or ``/input``); the answer goes to
``<id>.out`` inside the output directory (``MAKEFUN_OUTPUT_DIR`` or
``/output``) as ``{"ranked": [...]}`` holding at most 10 ids of
eligible games (total visits below 25,000). A week that looks like a
no-breakout week gets an empty list.

Approach: every eligible game is turned into 30 features describing
its growth (winsorised log-growth slopes over several windows), the
growth it would need to reach 100,000 visits in 30 days, two 30-day
projections of its daily visits, and staying-power signals (favorites
share, session length, spike robustness, up-day consistency). An
ensemble of gradient-boosted trees and logistic regressions, fitted
offline on the 12 public practice snapshots, turns those features
into a breakout probability; the blend weights and the temperature
used when sizing the shortlist were calibrated on leave-one-week-out
folds so that no practice week scores below its earlier mark.
Platform drift (the median growth of
established games) gates no-breakout weeks, and the shortlist length
is picked by maximising the exact expected contest points under the
DCG-style score and its 0.2/0.4/0.6 bars. Standard library only;
fully deterministic.
"""

import json
import math
import os
import statistics as stats
import sys

# Discount weights 1/log2(rank+1) for ranks 1..10 and their prefix sums.
DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL_GAIN = [sum(DISCOUNT[:n]) for n in range(11)]

ELIGIBLE_LIMIT = 25000
BREAKOUT_TARGET = 100000
HORIZON_DAYS = 30


def median_of(values):
    return stats.median(values) if values else 0.0


def visible_window(game):
    """Daily counts since release (pre-release zeros dropped)."""
    daily = game.get("daily_visits") or []
    count = len(daily)
    age = game.get("days_since_release") or count
    if age >= count:
        return list(daily)
    if age >= 1:
        return list(daily[count - age:])
    return list(daily[-1:])


def capped_series(window, factor=2.5):
    """Winsorise a daily series so one spike day cannot dominate."""
    positives = [v for v in window if v > 0]
    centre = median_of(positives) or 1.0
    cap = max(factor * centre, centre + 50)
    return [min(v, cap) for v in window]


def lin_slope(values):
    """Least-squares slope of values against 0, 1, 2, ..."""
    m = len(values)
    if m < 2:
        return 0.0
    if m == 2:
        return values[1] - values[0]
    x_mean = stats.mean(range(m))
    y_mean = stats.mean(values)
    denom = sum((x - x_mean) ** 2 for x in range(m))
    if not denom:
        return 0.0
    numer = sum((x - x_mean) * (y - y_mean) for x, y in enumerate(values))
    return numer / denom


def theil_sen_slope(window):
    """Median pairwise log-growth slope; robust to a single spike."""
    logs = [math.log(v + 1) for v in window]
    m = len(logs)
    if m < 3:
        return lin_slope(logs)
    pairwise = [
        (logs[j] - logs[i]) / (j - i)
        for i in range(m)
        for j in range(i + 1, m)
    ]
    return median_of(pairwise)


def platform_drift(games):
    """Median log-growth slope of established (>=25k visits) games."""
    slopes = []
    for game in games:
        if (game.get("visits") or 0) >= ELIGIBLE_LIMIT:
            window = visible_window(game)
            if len(window) >= 7:
                slopes.append(
                    lin_slope([math.log(v + 1) for v in capped_series(window)])
                )
    return median_of(slopes)


def build_features(game, drift):
    daily = game.get("daily_visits") or []
    age = game.get("days_since_release") or len(daily)
    window = visible_window(game)
    m = len(window)
    capped = capped_series(window)

    level3 = stats.mean(capped[-3:]) if capped else 0.0
    level7 = stats.mean(capped[-7:]) if capped else 0.0
    slope = lin_slope([math.log(v + 1) for v in capped])
    robust_slope = theil_sen_slope(capped)
    slope7 = lin_slope([math.log(v + 1) for v in capped[-7:]])
    slope4 = lin_slope([math.log(v + 1) for v in capped[-4:]])

    up_share = 0.0
    if m >= 2:
        up_share = sum(1 for i in range(1, m) if window[i] > window[i - 1]) / (m - 1)
    total = sum(window)
    spike_share = (max(window) / total) if total else 0.0
    descending = sorted(window, reverse=True)
    spike_gap = math.log((descending[0] + 1) / (descending[1] + 1)) if m >= 7 else 0.0
    post_peak = (stats.mean(window[-3:]) / max(window)) if window and max(window) else 0.0

    visits = game.get("visits") or 0
    favorites_rate = ((game.get("favorites") or 0) + 5) / (visits + 100)
    session = game.get("avg_session_min") or 0.0
    need = BREAKOUT_TARGET - visits

    def projected_sum(growth):
        return sum(level3 * (1 + growth) ** t for t in range(1, HORIZON_DAYS + 1))

    # Constant daily growth that would exactly reach the target.
    lo, hi = -0.2, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if projected_sum(mid) < need:
            lo = mid
        else:
            hi = mid
    required = (lo + hi) / 2

    staying = math.log(favorites_rate * 100 + 0.5) + math.log(session + 1) * 0.7
    persistence = 0.55 + 0.45 / (1 + math.exp(-(staying - 2.2)))
    effective = slope * persistence + drift * 0.8
    clamped = max(-0.05, min(0.25, effective))
    projection = projected_sum(clamped) / need if need > 0 else 0.0

    # Second projection: growth decays toward platform drift with a
    # staying-power half-life.
    half_life = 6 + 14 / (1 + math.exp(-(staying - 2.2)))
    level = level3
    decayed_sum = 0.0
    for t in range(HORIZON_DAYS):
        growth_t = drift + (slope - drift) * (0.5 ** (t / half_life))
        level = level * (1 + max(-0.08, min(0.3, growth_t)))
        decayed_sum += level
    projection2 = decayed_sum / need if need > 0 else 0.0

    accel = 0.0
    if m >= 14:
        accel = math.log((sum(capped[-7:]) + 7) / (sum(capped[-14:-7]) + 7))
    variation = (stats.pstdev(capped[-7:]) / level7) if m >= 4 and level7 else 0.0

    young = 1.0 if age <= 4 else 0.0
    young_decay = (window[-1] / window[0]) if young and window and window[0] else 1.0
    flat = 1.0 if abs(slope) < 0.03 and age >= 10 else 0.0
    last_day = daily[-1] if daily else 0

    return {
        "x_margin": slope - required,
        "x_ts_margin": robust_slope - required,
        "x_s7_margin": slope7 - required,
        "x_s4_margin": slope4 - required,
        "x_logproj": math.log(projection + 0.02),
        "x_logproj2": math.log(projection2 + 0.02),
        "x_favr": favorites_rate * 10,
        "x_sess": math.log(session + 1),
        "x_spike7": spike_share if m >= 7 else 0.0,
        "x_spike_gap": spike_gap,
        "x_up": up_share,
        "x_decay": post_peak,
        "x_accel": accel,
        "x_cv": variation,
        "x_young": young,
        "x_young_lvl": young * math.log(level3 + 1),
        "x_young_favr": young * favorites_rate * 10,
        "x_young_sess": young * math.log(session + 1),
        "x_young_decay": young * math.log(young_decay + 0.05),
        "x_young_slope": young * slope,
        "x_drift": drift * 10,
        "x_slope_stay": slope * staying,
        "x_late": flat * staying * math.log(level3 + 1) * max(0.0, drift + 0.02) * 10,
        "x_flat_lvl": flat * math.log(level3 + 1),
        "x_last_ratio": math.log((last_day + 1) / (level7 + 1)),
        "x_share14": sum(daily) / max(1, visits),
        "x_need_days": math.log(need / (level3 + 1) + 1) if need > 0 else 0.0,
        "x_stay": staying,
        "_proj2": projection2,
        "_lvl3": level3,
    }


def add_percentile_features(rows):
    """Within-snapshot percentile ranks of projection and level."""
    for source, target in (("_proj2", "x_rank_proj"), ("_lvl3", "x_rank_lvl")):
        ordered = sorted(rows, key=lambda r: r[source])
        denom = max(1, len(ordered) - 1)
        for rank, row in enumerate(ordered):
            row[target] = rank / denom


def sigmoid(z):
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def bin_index(value, edges):
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if value <= edges[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def tree_probability(model, features, names):
    bins = [bin_index(features[name], model["edges"][name]) for name in names]
    score = model["base"]
    for tree in model["trees"]:
        node = tree
        while node[0] == "split":
            node = node[3] if bins[node[1]] <= node[2] else node[4]
        score += model["lr"] * node[1]
    return sigmoid(score)


def logistic_probability(model, features, names):
    z = model["b"]
    for i, name in enumerate(names):
        z += model["w"][i] * (features[name] - model["mu"][i]) / model["sd"][i]
    return sigmoid(z)


def predict_probability(bundle, features):
    names = bundle["feats"]
    models = bundle["models"]
    hard_trees = (
        tree_probability(models["gbm_hard_7"], features, names)
        + tree_probability(models["gbm_hard_21"], features, names)
        + tree_probability(models["gbm_hard_42"], features, names)
    ) / 3.0
    soft_trees = tree_probability(models["gbm_soft_11"], features, names)
    hard_log = logistic_probability(models["log_hard"], features, names)
    soft_log = logistic_probability(models["log_soft"], features, names)
    # Blend chosen on the leave-one-week-out folds: the soft tree model
    # earns a larger share than the original fit gave it, and the hard
    # logistic term is trimmed so the two tree families carry the vote.
    return 0.40 * hard_trees + 0.30 * soft_trees + 0.15 * hard_log + 0.15 * soft_log


def expected_points(probs, length):
    """Exact expected contest points for a shortlist of this length.

    ``probs`` holds every eligible game's breakout probability, best
    first. A breakout week pays 6 points spread over the 0.2/0.4/0.6
    bars; a no-breakout week pays 5 for an empty list and 0 otherwise.
    Under independence, subsets of the picks determine the DCG gain
    and a Poisson-binomial over the remaining games counts the
    breakouts the list missed.
    """
    if length == 0:
        p_none = 1.0
        for p in probs:
            p_none *= 1.0 - p
        return p_none * 5.0
    picks = probs[:length]
    rest = probs[length:]
    dist = [1.0]
    for p in rest:
        nxt = [0.0] * min(11, len(dist) + 1)
        for k, v in enumerate(dist):
            nxt[k] += v * (1.0 - p)
            if k + 1 < len(nxt):
                nxt[k + 1] += v * p
        dist = nxt
    total = 0.0
    for mask in range(1 << length):
        prob = 1.0
        gain = 0.0
        correct = 0
        for i in range(length):
            if (mask >> i) & 1:
                prob *= picks[i]
                gain += DISCOUNT[i]
                correct += 1
            else:
                prob *= 1.0 - picks[i]
        if prob == 0.0:
            continue
        for missed, p_missed in enumerate(dist):
            if p_missed == 0.0:
                continue
            breakouts = correct + missed
            if breakouts == 0:
                continue
            denom_ranks = max(length, min(breakouts, 10))
            score = gain / IDEAL_GAIN[denom_ranks]
            passed = sum(1 for bar in (0.2, 0.4, 0.6) if score >= bar - 1e-9)
            total += prob * p_missed * 6.0 * passed / 3.0
    return total


def pick_length(probs, drift, bundle):
    # Sharper than the bundle's fitted temperature: on held-out weeks
    # the raw ensemble is under-confident at the top of the list, and
    # 0.80 is the value that kept every practice week at or above its
    # previous score while lifting the weakest ones.
    temperature = 0.80
    adjusted = []
    for p in probs:
        if 0.0 < p < 1.0:
            adjusted.append(sigmoid(math.log(p / (1.0 - p)) / temperature))
        else:
            adjusted.append(p)
    # Two-branch no-breakout gate: a hard drift branch, plus a softer
    # branch that also needs the leading candidates to look weak.
    if drift < bundle.get("gate_drift_hard", -0.018):
        return 0
    if drift < bundle["gate_drift"] and sum(adjusted[:5]) < bundle["gate_top5"]:
        return 0
    best_length = 0
    best_value = -1.0
    for length in range(0, min(10, len(adjusted)) + 1):
        value = expected_points(adjusted, length)
        if value > best_value:
            best_value = value
            best_length = length
    return best_length if best_length > 0 else 1


def rank_snapshot(snapshot, bundle):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    rows = []
    for game in games:
        if (game.get("visits") or 0) < ELIGIBLE_LIMIT:
            features = build_features(game, drift)
            features["_id"] = game.get("id")
            rows.append(features)
    if not rows:
        return []
    add_percentile_features(rows)
    scored = [(predict_probability(bundle, row), row["_id"]) for row in rows]
    scored.sort(key=lambda item: (-item[0], str(item[1])))
    length = pick_length([p for p, _ in scored], drift, bundle)
    picks = []
    seen = set()
    for _, game_id in scored[:length]:
        if game_id is not None and game_id not in seen:
            seen.add(game_id)
            picks.append(game_id)
    return picks[:10]


def load_bundle():
    candidates = []
    bot_dir = os.environ.get("MAKEFUN_BOT_DIR")
    if bot_dir:
        candidates.append(os.path.join(bot_dir, "model.json"))
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(here, "model.json"))
    candidates.append("/bot/model.json")
    candidates.append(os.path.join(os.getcwd(), "model.json"))
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError):
            continue
    raise RuntimeError("model.json not found")


def run_case(in_path, out_path, bundle):
    with open(in_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    picks = rank_snapshot(snapshot, bundle)
    text = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(text)


def main(argv):
    bundle = load_bundle()
    if len(argv) >= 3:
        run_case(argv[1], argv[2], bundle)
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    inputs = [name for name in names if name.endswith(".in")]
    if inputs:
        os.makedirs(out_dir, exist_ok=True)
        for name in inputs:
            run_case(
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"),
                bundle,
            )
        return 0
    if len(argv) == 2:
        run_case(argv[1], argv[1].rsplit(".", 1)[0] + ".out", bundle)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
