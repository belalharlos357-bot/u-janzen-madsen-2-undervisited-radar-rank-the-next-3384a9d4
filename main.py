"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot per case from the input directory (MAKEFUN_INPUT_DIR or
/input, file <id>.in) and writes the ranked shortlist to the output
directory (MAKEFUN_OUTPUT_DIR or /output, file <id>.out) as
{"ranked": [game ids]} with at most 10 ids, each an eligible game
(visits < 25000). An empty list is written when the week looks like a
no-breakout week.

Method: an ensemble forecaster (gradient-boosted trees + logistic
regression) over growth/projection/staying-power features, fitted on the
12 public practice snapshots. A platform-drift gate detects
no-breakout weeks, and the shortlist length is chosen by exact expected
score under the contest's DCG-style scoring and its 0.2/0.4/0.6 bars.
Pure standard library; deterministic.
"""

import json
import math
import os
import statistics as st
import sys

W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = [sum(1.0 / math.log2(i + 2) for i in range(n)) for n in range(11)]


def med(xs):
    return st.median(xs) if xs else 0.0


def observed(game):
    daily = game.get("daily_visits") or []
    n = len(daily)
    age = game.get("days_since_release") or n
    if age >= n:
        return list(daily)
    if age >= 1:
        return list(daily[n - age:])
    return list(daily[-1:])


def winsorize(obs, k=2.5):
    positives = [v for v in obs if v > 0]
    m = med(positives) or 1.0
    cap = max(k * m, m + 50)
    return [min(v, cap) for v in obs]


def lsq_slope(ys):
    m = len(ys)
    if m < 2:
        return 0.0
    if m == 2:
        return ys[1] - ys[0]
    xs = list(range(m))
    xm = st.mean(xs)
    ym = st.mean(ys)
    den = sum((x - xm) ** 2 for x in xs)
    if not den:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den


def theil_sen(obs):
    ys = [math.log(v + 1) for v in obs]
    m = len(ys)
    if m < 3:
        return lsq_slope(ys)
    slopes = []
    for i in range(m):
        for j in range(i + 1, m):
            slopes.append((ys[j] - ys[i]) / (j - i))
    return med(slopes)


def week_drift(games):
    slopes = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            obs = observed(g)
            if len(obs) >= 7:
                slopes.append(lsq_slope([math.log(v + 1) for v in winsorize(obs)]))
    return med(slopes) if slopes else 0.0


def game_features(game, drift):
    daily = game.get("daily_visits") or []
    age = game.get("days_since_release") or len(daily)
    obs = observed(game)
    m = len(obs)
    w = winsorize(obs)
    lvl3 = st.mean(w[-3:]) if w else 0.0
    lvl7 = st.mean(w[-7:]) if w else 0.0
    slope = lsq_slope([math.log(v + 1) for v in w])
    ts = theil_sen(w)
    slope7 = lsq_slope([math.log(v + 1) for v in w[-7:]])
    slope4 = lsq_slope([math.log(v + 1) for v in w[-4:]])
    up = 0.0
    if m >= 2:
        up = sum(1 for i in range(1, m) if obs[i] > obs[i - 1]) / (m - 1)
    total = sum(obs)
    spike = (max(obs) / total) if total else 0.0
    srt = sorted(obs, reverse=True)
    spike_gap = math.log((srt[0] + 1) / (srt[1] + 1)) if m >= 7 else 0.0
    decay = (st.mean(obs[-3:]) / max(obs)) if obs and max(obs) else 0.0
    visits = game.get("visits") or 0
    favr = ((game.get("favorites") or 0) + 5) / (visits + 100)
    sess = game.get("avg_session_min") or 0.0
    need = 100000 - visits

    def psum(gr):
        return sum(lvl3 * (1 + gr) ** t for t in range(1, 31))

    lo, hi = -0.2, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if psum(mid) < need:
            lo = mid
        else:
            hi = mid
    req = (lo + hi) / 2
    stay = math.log(favr * 100 + 0.5) + math.log(sess + 1) * 0.7
    persist = 0.55 + 0.45 / (1 + math.exp(-(stay - 2.2)))
    g_eff = slope * persist + drift * 0.8
    proj = psum(max(-0.05, min(0.25, g_eff))) / need if need > 0 else 0.0
    hl = 6 + 14 / (1 + math.exp(-(stay - 2.2)))
    lvl = lvl3
    ssum = 0.0
    for t in range(30):
        gg = drift + (slope - drift) * (0.5 ** (t / hl))
        lvl = lvl * (1 + max(-0.08, min(0.3, gg)))
        ssum += lvl
    proj2 = ssum / need if need > 0 else 0.0
    accel = 0.0
    if m >= 14:
        accel = math.log((sum(w[-7:]) + 7) / (sum(w[-14:-7]) + 7))
    cv = (st.pstdev(w[-7:]) / lvl7) if m >= 4 and lvl7 else 0.0
    young = 1.0 if age <= 4 else 0.0
    spike7 = spike if m >= 7 else 0.0
    ydecay = (obs[-1] / obs[0]) if young and obs and obs[0] else 1.0
    flat = 1.0 if abs(slope) < 0.03 and age >= 10 else 0.0
    last_day = daily[-1] if daily else 0
    return {
        "x_margin": slope - req,
        "x_ts_margin": ts - req,
        "x_s7_margin": slope7 - req,
        "x_s4_margin": slope4 - req,
        "x_logproj": math.log(proj + 0.02),
        "x_logproj2": math.log(proj2 + 0.02),
        "x_favr": favr * 10,
        "x_sess": math.log(sess + 1),
        "x_spike7": spike7,
        "x_spike_gap": spike_gap,
        "x_up": up,
        "x_decay": decay,
        "x_accel": accel,
        "x_cv": cv,
        "x_young": young,
        "x_young_lvl": young * math.log(lvl3 + 1),
        "x_young_favr": young * favr * 10,
        "x_young_sess": young * math.log(sess + 1),
        "x_young_decay": young * math.log(ydecay + 0.05),
        "x_young_slope": young * slope,
        "x_drift": drift * 10,
        "x_slope_stay": slope * stay,
        "x_late": flat * stay * math.log(lvl3 + 1) * max(0.0, drift + 0.02) * 10,
        "x_flat_lvl": flat * math.log(lvl3 + 1),
        "x_last_ratio": math.log((last_day + 1) / (lvl7 + 1)),
        "x_share14": sum(daily) / max(1, visits),
        "x_need_days": math.log(need / (lvl3 + 1) + 1) if need > 0 else 0.0,
        "x_stay": stay,
        "_proj2": proj2,
        "_lvl3": lvl3,
    }


def add_rank_features(rows):
    for key, out in (("_proj2", "x_rank_proj"), ("_lvl3", "x_rank_lvl")):
        ordered = sorted(rows, key=lambda r: r[key])
        denom = max(1, len(ordered) - 1)
        for j, r in enumerate(ordered):
            r[out] = j / denom


def sigmoid(z):
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def bin_of(value, edges):
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if value <= edges[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def gbm_prob(model, feats, feat_names):
    x = [bin_of(feats[f], model["edges"][f]) for f in feat_names]
    score = model["base"]
    for tree in model["trees"]:
        node = tree
        while node[0] == "split":
            node = node[3] if x[node[1]] <= node[2] else node[4]
        score += model["lr"] * node[1]
    return sigmoid(score)


def log_prob(model, feats, feat_names):
    z = model["b"]
    for i, f in enumerate(feat_names):
        z += model["w"][i] * (feats[f] - model["mu"][i]) / model["sd"][i]
    return sigmoid(z)


def ensemble_prob(bundle, feats):
    names = bundle["feats"]
    models = bundle["models"]
    g_hard = (
        gbm_prob(models["gbm_hard_7"], feats, names)
        + gbm_prob(models["gbm_hard_21"], feats, names)
        + gbm_prob(models["gbm_hard_42"], feats, names)
    ) / 3.0
    g_soft = gbm_prob(models["gbm_soft_11"], feats, names)
    l_hard = log_prob(models["log_hard"], feats, names)
    l_soft = log_prob(models["log_soft"], feats, names)
    return 0.45 * g_hard + 0.20 * g_soft + 0.20 * l_hard + 0.15 * l_soft


def expected_points(ps, length):
    """Expected contest points for a shortlist of the given length.

    ps holds breakout probabilities for every eligible game, best first.
    Breakout weeks pay 6 points split over the 0.2/0.4/0.6 bars; a
    no-breakout week pays 5 for an empty list and 0 otherwise. The
    expectation is exact under independence: subsets of the picks give
    the gain, a Poisson-binomial over the rest gives missed breakouts.
    """
    if length == 0:
        p_none = 1.0
        for p in ps:
            p_none *= 1.0 - p
        return p_none * 5.0
    picks = ps[:length]
    rest = ps[length:]
    dist = [1.0]
    for p in rest:
        nd = [0.0] * min(11, len(dist) + 1)
        for k, v in enumerate(dist):
            nd[k] += v * (1.0 - p)
            if k + 1 < len(nd):
                nd[k + 1] += v * p
        dist = nd
    total = 0.0
    for mask in range(1 << length):
        prob = 1.0
        gain = 0.0
        correct = 0
        for i in range(length):
            if (mask >> i) & 1:
                prob *= picks[i]
                gain += W[i]
                correct += 1
            else:
                prob *= 1.0 - picks[i]
        if prob == 0.0:
            continue
        for missed, pm in enumerate(dist):
            if pm == 0.0:
                continue
            t = correct + missed
            if t == 0:
                continue
            n = max(length, min(t, 10))
            score = gain / IDEAL[n]
            passed = 0
            for bar in (0.2, 0.4, 0.6):
                if score >= bar - 1e-9:
                    passed += 1
            total += prob * pm * 6.0 * passed / 3.0
    return total


def choose_length(ps, drift, bundle):
    temp = bundle["temp"]
    adj = []
    for p in ps:
        if 0.0 < p < 1.0:
            adj.append(sigmoid(math.log(p / (1.0 - p)) / temp))
        else:
            adj.append(p)
    hard_drift = bundle.get("gate_drift_hard", -0.018)
    if drift < hard_drift:
        return 0
    if drift < bundle["gate_drift"] and sum(adj[:5]) < bundle["gate_top5"]:
        return 0
    best_len = 0
    best_val = -1.0
    for length in range(0, min(10, len(adj)) + 1):
        val = expected_points(adj, length)
        if val > best_val:
            best_val = val
            best_len = length
    if best_len == 0:
        best_len = 1
    return best_len


def rank_snapshot(snapshot, bundle):
    games = snapshot.get("games") or []
    drift = week_drift(games)
    rows = []
    for g in games:
        if (g.get("visits") or 0) < 25000:
            feats = game_features(g, drift)
            feats["_id"] = g.get("id")
            rows.append(feats)
    if not rows:
        return []
    add_rank_features(rows)
    scored = [(ensemble_prob(bundle, r), r["_id"]) for r in rows]
    scored.sort(key=lambda t: (-t[0], str(t[1])))
    ps = [p for p, _ in scored]
    length = choose_length(ps, drift, bundle)
    picks = []
    seen = set()
    for _, gid in scored[:length]:
        if gid is not None and gid not in seen:
            seen.add(gid)
            picks.append(gid)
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
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            continue
    raise RuntimeError("model.json not found")


def process_file(in_path, out_path, bundle):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_snapshot(snapshot, bundle)
    text = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main(argv):
    bundle = load_bundle()
    if len(argv) >= 3:
        process_file(argv[1], argv[2], bundle)
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    inputs = [n for n in names if n.endswith(".in")]
    if inputs:
        os.makedirs(out_dir, exist_ok=True)
        for name in inputs:
            stem = name[:-3]
            process_file(
                os.path.join(in_dir, name),
                os.path.join(out_dir, stem + ".out"),
                bundle,
            )
        return 0
    if len(argv) == 2:
        process_file(argv[1], argv[1].rsplit(".", 1)[0] + ".out", bundle)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
