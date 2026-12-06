"""Undervisited Radar R4: rank games under 25,000 visits by 30-day breakout odds.

Standard library only: 24 depth-3 boosted trees blended 0.7/0.3 with soft-label
logistic regression over 40 features, exact expected-points list policy.
Run as `python3 main.py <in> <out>` or with MAKEFUN_INPUT_DIR/OUTPUT_DIR set.
"""

import base64
import bisect
import json
import math
import os
import sys

# Fitted constants: threshold table, folded logistic weights, bit-packed trees.
INIT = -3.502
LRATE = 0.14
LEAF_LO = -1.02
LEAF_HI = 13.11
LCB_COEF = 0.6327
LOGIT_B = -4.981
USED = [1, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 21, 23, 24, 25, 27, 28, 29, 30, 31, 34, 35, 37, 38, 39]
THR_S = "0.004804,0.03456;-1.216,0.2989;-3.186,-2.463,-1.831,-1.229,-0.6824;-3.051;0.3323,0.4377,0.4585;2.821;0.3545,0.7735;6.116;0,0.4,0.6154;0.1055,0.1816,0.2095,0.2214,1.053;-0.2842,-0.1308,-0.107,-0.07351,0,0.0471,0.1045,0.1232;0.7857,0.8075,0.8314;0.6429,0.6667;0.5929;2.773,3.332,4.103;7.997;0.3274;-0.2171,-0.02739,0.001174,0.02926;-0.1335,0.07428,0.1788;0.01448,0.02033,0.03091,0.04163;0.3166,0.5157,0.5753;-0.3253,-0.07504;0.0006426,0.03883;-0.04342,0.007611;0.9033;0.3728,0.8722;0.5904,0.9033"
LW_S = "-0.03359,2.036,-1.414,-0.1403,1.798,0.1022,0.07551,0.2746,0.5176,0.09564,0.2032,0.1796,0.855,-0.0887,-0.2529,-0.6635,-1.032,0.4075,-0.1085,-0.15,-0.09601,0.974,-0.172,0.01343,0.1105,0.02572,-0.06111,0.9034,0.6935,12.85,-0.6051,0.9655,0.07315,0.05953,-0.7844,5.843,-1.059,0.4247,0.6638,0.7344"
PACKED = "074@|1~~Aei5LV45A@CwYycQkC>U`H5`>fp<E&u9B!&S&f|VQ-2$~omi4%cPV5HR*!ZHaUgqR4CI1s`HJV6N|Bne4)G{9jfBVdFWSu#<egO!2^lp;bR1tNo)5Q0cZ@={I>Fd!KiIZ}=y1maj|<Dh~i1g3$8D5c>-K?)Kyl$3)^2_?oBIs_zGWnsxlSU`lLC}AZ^Xc%I~2&IsSL|PQe1|dL$jW~=5_$U*J5olndgeZ9U62b)HL?EMJiwG7%2(p@r2o(Yb8bSpU2_a(z2$>SX1VUgS;}!{6qlplLB;%rBO9&&00G5h^1W7f<8aUv9hfH9~c^G4f5P}e);~<L&BFK@OhG-z-j1!3fm5PFbL|PQe1}G4dhA9phsS*kjC;"

THR = [[float(v) for v in part.split(",")] for part in THR_S.split(";")] if THR_S else []
LW = [float(v) for v in LW_S.split(",")] if LW_S else []
LEAF_STEP = (LEAF_HI - LEAF_LO) / 127.0

RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
RANK_DEN = [sum(RANK_W[:k]) for k in range(11)]


def _med(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    xb, yb = (n - 1) / 2.0, _mean(ys)
    num = den = 0.0
    for i, y in enumerate(ys):
        dx = i - xb
        num += dx * (y - yb)
        den += dx * dx
    return num / den if den > 0 else 0.0


def _slope_ts(ys):
    n = len(ys)
    if n < 5:
        return _slope(ys)
    return _med([(ys[j] - ys[i]) / (j - i) for i in range(n) for j in range(i + 1, n)])


def _need_growth(level, need):
    # Constant daily growth reaching `need` more visits in 30 days (bisection).
    if level <= 0:
        return 0.5
    lo, hi = -0.2, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        tot = level * 30 if abs(mid) < 1e-9 else level * (1 + mid) * ((1 + mid) ** 30 - 1) / mid
        if tot < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _sig(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _daily(game):
    raw = game.get("daily_visits")
    if not isinstance(raw, list):
        return []
    out = []
    for v in raw:
        try:
            out.append(max(float(v), 0.0))
        except (TypeError, ValueError):
            out.append(0.0)
    return out


def _visits(game):
    try:
        return float(game.get("visits", 25000))
    except (TypeError, ValueError):
        return 25000.0


def _num(game, key):
    try:
        return float(game.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _drift(games):
    # Platform drift: median log-slope of established games (full window, last 7).
    full, recent = [], []
    for g in games:
        if _visits(g) < 25000:
            continue
        d = _daily(g)
        if len(d) < 2:
            continue
        logs = [math.log(v + 5) for v in d]
        full.append(_slope(logs))
        recent.append(_slope(logs[-7:]))
    if len(full) < 20:
        return 0.0, 0.0
    return _med(full), _med(recent)


def snapshot_rows(snap):
    # ([(game_id, 40 features)], drift, drift7) for games under 25,000 visits.
    games = snap.get("games") if isinstance(snap, dict) else None
    if not isinstance(games, list):
        return [], 0.0, 0.0
    drift, drift7 = _drift(games)
    rows = []
    aux = []
    for g in games:
        if not isinstance(g, dict) or "id" not in g:
            continue
        visits = _visits(g)
        if visits >= 25000:
            continue
        dall = _daily(g) or [0.0]
        width = len(dall)
        try:
            age = int(g.get("days_since_release"))
        except (TypeError, ValueError):
            age = width
        keep = max(min(age, width) if age >= 1 else width, 1)
        d = dall[width - keep:]
        n = len(d)
        logs = [math.log(v + 5) for v in d]
        s_full, s_ts = _slope(logs), _slope_ts(logs)
        s_7, s_4 = _slope(logs[-7:]), _slope(logs[-4:])
        s_first = _slope(logs[:max(2, n // 2)])
        lv3, lv7, last = _mean(d[-3:]), _mean(d[-7:]), d[-1]
        fav = _num(g, "favorites")
        sess = _num(g, "avg_session_min")
        need = 100000.0 - visits
        need_rate = need / 30.0
        ratio = lv3 / need_rate if need_rate > 0 else 3.0
        gr = _need_growth(max(lv3, 1.0), need)
        s_sh6 = drift + (s_full - drift) * (n / (n + 6.0))
        s_sh = drift + (s_full - drift) * (n / (n + 12.0))
        fav_rate = (fav + 10.0) / (visits + 250.0)
        fr = min(max(fav_rate, 1e-9), 1.0 - 1e-9)
        stay01 = _sig(8.0 * (fav_rate - 0.055) + 0.12 * (sess - 15.0))
        stay = math.log(fr / (1.0 - fr)) + 0.5 * math.log(max(sess, 0.5))
        gc = min(max(s_sh6, -0.04), 0.22)
        proj_c = lv3 * 30.0 / need if abs(gc) < 1e-9 else lv3 * (1 + gc) * ((1 + gc) ** 30 - 1) / gc / need
        tau = 3.0 + 9.0 * stay01
        cur, grown = lv3, 0.0
        for t in range(1, 31):
            cur *= 1.0 + drift + (s_sh6 - drift) * math.exp(-t / tau)
            grown += cur
        proj_d = grown / need
        tail7 = d[-7:]
        ts7 = sum(tail7)
        spike_share = max(tail7) / ts7 if ts7 > 0 else 0.0
        md = _med(d)
        spike_gap = (max(d) - md) / (md + 10.0)
        up = sum(1 for i in range(n - 1) if d[i + 1] > d[i]) / (n - 1) if n >= 2 else 0.0
        dm = _mean(d)
        cv = math.sqrt(_mean([(v - dm) ** 2 for v in d])) / dm if dm > 0 else 0.0
        rp = max(_mean(d[i:i + 3]) for i in range(n - 2)) if n >= 3 else 0.0
        decay = lv3 / rp if rp > 0 else 1.0
        peak_at = max(range(n), key=lambda i: d[i])
        peak_rec = (n - 1 - peak_at) / max(n, 1)
        young = 1.0 if n <= 4 else 0.0
        share14 = sum(dall) / visits if visits > 0 else 1.0
        log_ratio = math.log(ratio + 0.02)
        x = [s_full - gr, s_ts - gr, s_7 - gr, s_4 - gr, s_sh - gr,
             math.log(max(proj_c, 1e-6)), math.log(max(proj_d, 1e-6)), log_ratio,
             fav_rate * 10.0, math.log(max(sess, 0.5)), stay, stay01, spike_share,
             spike_gap, up, cv, s_4 - s_first, decay, peak_rec, young,
             young * log_ratio, young * stay01, young * (s_sh - gr),
             math.log(age + 1), math.log(visits + 10), share14,
             math.log(need / (lv3 + 1.0)), drift * 10.0, drift7 * 10.0,
             s_sh * stay01, stay01 * math.exp(-abs(s_sh) * 8.0),
             math.log((last + 5.0) / (lv7 + 5.0)), float(n), lv3 / 1000.0,
             s_full, s_sh, gr]
        rows.append((str(g["id"]), x))
        aux.append((proj_d, lv3, ratio))
    for k in range(3):
        vals = sorted(a[k] for a in aux)
        den = max(len(vals), 1)
        for (_, x), a in zip(rows, aux):
            x.append(bisect.bisect_left(vals, a[k]) / den)
    return rows, drift, drift7


_TREES = None


def _trees():
    global _TREES
    if _TREES is not None:
        return _TREES
    raw = base64.b85decode(PACKED.encode("ascii"))
    total = len(raw) * 8
    bits = int.from_bytes(raw, "big")
    pos = [0]

    def take(nbits):
        v = (bits >> (total - pos[0] - nbits)) & ((1 << nbits) - 1)
        pos[0] += nbits
        return v

    def build():
        if take(1):
            return ("L", take(7))
        ui, ti = take(5), take(4)
        return ("N", ui, ti, build(), build())

    _TREES = [build() for _ in range(24)]
    return _TREES


def predict_probability(x, drift, drift7):
    # Blended probability; quiet weeks penalise young games (LCB term).
    score = INIT
    for tree in _trees():
        node = tree
        while node[0] == "N":
            _, ui, ti, left, right = node
            node = left if x[USED[ui]] <= THR[ui][ti] else right
        score += LRATE * (LEAF_LO + node[1] * LEAF_STEP)
    z = LOGIT_B + sum(w * v for w, v in zip(LW, x))
    p = 0.7 * _sig(score) + 0.3 * _sig(z)
    n = x[32]
    if drift < -0.005 and drift7 < -0.008 and n <= 5:
        pc = min(max(p, 0.01), 0.99)
        p = min(max(p - LCB_COEF * math.sqrt(pc * (1.0 - pc)) / math.sqrt(n), 0.0), 1.0)
    return p


def _rest_dist(rest):
    dist = [0.0] * 11
    dist[0] = 1.0
    for p in rest:
        nxt = [0.0] * 11
        for k in range(11):
            if dist[k] == 0.0:
                continue
            nxt[k] += dist[k] * (1.0 - p)
            nxt[min(k + 1, 10)] += dist[k] * p
        dist = nxt
    return dist


def _expected_points(probs):
    adj = []
    for p in probs:
        c = min(max(p, 1e-6), 1.0 - 1e-6)
        adj.append(_sig(math.log(c / (1.0 - c)) / 0.8))
    out = []
    for length in range(min(10, len(adj)) + 1):
        head = adj[:length]
        dist = _rest_dist(adj[length:])
        exp = 0.0
        for mask in range(1 << length):
            prob, gain, hits = 1.0, 0.0, 0
            for i in range(length):
                if (mask >> i) & 1:
                    prob *= head[i]
                    gain += RANK_W[i]
                    hits += 1
                else:
                    prob *= 1.0 - head[i]
            if prob < 1e-12:
                continue
            for miss in range(11):
                if dist[miss] < 1e-12:
                    continue
                tb = hits + miss
                if tb == 0:
                    pts = 5.0 if length == 0 else 0.0
                else:
                    sc = gain / RANK_DEN[max(length, min(tb, 10))]
                    pts = 2.0 * ((sc >= 0.2) + (sc >= 0.4) + (sc >= 0.6))
                exp += prob * dist[miss] * pts
        out.append(exp)
    return out


def rank_games(rows, drift, drift7):
    if not rows:
        return []
    scored = [(predict_probability(x, drift, drift7), gid) for gid, x in rows]
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    if (drift + drift7) / 2.0 < -0.0175 or (drift < -0.018 and drift7 < -0.018) \
            or (drift < -0.015 and drift7 < -0.015 and sum(probs[:5]) < 1.0):
        return []
    ex = _expected_points(probs)
    best = max(ex)
    length = max(i for i, e in enumerate(ex) if e >= best - 0.25)
    if length == 0:
        length = 1
    return [gid for _, gid in scored[:length]]


def solve(snap):
    rows, drift, drift7 = snapshot_rows(snap)
    return rank_games(rows, drift, drift7)


def _solve_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8-sig") as f:
            snap = json.load(f)
    except (OSError, ValueError):
        snap = {}
    picks = solve(snap)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")


def main(argv):
    args = argv[1:]
    if len(args) >= 2:
        _solve_file(args[0], args[1])
        return 0
    if len(args) == 1:
        out = args[0][:-3] + ".out" if args[0].endswith(".in") else args[0] + ".out"
        _solve_file(args[0], out)
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        os.makedirs(out_dir, exist_ok=True)
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                _solve_file(os.path.join(in_dir, name),
                            os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
