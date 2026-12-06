#!/usr/bin/env python3
"""Undervisited Radar: rank under-25k-visit games by 30-day breakout odds.

Boosted trees + logistic regression, quiet-week penalty, empty-week gate,
exact expected-points list length. Standard library only.
"""
import base64, json, math, os, sys
from statistics import median as med

INIT, LR, MX, COEF, LB = -3.502, 0.14, 13.11, 0.6327, -3.3
THR = "0.004804,0.03456;;;;-3.186,-2.463,-1.831,-1.229,-0.6824;;0.3323,0.4377,0.4585;;;0.5451;0.3545,0.7735;6.116;0.2214,1.053;0.0471;0.7857,0.8075;0.6429;;4.103;7.997;4.992;-0.2171,-0.02739,-0.001766,0.001174,0.02926;-0.1335,0.1788;0.01448,0.04163;0.5157,0.5753;-0.07504,-0.017;;;;;;0.5904"
LW = "1.4,-0.37,2,0.098,0.084,0.32,0.4,0.00042,0.2,0,0.14,-0.092,-0.45,-0.74,0.00034,-0.03,0.36,-0,0.029,-0.039,0.91,0.66,13,0,0.73,0.032,4.2,-0.54,0.37,0.69,0.8"
TREES_B85 = "0EnzeZ+SprpX(bn02FK)S-FHqpB4zLEG#eH!4-@P6&7l+u)^@OTLe}NZZPR$!ovcmEx;CLB3#y~vtgCS9V`+ktQlFEhf4%D9BedaaDv4htBkcoC~Q1uWod>DnUXA0S((DLK+4?gI97;IS(SoA0*1`&%@K`f3o#H`jrZSu-~"
RW = [1 / math.log2(i + 2) for i in range(10)]
RDEN = [sum(RW[:k]) for k in range(11)]
log, sqrt, exp = math.log, math.sqrt, math.exp

_THR = [[float(v) for v in p.split(",")] if p else None for p in THR.split(";")]
_LW = [float(v) for v in LW.split(",")]
_raw = base64.b85decode(TREES_B85)
_data = int.from_bytes(_raw, "big")
_total = len(_raw) * 8
_pos = [0]


def _take(n):
    _pos[0] += n
    return (_data >> (_total - _pos[0])) & ((1 << n) - 1)


def _node():
    if _take(1):
        return _take(5)
    ui, ti = _take(5), _take(3)
    return (ui, ti, _node(), _node())


TREES = [_node() for _ in range(24)]


def sig(z):
    return 1 / (1 + exp(-z)) if z >= 0 else exp(z) / (1 + exp(z))


def slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    return (sum(i * y for i, y in enumerate(ys)) - (n - 1) * sum(ys) / 2) / (n * (n * n - 1) / 12)


def slope_ts(ys):
    n = len(ys)
    return slope(ys) if n < 5 else med([(ys[j] - ys[i]) / (j - i) for i in range(n) for j in range(i + 1, n)])


def need_growth(level, need):
    lo, hi = -0.2, 1.0
    for _ in range(30):
        m = (lo + hi) / 2
        tot = level * (30 if abs(m) < 1e-9 else (1 + m) * ((1 + m) ** 30 - 1) / m)
        lo, hi = (m, hi) if tot < need else (lo, m)
    return (lo + hi) / 2


def drift_of(games):
    full, recent = [], []
    for g in games:
        if float(g.get("visits", 0)) < 25000:
            continue
        d = g.get("daily_visits", [])
        if len(d) < 2:
            continue
        logs = [log(float(v) + 5) for v in d]
        full.append(slope(logs)); recent.append(slope(logs[-7:]))
    return (med(full), med(recent)) if len(full) >= 20 else (0.0, 0.0)


def snapshot_rows(snap):
    games = snap["games"]
    drift, drift7 = drift_of(games)
    rows = []
    for g in games:
        visits = float(g.get("visits", 25000))
        if visits >= 25000:
            continue
        dall = [float(v) for v in g.get("daily_visits", [])] or [0.0]
        width = len(dall)
        try: age = int(g.get("days_since_release"))
        except Exception: age = width
        keep = min(age, width) if age >= 1 else width
        d = dall[width - keep:]
        n = len(d)
        logs = [log(v + 5) for v in d]
        sf, st = slope(logs), slope_ts(logs)
        s7, s4, s0 = slope(logs[-7:]), slope(logs[-4:]), slope(logs[:max(2, n // 2)])
        lv3, lv7 = sum(d[-3:]) / len(d[-3:]), sum(d[-7:]) / len(d[-7:])
        sess = float(g.get("avg_session_min", 0))
        need = 100000 - visits
        ratio = lv3 / (need / 30) if need > 0 else 3.0
        gr = need_growth(max(lv3, 1.0), need)
        s6, sh = drift + (sf - drift) * (n / (n + 6.0)), drift + (sf - drift) * (n / (n + 12.0))
        fr = (float(g.get("favorites", 0)) + 10) / (visits + 250)
        so = sig(8 * (fr - 0.055) + 0.12 * (sess - 15))
        gc = min(max(s6, -0.04), 0.22)
        pc = lv3 * 30 / need if abs(gc) < 1e-9 else lv3 * (1 + gc) * ((1 + gc) ** 30 - 1) / gc / need
        cur, grown = lv3, 0.0
        for t in range(1, 31):
            cur *= 1 + drift + (s6 - drift) * exp(-t / (3 + 9 * so)); grown += cur
        pd = grown / need
        ts = sum(d[-7:]); ss = max(d[-7:]) / ts if ts > 0 else 0.0
        sg = (max(d) - med(d)) / (med(d) + 10)
        dm = sum(d) / n
        cv = sqrt(sum((v - dm) ** 2 for v in d) / n) / dm if dm > 0 else 0.0
        rp = max((sum(d[i:i + 3]) for i in range(n - 2)), default=0) / 3
        decay = lv3 / rp if rp > 0 else 1.0
        pr = (n - 1 - d.index(max(d))) / n
        ls = log(max(sess, 0.5))
        x = [st - gr, s7 - gr, sh - gr, log(max(pc, 1e-6)), log(max(pd, 1e-6)),
             log(ratio + 0.02), fr * 10, ls, log(fr / (1 - fr)) + 0.5 * ls, so, ss, sg,
             cv, s4 - s0, decay, pr, (1.0 if n <= 4 else 0.0) * so, log(age + 1),
             log(visits + 10), log(need / (lv3 + 1)), drift * 10, drift7 * 10, sh * so,
             so * exp(-abs(sh) * 8), log((d[-1] + 5) / (lv7 + 5)), float(n), sh, gr]
        rows.append((g["id"], x, (pd, lv3, ratio)))
    pcts = [sorted(r[2][k] for r in rows) for k in range(3)]
    den = len(rows) or 1
    for r in rows:
        r[1].extend(pcts[k].index(r[2][k]) / den for k in range(3))
    return [(r[0], r[1]) for r in rows], drift, drift7


def predict_probability(x, drift, drift7):
    f = INIT
    for t in TREES:
        node = t
        while isinstance(node, tuple):
            ui, ti, left, right = node
            node = left if x[ui] <= _THR[ui][ti] else right
        s = node / 15.5 - 1
        f += LR * s * abs(s) * MX
    z = LB + sum(w * v for w, v in zip(_LW, x))
    p = 0.7 * sig(f) + 0.3 * sig(z)
    if drift < -0.005 and drift7 < -0.008 and x[25] <= 5:
        pc = min(max(p, 0.01), 0.99)
        p = min(max(p - COEF * sqrt(pc * (1 - pc)) / sqrt(x[25]), 0.0), 1.0)
    return p


def expected_points(probs):
    adj = [sig(log(c / (1 - c)) / 0.8)
           for c in (min(max(p, 1e-6), 1 - 1e-6) for p in probs)]
    out = []
    for length in range(min(10, len(adj)) + 1):
        dist = [1.0] + [0.0] * 10
        for p in adj[length:]:
            dist[10] += dist[9] * p
            for k in range(9, 0, -1):
                dist[k] = dist[k] * (1 - p) + dist[k - 1] * p
            dist[0] *= 1 - p

        def walk(i, prob, gain, hits):
            if i == length:
                total = 0.0
                for miss in range(11):
                    if dist[miss] < 1e-12:
                        continue
                    tb = hits + miss
                    if tb == 0:
                        pts = 5.0 if length == 0 else 0.0
                    else:
                        sc = gain / RDEN[max(length, min(tb, 10))]
                        pts = 2.0 * ((sc >= 0.2) + (sc >= 0.4) + (sc >= 0.6))
                    total += dist[miss] * pts
                return prob * total
            return (walk(i + 1, prob * adj[i], gain + RW[i], hits + 1)
                    + walk(i + 1, prob * (1 - adj[i]), gain, hits))

        out.append(walk(0, 1.0, 0.0, 0))
    return out


def rank_snapshot(snap):
    rows, drift, drift7 = snapshot_rows(snap)
    if not rows:
        return []
    scored = sorted(((predict_probability(x, drift, drift7), gid) for gid, x in rows),
                    key=lambda t: (-t[0], t[1]))
    probs, ids = zip(*scored)
    if ((drift + drift7) / 2 < -0.0175 or (drift < -0.018 and drift7 < -0.018)
            or (drift < -0.015 and drift7 < -0.015 and sum(probs[:5]) < 1.0)):
        return []
    ex = expected_points(probs)
    length = max(i for i, e in enumerate(ex) if e >= max(ex) - 0.25)
    return list(ids[:max(length, 1)])


def run_one(inp, outp):
    with open(outp, "w") as fh:
        fh.write(json.dumps({"ranked": rank_snapshot(json.load(open(inp)))}) + "\n")


def main(argv):
    if len(argv) > 1:
        run_one(argv[1], argv[2] if len(argv) > 2 else argv[1].rsplit(".", 1)[0] + ".out")
        return 0
    in_dir, out_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input"), os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            run_one(in_dir + "/" + name, out_dir + "/" + name[:-3] + ".out")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
