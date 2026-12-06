import os, json, math, statistics
V = [1.1,22,2.8,.041,.13,.028,-.12,.59,.37,.69]
T = [(1,29,1,8),(8,-6370,1,6),(0,1300,0,(9,915,2,7)),(8,-4900,1,(6,62,11,6)),(0,1330,1,(8,-6370,1,7)),(8,-3650,1,(0,1300,1,8)),(8,-4900,1,(9,915,2,(6,62,11,7))),(8,-3650,1,(0,1390,1,(1,29,6,11))),(1,29,1,(6,12230,(8,-1320,7,10),1)),(1,29,1,(6,12230,(8,-2430,6,10),1)),(8,-3650,1,(0,1360,1,(9,875,6,10))),(2,69,(8,-3650,1,(0,1430,1,10)),(4,710,(9,665,8,20),8)),(2,10,(4,1550,1,(9,915,1,12)),(6,12230,(8,-1950,8,13),1))]
W = [1 / math.log(i + 2, 2) for i in range(10)]
D = [sum(W[:k]) for k in range(11)]

def pf(x):
 F = -3.5
 for t in T:
  while type(t) == tuple:
   t = t[2 + (x[t[0]] * 2000 > t[1])]
  F += 2.098 * abs(s := (t + 11) / 15.5 - 1) * s
 return .65 / (1 + math.exp(-F)) + .35 / (1 + math.exp(2.6 - sum(w * v for w, v in zip(V, x))))

def sl(y):
 return statistics.linear_regression(range(len(y)), y)[0] if y[1:] else 0

def sr(q):
 c, s, b, o = [], [], [], []
 for g in q.get("games", []):
  a = g.get("daily_visits") or [0]
  f = g.get("visits", 25000)
  e = [math.log(v + 5) for v in a]
  if f >= 25000:
   if e[1:]:
    s.append(sl(e))
    b.append(sl(e[-7:]))
  else:
   c.append((g, f, a, e))
 D, z = (statistics.median(s), statistics.median(b)) if len(s) >= 20 else (0, 0)
 for g, f, a, e in c:
  j = int(g.get("days_since_release") or len(a))
  d = a
  if j > 0:
   d, e = a[-j:], e[-j:]
  n = len(d)
  k = sl(e)
  l = sum(d[-3:]) / min(3, n)
  m = 1e5 - f
  p, v, r = .8, 2, m / max(l, 1)
  for _ in range(25):
   u = (p + v) * .5
   if u * (u ** 30 - 1) / (u - 1) < r:
    p = u
   else:
    v = u
  w = (p + v) * .5 - 1
  y = (g.get("favorites", 0) + 10) / (f + 250)
  h = 1 / (1 + math.exp(-(8 * (y - .055) + .12 * (g.get("avg_session_min", 0) - 15))))
  G, i = 0, l
  for t in range(1, 31):
   i *= 1 + D + (k - D) * n / (n + 6) * math.exp(-t / (4 + 9 * h))
   G += i
  x = [l / (max(d) or 1), (D + (k - D) * n / (n + 12)) * h, (statistics.median((e[j] - e[i]) / (j - i) for j in range(n) for i in range(j)) if n >= 5 else k) - w, n, max(d[-7:]) / (sum(d[-7:]) or 1), (n < 5) * h, (max(d) - statistics.median(d)) / (statistics.median(d) + 10), math.log(l * 30 / m + .02), math.log(max(G, 0) / m + 1e-6), y * 10]
  o.append((g["id"], x))
 return o, D, z

def solve(q):
 o, d, z = sr(q)
 if not o or d < -.015 > z:
  return {"ranked": []}
 f = [pf(x) for _, x in o]
 if z < -.008:
  f = [max(p - .57 * (p * (1 - p) / x[3]) ** .5, 0) if x[3] <= 5 else p for p, (_, x) in zip(f, o)]
 j = sorted((-p, r[0]) for p, r in zip(f, o))
 k = [1 / (1 + ((1 - c) / c) ** 1.25) for c in (max(-p, 1e-6) for p, _ in j)]
 L = min(10, len(k))
 s = [1] + [0] * 10
 a = [s] * (L + 1)
 for i in range(len(k) - 1, -1, -1):
  p = k[i]
  s = [s[k] * (1 - p) + (s[k - 1] * p if k else 0) for k in range(10)] + [s[10] + p * s[9]]
  if i <= L:
   a[i] = s
 w = [a[0][0] * 5]
 for x in range(1, L + 1):
  b = a[x]
  m = 0
  s = [(1, 0, 0)]
  for i in range(x):
   s = [(t * (1 - k[i]), g, h) for t, g, h in s] + [(t * k[i], g + W[i], h + 1) for t, g, h in s]
  for t, g, h in s:
   for y, u in enumerate(b):
    m += t * u * 2 * min(int(g / D[max(x, min(h + y, 10))] * 5 + 1e-9), 3)
  w.append(m)
 x = max(i for i, e in enumerate(w) if e >= max(w) - .2) or 1
 return {"ranked": [g for _, g in j[:x]]}

def main():
 a = os.environ.get("INPUT_DIR", "/input")
 b = os.environ.get("OUTPUT_DIR", "/output")
 for c in os.listdir(a):
  if c[-3:] == ".in":
   json.dump(solve(json.load(open(a + "/" + c))), open(b + "/" + c[:-3] + ".out", "w"))

if __name__ == "__main__": main()