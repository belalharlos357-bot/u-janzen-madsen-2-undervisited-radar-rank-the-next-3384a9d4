# Undervisited Radar：预测 30 天内突破 10 万访问的小游戏（标准库，模型内嵌）。

import bisect
import json
import math
import os
import sys

# 树串字母表（3 字符 = 0..262143）。
_ALPHA = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+/"
_ALPHA_AT = {ch: i for i, ch in enumerate(_ALPHA)}

# 特征量化最小值与步长。
FMIN = [-0.739033, -0.739033, -0.877476, -0.914968, -0.376877, -7.399051,
        -7.463918, -3.872756, 0.067455, 0.587787, -4.442808, 0.129697,
        0.142857, 0.0, 0.0, 0.0, -1.123993, 0.0446, 0.0, 0.0, -3.499798,
        0.0, -0.33089, 0.693147, 3.78419, 0.004511, 2.675849, -0.241133,
        -0.301522, -0.094288, 0.03908, -2.262004, 1.0, 0.002667, -0.661398,
        -0.182254, -0.052169, 0.0, 0.0, 0.0]
FSCALE = [4.68e-06, 4.68e-06, 5.96e-06, 7.94e-06, 2.3e-06, 4.37e-05,
          3.7e-05, 1.758e-05, 7.06e-06, 1.288e-05, 1.764e-05, 3.29e-06,
          3.27e-06, 0.00019574, 3.81e-06, 1.102e-05, 9e-06, 3.64e-06,
          3.54e-06, 3.81e-06, 1.335e-05, 3.7e-06, 1.66e-06, 2.107e-05,
          2.419e-05, 3.8e-06, 2.875e-05, 1.93e-06, 2.3e-06, 9.3e-07,
          3.44e-06, 1.567e-05, 4.959e-05, 2.075e-05, 4.92e-06, 1.62e-06,
          1.57e-06, 3.8e-06, 3.8e-06, 3.8e-06]

# 树模型初始值与学习率。
GH_INIT = -3.50228
GH_LR = 0.08

# 逻辑回归标准化参数与权重。
LS_MU = [-0.15861, -0.16665, -0.15919, -0.16173, -0.16372, -3.0432,
         -3.27376, -2.61761, 0.5091, 2.45989, -1.82554, 0.45828, 0.26854,
         2.20887, 0.45568, 0.38907, 0.00885, 0.79677, 0.44025, 0.12731,
         -0.25808, 0.05599, -0.01544, 3.65168, 8.06783, 0.54776, 6.69674,
         -0.01097, -0.02796, 0.00506, 0.34532, -0.03807, 11.93161, 0.31057,
         0.01508, 0.00997, 0.17369, 0.49742, 0.49684, 0.49742]
LS_SD = [0.13663, 0.12592, 0.18289, 0.24769, 0.10681, 2.0623, 1.74286,
         0.96016, 0.26156, 0.62009, 0.79633, 0.21888, 0.1694, 5.93003,
         0.19391, 0.44153, 0.23274, 0.23962, 0.341, 0.33332, 0.73994,
         0.16475, 0.04877, 1.48091, 1.30356, 0.36987, 1.59132, 0.1805,
         0.19758, 0.02819, 0.19062, 0.42968, 4.02776, 0.48262, 0.09714,
         0.05519, 0.07998, 0.28867, 0.28927, 0.28867]
LS_W = [0.02261, 0.17726, -0.14302, -0.03081, 0.14023, 0.15905, 0.12151,
        0.17873, 0.1176, 0.04308, 0.11136, 0.03918, 0.02811, -0.37733,
        -0.01998, -0.19644, -0.177, 0.10276, -0.06711, -0.01837, 0.01141,
        0.07978, -0.02124, 0.00015, 0.08733, 0.02465, -0.0828, 0.18197,
        0.16428, 0.19262, -0.03213, 0.25573, 0.15647, 0.04638, -0.02993,
        0.16277, -0.07497, 0.11386, 0.14193, 0.15164]
LS_B = -3.97209

# 90 棵树的前序编码串。
TREES = (
    'N1EoAN6BaGNrybZLvL/LvXJNoFcFLwHHLvZUNcfPAN89aoLwcSLyUYNrybZLvTOLwes',
    'N1CRaNcL5DNuDmaLvOfLv/uN8dxQLvUlLwNUNcfPANtvraLw1ILxHBNvC5FLvSbLwmu',
    'N1CRaNlD5QNuDmaLvNBLvZALwsLN6F8GN8dxQLvRKLweuNfnl1LxhOLvTa',
    'N6BaGNuDmaNf2lFLvYSLvMFN6w/ZLvR0LwysNfnl1NttrPLw7OLwR4LvPo',
    'N1CRaNcL5DNuDmaLvOqLv++N8dxQLvUsLwykNvzWgLvRTNBS47Lw6ILwPN',
    'N6BaGNrybZLvMgNuylCLvQ3LwoGNaFVnN1H9aLvWjLwmWNd7EcLwIaLvT6',
    'N6CyZNgrBONf4MJLwjvLvPPNe000Lw0aLvNmNvyreLvPgNshP8LvUvLwtF',
    'N6BaGNuDmaNf2lFLvYYLvN3N5rwiLvRFLwszNfnl1N8cPOLw2yLwsCLvPs',
    'N1EoANlrpkNstaGLvNcLvXPNruEJLvVNLwB8NtvraLvRrNBQ49LvZVLwt/',
    'N6BaGNuDmaNr+a8LvMBLvVnNsOUVLvS3LwulN8cPONgsvVLw69LvU3Nr32CLvRjLwnK',
    'N6CyZNrybZNgrBOLvYzLvMCNf4W4LwbTLvOJNvyreLvPoNruEJLw2DLwoO',
    'N1CRaNrybZNyq4BLw0LLvNaNuylCLvRJLwnDNtvraNx76BLw2ELvQKNfnl1LwjoLvSK',
    'N6ILHNrr1BNyq4BLw2cLvMvN8fWwLvSFLwaRNfnl1NtvraLvYILwvILvRJ',
    'N6BaGNuylCNgxk/LvMULvWdNgrBOLwiHLvTvNd7EcNioDoLwfQLvT6LvPP',
    'N6BaGNlD5QNf3ULLvWZLvMNLw7TNd7EcNr32CLvQBLwfjLvP/',
    'N6BaGNuylCNgxk/LvN1LvXANgrBOLwpnLvUnN8cPONpqz0LwboLvVyNfnl1LwekLvRK',
    'N6w/ZNgrBONc2zJLwhCLvRSLvMYNe000N8dxQLvW3LwDhNetytLvNxLw6M',
    'N6BaGNrybZLvN1Nno62LwhmLvS8NgyHUN6ILHLw2SLwjzNr+a8LvP1Lw0a',
    'NrugWNDW4wLvMGN8ikrLvSrLw9YNnDwlNywlyLvPCLwc0LvOO',
    'NruEJN6ILHNc1qFLw6BLvQpNaE9zLvVILwajNBO2QNf4W4Lw6OLvOQNgvNjLwj7Lv+O',
    'NhNFjLvNCNnDwlNrfVmLvQMLwaaLvOC',
    'NhNFjLvNHNnDwlN8dxQLvYbLwaULvOP',
    'N6sepNvubrN1rQsLvX2LwbgLvNJNhP6yLvP4N9HdJLv/XLwcW',
    'N4mE8NeytyLvNONhQJeLwblLvWNNvy50NmuqTLw7lLvOvNhYJ9LwnHLw2x',
    'N6ILHNcL5DN8nPRLvS6Lw3kN8cPOLvWELwoHNtvraLvQ8Nfnl1LwhyLvT2',
    'Nrr1BN6ILHNyq4BLw69LvNWLw6UNf4W4N1rQsLvRrLwixNno62LvOzLw33',
    'NnDwlNtnEENyq4BLw0PLvOXNyx+wLwhlLw0HLvOb',
    'NshP8No+UJLvNxLw2bN8dxQNBW4wLvRDLw2GNguvyLwdmLvZv',
    'N6ILHNgtqINf4MJLweHLvXENr/5rLvRfLw5xNC+5HNvy+ULvUzLwfyNpRcMLw3kLvPd',
    'NnDwlNshP8Nyq4BLw7HLvOaNuDmaLw2HLwkzLvOn',
    'NhNFjLvOuNnDwlNr32CLvQcLw5ULvPH',
    'N4FyHNuylCNCU4TLvSaLw1yNrybZLvX3Lwi+Nd7EcN8cPOLw3hLwicLvSL',
    'NqjGXNCY8mNruEJLw0MLwhqNtxcRLvRsLw3ANgs8tN8gN7LvVpLwjIN0GOOLvPpLw5/',
    'NnDwlNpkMMNny/RLv/WLwC7NioDoLw3cLvT1LvOL',
    'NtnEELvOGN86BrLvOsNnDwlLw63LvPR',
    'N4FyHNcL5DNgt63Lw4nLvRvN8c5iLvWwLwjBNtvraLvS4Nfnl1LwcZLvTx',
    'N7w+kNyE7rNbekRLv+PLvPvN8dxQLvPrLw8HNgyHUNr32CLvTqLw9QNvIAxLvPmLvZZ',
    'Nrr1BNc1qFLwb6N6ILHLvOILw3/NuDmaNukx8Lw4fLvS0Nc26ILvUtLwjb',
    'N9HdJNDU4TNtDeGLvPALv/NNqexXLvR4LwbbNsOUVNd0m2LvPBLw5ZNf4W4LwnLLv+i',
    'NhNFjLvPaNhQJeNf41yLwyPLvWJNejIjLwckLv+q',
    'NhNFjLvPgNot7lLvPqNgvNjLw7oLvXI',
    'N4mE8LvOSNe000N8dxQLvW2LwlXNf3ChLvQoLw2N',
    'NrugWNc1qFNhQJeLwbYLv+2NuPrzLvQcLw4uNd0m2NcvzgLvPhLwd6Nf3ULLwtDLw3g',
    'N87baNny7vLvO8N2GoxLvTJLw4INhNFjLvQ0NhQJeLwpPLw1A',
    'Nrr1BNyq4BLw8wN6ILHLvNALw2ZN8dxQNi9SaLvSWLw5yNgvymLw9TLv+F',
    'NnDwlNnsjaN4rt7Lw89LvWkNgtZaLwksLv/ILvPO',
    'NDBZeNgrBONyww8LwjnLvVpLvOfNoGwDNbpUYLvWVLwfnN1H9aLvWFLw9i',
    'NitytNyx0hNrr1BLvV/LwlxNDBZeLvPILw0HN8pWvLvOTNhUhkLvUnLwcn',
    'NhNFjLvQ4NhQJeNf41yLwwLLvWhN4FyHLvZrLw69',
    'NshP8LvOQNywlyNkp3zLw2ZLvPWNyxGULwfALw0T',
    'NaPujNnDwlNpYVHLw78LvZlLvQvN8uYvLvZiNi9SaLvLiLv+g',
    'NDBZeNgrBON9JQRLvVCLw7uLvOgN8cPONgsvVLw4iLvRfNnsjaLv/TLwbf',
    'N8gN7NBW4wNgxk/LvNkLw5SNtvraLvSsLwa7NgvNjNnsjaLv/ZLwg9Nc2ZKLw7WLvSA',
    'NhNFjLvQqNhQJeNf41yLwrlLvWEN5LrNLv/CLwcn',
    'NnDwlNpkMMNnwuTLvWNLwp+Ne000Lw9MLv+hLvQy',
    'N86BrLvOqNukx8N7p04LvXTLwavNuylCLvRSLw42',
    'NnDwlNpkMMNgt63LwpjLw07N5LrNLv+MLw8mLvQI',
    'NhNFjLvQKNhXc9NywlyLvTPLwjJNDBZeLvPrLw2M',
    'NtnEELvQ9NuDmaN7npXLvOqLw24NCM4ELwgFLv+e',
    'Nc4O0NywlyLvRWNCnZXLvTlLwc/Ni4X5NavnNLvPCLw3CN8uYvLvPsLw57',
    'NrybZNd0iUNbQKjLvNkLw2aNyC5jLvVjLw6wNuylCNyE7rLvVyLw63NhSIiLvVELwhM',
    'Nrr1BNzh3EN8ldALvZNLwcYN6ILHLvO9Lw0ANguvyNnuB1Lv/qLwdhNpUzQLvS8Lw3l',
    'Nf4W4Nf3scNejIjLwbyLvRvNiJYJLwgiLvUGN0CYDLvOgNoMV7LvWNLw76',
    'Nf4W4Nf3scNejIjLw7jLvS6NCnZXLvUwLwcHN4FyHNgs8tLw1HLvRmNcc3hLw5vLvUn',
    'N6sepLvQzN3t+xNhP6yLvSeLw75N5H0yLvQjLw2n',
    'NnDwlNf4W4Nf3scLvZcLweaNoCzlLvQ4Lw10LvRl',
    'NDu0ELvQFNC+5HN1tEmLwfPLw1BNpRcMLv+sLvP8',
    'Nf4W4Nd0iUNoBp6Lw7KLvQjNiJYJLwgJLvUMN1EoAN9JQRLvPbLv+WNc6bJLw9hLvX6',
    'NaPujN6ILHN3qS6Lw2lLvVpNtvraLvTxLwbaNqqo4LvNiNpNJrLvWhLw9F',
    'N6sepLvQVNBBZeNoKQ7LwixLvXeNukx8Lw4TLvXR',
    'N8cPONc3EGNvzDfLvVsLwbtN5LrNLvOyLw1mNaLkoNBS47LvZSLwbRNCK1GLw5VLvT4',
    'N6sepLvR2N7eH2NhYJ9LwogLvXRNe000Lw9NLv+j',
    'N86BrNny7vLvOUNsOUVLvXnLw5bNot7lLvRbNgvNjLw5ZLvYU',
    'NnDwlNpGhRNetytLvYoLwejNoGwDLw3TLvXRLvRD',
    'NBS47Nf4W4NitytLw6fLvQvNbJJSLvPMLw0TNDY8mNgpFLLvSLLw9wNc4O0Lw2JLvSe',
    'NshP8No+UJLvPWLw2PNywlyN8uYvLvR8Lw2qNieNfLw0zLwcB',
    'NarwMNny7vLvOLN2CyRLvXBLw5jN7z9tNDK3LLw5CLvUwNaPujLwacLvUi',
    'NhNFjLvRWNhQJeNf41yLwkDLvWQNgs8tLw6sLv+1',
    'NaMfXN8dxQNoZNmLvUZLw98NBQ49Lv/0LwalNc2ZKNf3ChLvVsLwatNgqYvLv/GLvQ6',
    'Nd0cjNd02uNaF2KLvW3Lw8kLvNmN9NEON9GliLw0wLwabNgxRnLvPTLw5D',
    'N8cPONpUzQNBY8mLvP5Lv+oNpYVHLweBLvU8Nukx8NBO2QLvVBLwcmNaLkoLw3DLvUi',
    'NgyHUNd0f+NejIjLw6yLvPlN9NEOLw5MLvUhNu6bLLv/XLvQm',
    'Nf4W4NoGwDNd0cjLv/GLwiuNhXc9Lw5cLvTBNBO2QNuDmaLvO6Lw5rNd1qoLvUHLw4M',
    'Nc4soNvASYN3jdKLw8DLvTFNf3ChLvUWLwb+N6F8GNgs8tLw1KLvOyNavnNLvQYLw3v',
    'Ngs8tNeytyN1ubWLw9wLvQ2NshP8LvYcLwgqNaLkoNaHN/LvZ9Lw9GNi9SaLvQELw3p',
    'Nd02uN8dxQLvWnLwd5Nd0cjNr/5rLvOOLw0LNiheNLv+8Lw6a',
    'N87baNc4soNc41pLvWFLw4YLvPGNbekRNioDoLwdqLvWsNqielLw3mLvXN',
    'N8cPONgsvVNalYZLvVkLwajN6ILHLvOELv+xNukx8NBO2QLvXsLwanNuylCLvTSLw2U',
    'Nf4W4NCY8mN3ptiLv/7Lw9LLvSXN6ILHNc5e1Lv+TLvP8NgxRnLw6+LvSx',
    'NoGwDNeIjINDu0ELvToLwaSNsOUVLvPXLw1gNvzDfLvPqNpkMMLw8XLvXI',
)


def _sigmoid(z):
    # 稳定逻辑函数。
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _code3(text, at):
    # 读 3 字符块。
    return (_ALPHA_AT[text[at]] * 4096 + _ALPHA_AT[text[at + 1]] * 64
            + _ALPHA_AT[text[at + 2]])


def parse_tree(text):
    # 前序树串 -> 嵌套元组。
    def walk(at):
        tag = text[at]
        if tag == "L":
            return (_code3(text, at + 1) - 131072) / 1024.0, at + 4
        feat = _ALPHA_AT[text[at + 1]]
        q = _code3(text, at + 2)
        left, nxt = walk(at + 5)
        right, nxt = walk(nxt)
        return (feat, q, left, right), nxt

    node, _ = walk(0)
    return node


def tree_value(node, x, fmin, fscale):
    # 走到叶子。
    while isinstance(node, tuple):
        feat, q, left, right = node
        node = left if x[feat] <= fmin[feat] + q * fscale[feat] else right
    return node


_PARSED_TREES = [parse_tree(t) for t in TREES]


def model_probs(rows):
    # 概率 = 0.7 树 + 0.3 逻辑回归。
    probs = []
    for row in rows:
        x = row["x"]
        score = GH_INIT
        for tree in _PARSED_TREES:
            score += GH_LR * tree_value(tree, x, FMIN, FSCALE)
        p_tree = _sigmoid(score)
        z = LS_B
        for j in range(len(x)):
            z += LS_W[j] * (x[j] - LS_MU[j]) / LS_SD[j]
        probs.append(0.7 * p_tree + 0.3 * _sigmoid(z))
    return probs


def _median(vals):
    ordered = sorted(vals)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _slope_ls(ys):
    # 最小二乘斜率。
    n = len(ys)
    if n < 2:
        return 0.0
    xbar = (n - 1) / 2.0
    ybar = _mean(ys)
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - xbar
        num += dx * (y - ybar)
        den += dx * dx
    return num / den if den > 0.0 else 0.0


def _slope_ts(ys):
    # Theil-Sen 斜率。
    n = len(ys)
    if n < 5:
        return _slope_ls(ys)
    pair = []
    for i in range(n):
        for j in range(i + 1, n):
            pair.append((ys[j] - ys[i]) / (j - i))
    return _median(pair)


def _need_growth(level, need):
    # 二分解达标日增长率。
    if level <= 0.0:
        return 0.5
    lo, hi = -0.2, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if abs(mid) < 1e-9:
            total = level * 30.0
        else:
            total = level * (1.0 + mid) * ((1.0 + mid) ** 30 - 1.0) / mid
        if total < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _as_float(value, fallback=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _daily_of(game):
    raw = game.get("daily_visits") if isinstance(game, dict) else None
    if not isinstance(raw, list):
        return []
    return [_as_float(v, 0.0) for v in raw]


def platform_drift(games):
    # 成熟游戏斜率中位数。
    full = []
    recent = []
    for game in games:
        if not isinstance(game, dict):
            continue
        if _as_float(game.get("visits"), 0.0) < 25000.0:
            continue
        daily = _daily_of(game)
        if len(daily) < 2:
            continue
        logs = [math.log(v + 5.0) for v in daily]
        full.append(_slope_ls(logs))
        recent.append(_slope_ls(logs[-7:]))
    if len(full) < 20:
        return 0.0, 0.0
    return _median(full), _median(recent)


def snapshot_rows(games):
    # 40 维特征（37 + 3 百分位）。
    drift, drift7 = platform_drift(games)
    rows = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        visits = _as_float(game.get("visits"), 25000.0)
        if visits >= 25000.0:
            continue
        daily_all = _daily_of(game)
        if not daily_all:
            daily_all = [0.0]
        width = len(daily_all)
        try:
            age = int(game.get("days_since_release"))
        except (TypeError, ValueError):
            age = width
        keep = min(age, width) if age >= 1 else width
        if keep < 1:
            keep = 1
        d = daily_all[width - keep:]
        n = len(d)
        logs = [math.log(v + 5.0) for v in d]
        s_full = _slope_ls(logs)
        s_ts = _slope_ts(logs)
        s_7 = _slope_ls(logs[-7:])
        s_4 = _slope_ls(logs[-4:])
        s_first = _slope_ls(logs[:max(2, n // 2)])
        lv3 = _mean(d[-3:])
        lv7 = _mean(d[-7:])
        last = d[-1]
        fav = _as_float(game.get("favorites"), 0.0)
        sess = _as_float(game.get("avg_session_min"), 0.0)
        need = 100000.0 - visits
        need_rate = need / 30.0
        ratio = lv3 / need_rate if need_rate > 0.0 else 3.0
        gr = _need_growth(max(lv3, 1.0), need)
        s_sh = drift + (s_full - drift) * (n / (n + 6.0))
        fav_rate = (fav + 10.0) / (visits + 250.0)
        stay01 = _sigmoid(8.0 * (fav_rate - 0.055) + 0.12 * (sess - 15.0))
        stay = (math.log(fav_rate / (1.0 - fav_rate))
                + 0.5 * math.log(max(sess, 0.5)))
        gc = min(max(s_sh, -0.04), 0.22)
        proj_c = (lv3 * 30.0 / need if abs(gc) < 1e-9 else
                  lv3 * (1.0 + gc) * ((1.0 + gc) ** 30 - 1.0) / gc / need)
        tau = 3.0 + 9.0 * stay01
        cur = lv3
        grown = 0.0
        for t in range(1, 31):
            cur *= 1.0 + drift + (s_sh - drift) * math.exp(-t / tau)
            grown += cur
        proj_d = grown / need
        tail7 = d[-7:]
        tail_sum = sum(tail7)
        spike_share = max(tail7) / tail_sum if tail_sum > 0.0 else 0.0
        med = _median(d)
        spike_gap = (max(d) - med) / (med + 10.0)
        up = (sum(1 for i in range(n - 1) if d[i + 1] > d[i]) / (n - 1)
              if n >= 2 else 0.0)
        dmean = _mean(d)
        cv = (math.sqrt(_mean([(v - dmean) ** 2 for v in d])) / dmean
              if dmean > 0.0 else 0.0)
        if n >= 3:
            roll_peak = max(_mean(d[i:i + 3]) for i in range(n - 2))
            decay = lv3 / roll_peak if roll_peak > 0.0 else 1.0
        else:
            decay = 1.0
        peak_at = max(range(n), key=lambda i: d[i])
        peak_rec = (n - 1 - peak_at) / max(n, 1)
        young = 1.0 if n <= 4 else 0.0
        share14 = sum(daily_all) / visits if visits > 0.0 else 1.0
        log_ratio = math.log(ratio + 0.02)
        x = [s_full - gr, s_ts - gr, s_7 - gr, s_4 - gr, s_sh - gr,
             math.log(max(proj_c, 1e-6)), math.log(max(proj_d, 1e-6)),
             log_ratio, fav_rate * 10.0, math.log(max(sess, 0.5)), stay,
             stay01, spike_share, spike_gap, up, cv, s_4 - s_first, decay,
             peak_rec, young, young * log_ratio, young * stay01,
             young * (s_sh - gr), math.log(age + 1) if age + 1 > 0 else 0.0,
             math.log(visits + 10.0), share14,
             math.log(need / (lv3 + 1.0)), drift * 10.0, drift7 * 10.0,
             s_sh * stay01, stay01 * math.exp(-abs(s_sh) * 8.0),
             math.log((last + 5.0) / (lv7 + 5.0)), float(n), lv3 / 1000.0,
             s_full, s_sh, gr]
        rows.append({"id": gid, "x": x, "_pct_src": (proj_d, lv3, ratio)})
    for k in range(3):
        vals = sorted(row["_pct_src"][k] for row in rows)
        denom = max(len(vals), 1)
        for row in rows:
            row["x"].append(bisect.bisect_left(vals, row["_pct_src"][k]) / denom)
    for row in rows:
        del row["_pct_src"]
    return rows, drift


# 名次权重与前缀和。
_RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
_RANK_DEN = [sum(_RANK_W[:k]) for k in range(11)]


def _rest_dist(rest):
    # 其余突破个数分布。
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
    # 各名单长度期望分。
    adj = []
    for p in probs:
        clipped = min(max(p, 1e-6), 1.0 - 1e-6)
        adj.append(_sigmoid(math.log(clipped / (1.0 - clipped)) / 0.8))
    out = []
    top_len = min(10, len(adj))
    for length in range(top_len + 1):
        head = adj[:length]
        dist = _rest_dist(adj[length:])
        expect = 0.0
        for mask in range(1 << length):
            prob = 1.0
            gain = 0.0
            hits = 0
            for i in range(length):
                if (mask >> i) & 1:
                    prob *= head[i]
                    gain += _RANK_W[i]
                    hits += 1
                else:
                    prob *= 1.0 - head[i]
            if prob < 1e-12:
                continue
            for miss in range(11):
                if dist[miss] < 1e-12:
                    continue
                total_brk = hits + miss
                if total_brk == 0:
                    pts = 5.0 if length == 0 else 0.0
                else:
                    score = gain / _RANK_DEN[max(length, min(total_brk, 10))]
                    pts = 2.0 * ((score >= 0.2) + (score >= 0.4)
                                 + (score >= 0.6))
                expect += prob * dist[miss] * pts
        out.append(expect)
    return out


def choose_picks(rows, drift, probs):
    # 空周门 + 期望分选长。
    if not rows:
        return []
    order = sorted(range(len(rows)), key=lambda i: (-probs[i], rows[i]["id"]))
    ranked_ids = [rows[i]["id"] for i in order]
    ranked_ps = [float(probs[i]) for i in order]
    if drift < -0.018:
        return []
    if drift < -0.015 and sum(ranked_ps[:5]) < 1.0:
        return []
    expects = _expected_points(ranked_ps)
    best = max(expects)
    length = max(i for i, e in enumerate(expects) if e >= best - 0.25)
    if length == 0:
        length = 1
    return ranked_ids[:length]


def rank_snapshot(snap):
    games = snap.get("games") if isinstance(snap, dict) else None
    if not isinstance(games, list):
        games = []
    rows, drift = snapshot_rows(games)
    if not rows:
        return []
    return choose_picks(rows, drift, model_probs(rows))


def _load_snapshot(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    snap = json.loads(raw.decode("utf-8-sig"))
    return snap if isinstance(snap, dict) else {}


def _save_answer(path, picks):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    text = json.dumps({"ranked": picks}, separators=(",", ":"),
                      ensure_ascii=False) + "\n"
    with open(path, "wb") as fh:
        fh.write(text.encode("utf-8"))


def _run_file(in_path, out_path):
    try:
        picks = rank_snapshot(_load_snapshot(in_path))
    except Exception:
        picks = []
    _save_answer(out_path, picks)


def main(argv):
    args = argv[1:]
    if len(args) >= 2:
        _run_file(args[0], args[1])
        return 0
    in_dir = (os.environ.get("MAKEFUN_INPUT_DIR")
              or os.environ.get("INPUT_DIR") or "/input")
    out_dir = (os.environ.get("MAKEFUN_OUTPUT_DIR")
               or os.environ.get("OUTPUT_DIR") or "/output")
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    for name in names:
        src = os.path.join(in_dir, name)
        if os.path.isfile(src):
            _run_file(src, os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
