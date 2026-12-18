"""Theorem B.2, dimensions twelve through eighty-nine: the certificate for .855 <= b <= 1.003 and the seven
score rows with the phase criterion (18) and the score criterion (19).

Statement checked (numbers of the paper): Theorem B.2, part "Dimensions twelve through eighty-nine",
equations (18) and (19) and the table of seven rows (N, l, u, p, t, d). The inputs E = 1.010737 < R_10 - 1,
L = .4945528 < H_10, a_10 < 2.003 and 1.855 L < 1 are proved in thmB2_corner.py.

What is proved (rigorous, exact rational arithmetic):
  1. .855 <= b = x_1 - 1 <= 1.003: on [l, u] (units 1/D, D = 1e10) the first eleven speeds dominate
     (1 + l, 1 + floor((E D - u)/88)/D, 1, ..., 1); the eleven-cycle at these speeds is tested by the
     integer Rouche disk test of Proposition A.2 at lag L (C = 4945528000); bisection at integer
     midpoints. The number of terminal intervals is printed (the text says ten).
  2. Each row: pi is enclosed by 3.141592653589793238 < pi < 3.141592653589793239 (checked against an
     interval for pi); alpha = 2 pi/p in [alpha_lo, alpha_hi]; 0 < t < alpha_lo, alpha_hi < 1, t^2 < L;
     t cos_lo(alpha_hi - t) > L(1 + E/p) sin_up(alpha_hi) (cos decreasing, sin increasing on [0, 1];
     cos_lo = alternating Taylor sum through degree 10, a lower bound; sin_up through degree 9, an upper
     bound); d > 1 - 2L sin_low(t)/t (sin_low through degree 15, a lower bound).
     f_d(y) = y/(1+y)^2 + d y/(1+y) has f_d'' = (2y - 4)/(1+y)^4 - 2d/(1+y)^3 < 0 on [0, .855] (sympy for
     the formula). The minimum of sum_{i<=p} f_d(y_i) - p d over the ordered polytope {y_1 >= ... >= y_N
     >= 0, sum y = E, l <= y_1 <= u} is taken at a vertex: a constant prefix E/j, or m entries v in {l, u}
     followed by j - m entries (E - m v)/(j - m) in [0, v]; all vertices are evaluated exactly and the
     minimum slack is printed (the text says every row has slack > .00003). The rows cover [0, .855] for
     each N, and p is at most the smallest n of the row's range.
Nothing in this program is floating point except the eigenvalue proposals for the Rouche disks.

Run from the folder `final`:  python3 -I -B code/appendix_b/thmB2_scores.py      (about 5 seconds)
"""
import os
import sys
from fractions import Fraction as Fr
from math import isqrt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from mpmath import iv  # noqa: E402

from intervals import I, PI, Report, lt  # noqa: E402

R = Report()
iv.dps = 50
D = 10 ** 10
E = Fr('1.010737')
L = Fr('0.4945528')


def sin_low(x):
    term = total = x
    for j in range(1, 8):
        term = -term * x * x / ((2 * j) * (2 * j + 1))
        total += term
    return total


def sin_up(x):
    return x - x ** 3 / 6 + x ** 5 / 120 - x ** 7 / 5040 + x ** 9 / 362880


def cos_lo(x):
    return 1 - x ** 2 / 2 + x ** 4 / 24 - x ** 6 / 720 + x ** 8 / 40320 - x ** 10 / 3628800


def rouche(speeds, p, q, lag):
    if p <= 1 or q <= 1:
        return False
    m = isqrt((p - 1) ** 2 + (q - 1) ** 2)
    r = Fr(m * lag, D * D)
    if not (0 < r < Fr(15707, 10000)) or not Fr(p + 1) < m * sin_low(r):
        return False
    poly = [(1, 0)]
    prod = 1
    for g in speeds:
        prod *= g
        c0r, c0i = g - p, -q
        new = [(0, 0)] * (len(poly) + 1)
        for j, (xr, xi) in enumerate(poly):
            nr, ni = new[j]
            new[j] = (nr + xr * c0r - xi * c0i, ni + xr * c0i + xi * c0r)
            mr, mi = new[j + 1]
            new[j + 1] = (mr - xr, mi - xi)
        poly = new
    poly[0] = (poly[0][0] - prod, poly[0][1])
    return max(abs(poly[1][0]), abs(poly[1][1])) > sum(abs(xr) + abs(xi) for j, (xr, xi) in enumerate(poly) if j != 1)


def witness(speeds, lag):
    g = np.array(speeds, dtype=float) / D
    k = len(g)
    M = np.diag(g) @ (np.eye(k) - np.roll(np.eye(k), 1, axis=1))
    for lam in np.linalg.eigvals(M):
        if lam.imag > 0 and rouche(speeds, int(round(D * lam.real)), int(round(D * lam.imag)), lag):
            return True
    return False


# ------------------------------------------------------------------ 1. .855 <= b <= 1.003
print('1. Certificate for .855 <= b <= 1.003 (n >= 12)')
CL = int(L * D)
ED = int(E * D)
assert Fr(CL, D) == L and Fr(ED, D) == E
todo = [(8550000000, 10030000000)]
term = []
while todo:
    l, u = todo.pop()
    g = [D + l, D + (ED - u) // 88] + [D] * 9
    if witness(g, CL):
        term.append((l, u))
        continue
    m = (l + u) // 2
    if not l < m < u:
        raise ArithmeticError('cannot split')
    todo += [(l, m), (m, u)]
term.sort()
cont = term[0][0] == 8550000000 and term[-1][1] == 10030000000 and all(term[i][1] == term[i + 1][0] for i in range(len(term) - 1))
R.ok(cont, 'the terminal intervals cover [.855, 1.003]; on each the eleven-cycle at (1 + l, 1 + (E - u)/88 rounded down, '
     '1, ..., 1) has a certified mode of lag < L')
R.ok(len(term) == 10, '%d terminal intervals (the text: ten)' % len(term))

# ------------------------------------------------------------------ 2. the seven rows
print('2. The seven score rows')
PI_LO, PI_HI = Fr('3.141592653589793238'), Fr('3.141592653589793239')
R.ok(lt(I(PI_LO), PI) and lt(PI, I(PI_HI)), '3.141592653589793238 < pi < 3.141592653589793239')
y_, d_ = sp.symbols('y d', positive=True)
f_ = y_ / (1 + y_) ** 2 + d_ * y_ / (1 + y_)
R.ok(sp.simplify(sp.diff(f_, y_, 2) - ((2 * y_ - 4) / (1 + y_) ** 4 - 2 * d_ / (1 + y_) ** 3)) == 0,
     "f_d'' = (2y - 4)/(1 + y)^4 - 2d/(1 + y)^3 (exact): negative for 0 <= y <= .855 < 2 and d > 0, so f_d is concave")
R.ok(Fr('1.855') * L < 1, '1.855 L < 1 (each modulus |1 - l/g_i| increases in m beyond theta/L)')

rows = [(22, '0', '.855', 11, '.302786', '.0259388'), (69, '0', '.4275', 23, '.140527', '.0141467'),
        (69, '.4275', '.855', 12, '.276503', '.0234499'), (89, '0', '.106875', 70, '.045017', '.0112285'),
        (89, '.106875', '.21375', 30, '.106850', '.0127755'), (89, '.21375', '.4275', 17, '.192290', '.0169787'),
        (89, '.4275', '.855', 13, '.254339', '.0215240')]
smallest_n = {22: 12, 69: 23, 89: 70}
covered = {22: [], 69: [], 89: []}
print('     N   [l, u]              p   phase slack 1     phase slack 2     vertices  min score slack')
for N, l, u, p, t, d in rows:
    l, u, t, d = map(Fr, (l, u, t, d))
    covered[N].append((l, u))
    a_lo, a_hi = 2 * PI_LO / p, 2 * PI_HI / p
    c1 = 0 < t < a_lo and a_hi < 1 and t * t < L
    s2 = t * cos_lo(a_hi - t) - L * (1 + E / p) * sin_up(a_hi)
    s3 = d - (1 - 2 * L * sin_low(t) / t)
    f = lambda y: y / (1 + y) ** 2 + d * y / (1 + y)
    scores = []
    for j in range(1, N + 1):
        v = E / j
        if l <= v <= u:
            scores.append(min(p, j) * f(v) - p * d)
    for v in (l, u):
        for m in range(1, N):
            if m * v > E:
                break
            for j in range(m + 1, N + 1):
                w = (E - m * v) / (j - m)
                if 0 <= w <= v:
                    scores.append(min(p, m) * f(v) + max(0, min(p, j) - m) * f(w) - p * d)
    slack = min(scores)
    print('     %2d  [%-8s, %-8s]  %2d  %.10f  %.10f  %5d     %.8f' % (N, float(l), float(u), p, float(s2), float(s3), len(scores), float(slack)))
    R.ok(c1 and s2 > 0 and s3 > 0, 'row N = %d, [%s, %s], p = %d: phase criterion (18) holds (0 < t < alpha < 1, t^2 < L, '
         'both inequalities)' % (N, float(l), float(u), p))
    R.ok(slack > Fr(3, 10 ** 5), 'row N = %d, [%s, %s], p = %d: score criterion (19) on all %d vertices, minimum slack %.8f > .00003'
         % (N, float(l), float(u), p, len(scores), float(slack)))
    R.ok(p <= smallest_n[N] and u <= Fr('.855'), 'row N = %d: p = %d <= %d (smallest n of the range), u <= .855' % (N, p, smallest_n[N]))
for N, ivs in covered.items():
    ivs.sort()
    ok = ivs[0][0] == 0 and ivs[-1][1] == Fr('.855') and all(ivs[i][1] == ivs[i + 1][0] for i in range(len(ivs) - 1))
    R.ok(ok, 'N = %d: the rows cover 0 <= y_1 <= .855' % N)

R.finish()
