"""Theorem B.2: the finite rational covers for n = 10 and n = 11 (reduction to the corner (17)).

Statement checked (numbers of the paper): Theorem B.2, "Certificate for the reduction to (17)": every sorted
allocation with total speed n - 1 + R_k (k = n - 1) and smallest speed at least the induction cutoff
(.98958 for n = 10, .99980 for n = 11) either lies in the corner (17) or has a subset cycle with a mode of
lag below C/D < H_k (C = 4946063640, 4945528077; C/D < H_k is proved in thmB2_corner.py together with
|1e10 R_k - centre| < 10 and the cutoffs).

What is proved (rigorous, exact integer arithmetic): own implementation of the cover described in the
text. Speeds in units 1/D, D = 1e10; the total lies within ten units of (n - 1)D + 20097380560 or
(n - 1)D + 20107370750. Each coordinate starts at the cutoff, with upper limit the maximal total less the
other cutoffs; the outward tightening of Proposition A.2 (twice) with the upper and lower totals;
inconsistent boxes are discarded; the corner test (x_1 within 1e-4 - 10 units of the centre on both
sides, x_2 <= 1.00015); otherwise prefixes of lengths 3, n, n - 1, ..., 4 at the lower speeds a_i <= x_i
are tested by the integer Rouche disk test of Proposition A.2 (lag C/D); otherwise the box is split by
the largest floor((b_i - a_i)^5 / i^7). Eigenvalues from numpy only propose disk centres.
The counts (terminal, inconsistent, corner, witness) are printed next to the printed table.

Rounding: none; integers and fractions only (the sine lower bound is an exact alternating sum).

Run from the folder `final`:  python3 -I -B code/appendix_b/thmB2_cover.py      (about a minute)
"""
import os
import sys
from collections import Counter
from fractions import Fraction as Fr
from math import isqrt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import numpy as np  # noqa: E402

from intervals import Report  # noqa: E402

R = Report()
D = 10 ** 10


def sin_low(x):
    """sum_{j=0..7} (-1)^j x^(2j+1)/(2j+1)!: a lower bound for sin x on 0 < x < pi/2 (exact)."""
    term = total = x
    for j in range(1, 8):
        term = -term * x * x / ((2 * j) * (2 * j + 1))
        total += term
    return total


def rouche(speeds, p, q, lag):
    """Exact: a root of prod(g_i - l) - prod g_i in |D l - p - iq| < 1 whose lag is below lag/D."""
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


def tighten(a, b, tot):
    n = len(a)
    for _ in range(2):
        for i in range(n - 1, 0, -1):
            a[i - 1] = max(a[i - 1], a[i])
        for i in range(n - 1):
            b[i + 1] = min(b[i + 1], b[i])
        for i in range(n):
            b[i] = min(b[i], -((-(tot + 10 - sum(a[i + 1:]))) // (i + 1)))
            a[i] = max(a[i], (tot - 10 - sum(b[:i])) // (n - i))
        if sum(a) > tot + 10 or sum(b) < tot - 10 or any(x > y for x, y in zip(a, b)):
            return False
    return True


PARAMS = {10: (20097380560, 4946063640, 9895800000), 11: (20107370750, 4945528077, 9998000000)}
PRINTED = {10: (3291, 79, 8, 3204), 11: (2912, 177, 11, 2724)}


def cover(n):
    rr, C, low = PARAMS[n]
    tot = rr + (n - 1) * D
    todo = [([low] * n, [tot + 10 - (n - 1) * low] * n)]
    st = Counter()
    splits = 0
    order = [3] + list(range(n, 3, -1))
    while todo:
        a, b = todo.pop()
        if not tighten(a, b, tot):
            st['inconsistent'] += 1
            continue
        if a[0] >= rr + 10 - D // 10000 and b[0] <= rr - 10 + D // 10000 and b[1] <= D + 15 * D // 100000:
            st['corner'] += 1
            continue
        hit = next((k for k in order if witness(a[:k], C)), None)
        if hit is not None:
            st['witness'] += 1
            st['cycle_%02d' % hit] += 1
            continue
        j = max(range(n), key=lambda i: (b[i] - a[i]) ** 5 // (i + 1) ** 7)
        mid = (a[j] + b[j]) // 2
        if not a[j] < mid < b[j]:
            raise ArithmeticError('cannot split')
        hi = b.copy(); hi[j] = mid
        lo = a.copy(); lo[j] = mid
        todo += [(a, hi), (lo, b)]
        splits += 1
    return splits + 1, st


R.note('corner test in units 1/D: a_1 >= centre + 10 - 1e6, b_1 <= centre - 10 + 1e6, b_2 <= D + 1.5e6; '
       'with |1e10 R_k - centre| < 10 this is |x_1 - R_k| <= 1e-4, x_2 <= 1.00015, i.e. (17)')
for n in (10, 11):
    leaves, st = cover(n)
    got = (leaves, st['inconsistent'], st['corner'], st['witness'])
    bylen = ' '.join('%d:%d' % (int(k[6:]), v) for k, v in sorted(st.items()) if k.startswith('cycle'))
    print('     n = %d: terminal %d, inconsistent %d, corner %d, witness %d   (printed %s); witnesses by cycle length %s'
          % ((n,) + got + (PRINTED[n], bylen)))
    R.ok(leaves == st['inconsistent'] + st['corner'] + st['witness'], 'n = %d: the cover closes, every terminal box decided exactly' % n)
    R.ok(got == PRINTED[n], 'n = %d: counts %s equal the printed %s' % (n, got, PRINTED[n]))

R.finish()
