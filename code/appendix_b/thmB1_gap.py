"""Theorem B.1 at r = 2.007: the radius H_k is strictly smaller than the minimum over all full-spending
subset cycles; size of the gap.

Statement checked (numbers of the paper): Theorem B.1, "At r = 2.007 the radius is strictly smaller than
the minimum over all full-spending subset cycles", with speeds (r, 1, ..., 1).

Why the strictness itself needs no computation: for fixed n there are finitely many full-spending subset
cycles. A cycle of unit-speed goods has |1 - lambda| = 1 and lag (alpha/2)/(2 sin(alpha/2)) >= 1/2 > H_k.
A pure cycle of length L through the fast good has first-return law p_{L-1} = 1, p_0 = 0; by the
equality analysis in the proof of Theorem B.1 (every mode has lag >= H_k for r <= R_k, with equality
only for r = R_k and p_2 = 1, or for p_k = a_k/r on {0, k}) no such cycle attains H_k at r = 2.007,
because 2.007 differs from a_k and R_k. So each of the finitely many cycles has lag > H_k, and the
minimum over them exceeds H_k for every n. The numbers below show how small the gap is.

What is proved here (rigorous, for n = 10 and n = 11, i.e. cycle lengths L <= 11): every root of
P_L(l) = (r - l)(1 - l)^(L - 1) - r, r = 2007/1000, is enclosed: the root 0 exactly; each other real root
by an exact sign change of P_L (Fraction) on an interval of width 2e-30; each nonreal root in the upper
half-plane by the integer Rouche disk test of Proposition A.2 with D = 10^40 (disk of radius 1/D;
dominance of the linear coefficient of prod(D g_i - p - iq - z) - prod D g_i, Gaussian integers). The
enclosures are disjoint and their number, with conjugates, equals the degree L, so every mode is
accounted for. The lag of a nonreal root is bounded below by interval arithmetic over the box
[(p-1)/D, (p+1)/D] x [(q-1)/D, (q+1)/D] (lag = atan(Re l/Im l)/|l|); a real root l > 0 has lag
(pi/2)/l. The minimum over L = 2..n is compared with the certified H_k (k = 9 for n = 10, k = 10 for
n = 11).
What is computed (floating point, double precision, not part of a proof): the minimum lag for every L up to 200,
which shows that L = 11 gives the smallest lag among L >= 11; so the gap for every n >= 11 is the value
at n = 11 (about 6.0e-8), and for n = 10 it is about 1.8e-7. In the rigorous part mpmath polyroots
(90 digits) only proposes centres.

Rounding: integers and fractions for the root enclosures; mpmath `iv` at 50 digits (outward; outward
atan) via code/lib/intervals.py for the lags.

Run from the folder `final`:  python3 -I -B code/appendix_b/thmB1_gap.py      (about 5 seconds)
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import numpy as np  # noqa: E402
from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, PI, Report, atan, lt, gt  # noqa: E402
from split_constants import enclose_split  # noqa: E402

R = Report()
iv.dps = 50
mp.dps = 90
D = 10 ** 40
RR = Fr(2007, 1000)


def poly_coeffs(L):
    """Ascending coefficients (Fractions) of P_L(l) = (r - l)(1 - l)^(L - 1) - r."""
    c = [Fr(1)]
    for _ in range(L - 1):
        c = [x - y for x, y in zip(c + [Fr(0)], [Fr(0)] + c)]
    out = [Fr(0)] * (L + 1)
    for i, x in enumerate(c):
        out[i] += RR * x
        out[i + 1] -= x
    out[0] -= RR
    return out


def peval(c, x):
    v = Fr(0)
    for a in reversed(c):
        v = v * x + a
    return v


def rouche_disk(speeds, p, q):
    """Exactly one root of prod(g_i - l) - prod g_i in |D l - (p + iq)| < 1 (speeds are D g_i, integers)."""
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
    a1 = max(abs(poly[1][0]), abs(poly[1][1]))
    return a1 > sum(abs(xr) + abs(xi) for j, (xr, xi) in enumerate(poly) if j != 1)


def certified_min_lag(L):
    """Lower bound (interval) for the smallest lag over all nonzero modes of the L-cycle; raises if the
    enclosures do not account for all L roots."""
    c = poly_coeffs(L)
    roots = mp.polyroots([mpf(x.numerator) / x.denominator for x in reversed(c)], maxsteps=400, extraprec=400)
    speeds = [int(RR * D)] + [D] * (L - 1)
    upper, reals, lags = [], [], []
    for z in roots:
        if abs(z) < mpf(10) ** -60:
            continue                              # the root 0 (P_L(0) = 0 exactly)
        if abs(mp.im(z)) < mpf(10) ** -60:
            x = Fr(int(mp.nint(mp.re(z) * 10 ** 45)), 10 ** 45)
            lo, hi = x - Fr(1, 10 ** 30), x + Fr(1, 10 ** 30)
            if not (lo > 0 and peval(c, lo) * peval(c, hi) < 0):
                raise ArithmeticError('real root not bracketed (L=%d)' % L)
            reals.append((lo, hi))
            lags.append(PI / 2 / I(hi))
            continue
        if mp.im(z) < 0:
            continue
        p, q = int(mp.nint(mp.re(z) * D)), int(mp.nint(mp.im(z) * D))
        if not (q > 1 and p > 1 and rouche_disk(speeds, p, q)):
            raise ArithmeticError('Rouche disk failed (L=%d)' % L)
        upper.append((p, q))
        re_ = I(Fr(p - 1, D), Fr(p + 1, D))
        im_ = I(Fr(q - 1, D), Fr(q + 1, D))
        lags.append(atan(re_ / im_) / iv.sqrt(re_ * re_ + im_ * im_))
    if peval(c, Fr(0)) != 0:
        raise ArithmeticError('0 is not a root')
    if 2 * len(upper) + len(reals) + 1 != L:
        raise ArithmeticError('root count (L=%d)' % L)
    for i in range(len(upper)):
        for j in range(i):
            if abs(upper[i][0] - upper[j][0]) <= 2 and abs(upper[i][1] - upper[j][1]) <= 2:
                raise ArithmeticError('disks overlap (L=%d)' % L)
    rs = sorted(reals)
    if any(rs[i][1] >= rs[i + 1][0] for i in range(len(rs) - 1)):
        raise ArithmeticError('real brackets overlap (L=%d)' % L)
    lo = min(mpf(x.a) for x in lags)
    hi = min(mpf(x.b) for x in lags)
    return iv.mpf([lo, hi]), len(upper), len(reals)


def float_min_lag(L):
    """Floating-point (numpy eigenvalues of the cycle matrix) smallest lag of the L-cycle: a computation, not a proof."""
    g = np.array([2.007] + [1.0] * (L - 1))
    best = np.inf
    for z in np.linalg.eigvals(np.diag(g) @ (np.eye(L) - np.roll(np.eye(L), 1, axis=1))):
        if abs(z) > 1e-9:
            best = min(best, (np.pi / 2 - abs(np.angle(z))) / abs(z))
    return best


K9, K10 = enclose_split(9), enclose_split(10)
R.ok(lt(K9['a'], I('2.007')) and lt(I('2.007'), K9['R']) and lt(K10['a'], I('2.007')) and lt(I('2.007'), K10['R']),
     'a_k < 2.007 < R_k for k = 9, 10 (so 2.007 is inside the range of Theorem B.1 and is neither endpoint)')
print('Certified minimum lag per cycle length L (r = 2.007, speeds (r, 1, ..., 1)):')
cert = {}
for L in range(2, 12):
    lag, nu, nr = certified_min_lag(L)
    cert[L] = lag
    print('     L = %2d: lag in [%s, %s]  (%d nonreal pairs, %d positive real roots, and 0)'
          % (L, mp.nstr(mpf(lag.a), 22), mp.nstr(mpf(lag.b), 22), nu, nr))
gaps = {}
for n, K in ((10, K9), (11, K10)):
    lo = min(mpf(cert[L].a) for L in range(2, n + 1))
    hi = min(mpf(cert[L].b) for L in range(2, n + 1))
    m = iv.mpf([lo, hi])
    gap = m - K['H']
    gaps[n] = gap
    R.ok(gt(m, K['H']), 'n = %d: min over full-spending cycles through the fast good (L <= %d) is in [%s, %s] > H_%d; '
         'gap in [%s, %s]' % (n, n, mp.nstr(lo, 15), mp.nstr(hi, 15), n - 1, mp.nstr(mpf(gap.a), 4), mp.nstr(mpf(gap.b), 4)))
    R.ok(lt(K['H'], I(1) / 2), 'n = %d: cycles of unit-speed goods have lag >= 1/2 > H_%d' % (n, n - 1))

print('Computed (floating point, double precision): minimum lag for L = 2..200')
vals = {L: float_min_lag(L) for L in range(2, 201)}
agree = max(abs(vals[L] - float(mpf(cert[L].a))) for L in range(2, 12))
Lmin = min(range(12, 201), key=lambda L: vals[L])
R.ok(agree < 1e-12 and all(vals[L] > float(mpf(cert[11].b)) + 1e-12 for L in range(12, 201)),
     'computed: the double-precision values agree with the certified ones for L <= 11 (max difference %.1e); every '
     'L in 12..200 has a larger minimum lag than L = 11 (smallest at L = %d: %.15f; at L = 200: %.15f); so for '
     'n >= 11 the gap equals the value at n = 11' % (agree, Lmin, vals[Lmin], vals[200]))
R.note('gaps over H_k: n = 10: %s; n >= 11: %s (slow time units)'
       % (mp.nstr(mpf(gaps[10].a), 3), mp.nstr(mpf(gaps[11].a), 3)))

R.finish()
