"""Proposition A.2 (upper bound H_0 for 4 <= n <= 9 goods): constants, the step near the candidate, and
the finite rational cover with the exact integer Rouche disk test.

Statement checked (numbers of the paper): Proposition A.2. Here r_0 = c of Theorem A.1 (the ratio of the
three-good optimum; Theorem 7.1, row 3-9) and H_0 = pi/(2(r_0 + 1)) = H of Theorem A.1.

What is proved here (rigorous):
  1. Constants, from the certified enclosure of c (module split_constants): H/D = 2.2480973748 < r_0 <
     2.249, C/D = .4836050602 < H_0, r_0 - 1 < 1.249 (so the test 1249(B - a_1) <= 10B gives u <= .01),
     and the cover's witness speeds g_i = [D + floor((H - D) a_i / B)]/D are at most x_i.
  2. Near the candidate (0 < u = r_0 - x_1 <= .01): the exact identities s^2 = 4P - T^2 = 4bd - (a-b-d)^2,
     the three-cycle polynomial, the derivative formula dF/dx_i = (1 - K(T - x_i))/(s sqrt P) (sympy,
     symbolic); 4.238 < T < 4.249 (T lies in [r_0 + 2 - u, r_0 + 2]); and on interval boxes covering the
     whole region {a = r_0 - u, b = 1 + beta, d = 1 + gamma: 0 <= u <= .01, 0 <= gamma <= beta,
     beta + gamma <= u}: 5.476 < P < 5.54, 1.98 < s <= 2.01, theta < 1.14, .37 < K < .60, K(T - b) > 1,
     K[4(T - a) - (T - b)] < 3; the text's arctan bound theta <= pi/2 - (y - y^3/3) < 1.14 at
     y = 1.98/4.249 and .60(8.04 - 3.238) < 3 (exact rationals with an interval for pi);
     x_2 + x_3 - 2 >= 2u/(n - 1) >= u/4 for n <= 9.
  3. The cover of the text for n = 4..9, own implementation: boxes in units 1/B, outward tightening twice,
     the candidate test, prefix tests of lengths 3..n at the speeds g_i, splitting by the largest
     floor((b_i - a_i)^5 / i^7). Each strict witness is decided by the integer Rouche test of the text
     (expansion of prod (D g_i - p - iq - z) - prod D g_i in Gaussian integers, dominance of the linear
     coefficient, m = isqrt((p-1)^2 + (q-1)^2), 0 < r = mC/D^2 < 1.5707, and (p + 1) < m times the
     alternating sine sum through degree 15, in exact fractions). A floating-point eigenvalue (numpy) only
     proposes p and q. The counts are printed next to the printed table.
What is floating point: the eigenvalue proposals (they cannot make a wrong box pass) and one test of the
derivative formula by finite differences.

Rounding: intervals are mpmath `iv` at 50 digits via code/lib/intervals.py (outward rounding; outward
atan). The cover uses Python integers and fractions only.

Run from the folder `final`:  python3 -I -B code/appendix_a/propA2_boxes.py      (about 20 seconds)
"""
import os
import sys
from collections import Counter
from fractions import Fraction as Fr
from math import isqrt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, PI, Report, atan, lt, gt, s as show  # noqa: E402
from split_constants import enclose_c  # noqa: E402

R = Report()
iv.dps = 50
mp.dps = 50

B = D = 10 ** 10
HH = 22480973748
CC = 4836050602

# ------------------------------------------------------------------ 1. constants
print('1. Constants')
Cn = enclose_c()
r0, H0 = Cn['c'], Cn['H']
R.ok(lt(I(Fr(HH, D)), r0) and lt(r0, I('2.249')), 'H/D = 2.2480973748 < r_0 < 2.249 (r_0 = c in %s)' % show(r0, 20))
R.ok(lt(I(Fr(CC, D)), H0), 'C/D = .4836050602 < H_0 = pi/(2(1 + r_0)) in %s' % show(H0, 20))
R.ok(lt(r0 - 1, I('1.249')), 'r_0 - 1 < 1.249: if 1249(B - a_1) <= 10B then u = (r_0 - 1)(1 - t_1) <= .01')
R.ok(lt(I(Fr(HH - D, D)), r0 - 1),
     'g_i = [D + floor((H - D) a_i/B)]/D <= 1 + (r_0 - 1) a_i/B <= x_i since (H - D)/D < r_0 - 1')

# ------------------------------------------------------------------ 2. near the candidate
print('2. Near the candidate')
a_, b_, d_, l_ = sp.symbols('a b d lambda', positive=True)
T_ = a_ + b_ + d_
P_ = a_ * b_ + a_ * d_ + b_ * d_
R.ok(sp.expand(4 * P_ - T_ ** 2 - (4 * b_ * d_ - (a_ - b_ - d_) ** 2)) == 0, 's^2 = 4P - T^2 = 4bd - (a - b - d)^2 (exact)')
R.ok(sp.expand((a_ - l_) * (b_ - l_) * (d_ - l_) - a_ * b_ * d_ + l_ * (l_ ** 2 - T_ * l_ + P_)) == 0,
     'three-cycle: (a-l)(b-l)(d-l) - abd = -l(l^2 - T l + P); modes (T +- i s)/2, |l| = sqrt P, lag F = theta/sqrt P')
s_ = sp.sqrt(4 * P_ - T_ ** 2)
th_ = sp.atan(T_ / s_)
F_ = th_ / sp.sqrt(P_)
K_ = (T_ + th_ * s_) / (2 * P_)
okd = True
for v in (a_, b_, d_):
    xv = v
    expr = sp.diff(F_, v) - (1 - K_ * (T_ - xv)) / (s_ * sp.sqrt(P_))
    # exact check at rational points (the expression is an algebraic function plus atan terms)
    for pt in ((Fr(224, 100), Fr(1), Fr(1)), (Fr(223, 100), Fr(1003, 1000), Fr(1002, 1000)),
               (Fr(2, 1), Fr(11, 10), Fr(1))):
        sub = {a_: sp.Rational(pt[0].numerator, pt[0].denominator), b_: sp.Rational(pt[1].numerator, pt[1].denominator),
               d_: sp.Rational(pt[2].numerator, pt[2].denominator)}
        okd &= abs(sp.N(expr.subs(sub), 60)) < 1e-50
    okd &= sp.simplify(sp.diff(F_, v) - (1 - K_ * (T_ - xv)) / (s_ * sp.sqrt(P_))) == 0
R.ok(okd, "dF/dx_i = (1 - K(T - x_i))/(s sqrt P), K = (T + theta s)/(2P) (sympy simplification to 0, and 60-digit values)")
Tlo, Thi = r0 + 2 - I('0.01'), r0 + 2
R.ok(gt(Tlo, I('4.238')) and lt(Thi, I('4.249')), '4.238 < T < 4.249: T = r_0 + 2 - u + beta + gamma lies in [r_0 + 2 - u, r_0 + 2]')
y = Fr(198, 100) / Fr(4249, 1000)
R.ok(lt(PI / 2 - I(y - y ** 3 / 3), I('1.14')), 'theta = pi/2 - atan(s/T) <= pi/2 - (y - y^3/3) < 1.14 at y = 1.98/4.249')
R.ok(Fr(60, 100) * (Fr(804, 100) - Fr(3238, 1000)) < 3, '.60(8.04 - 3.238) = %s < 3' % float(Fr(60, 100) * (Fr(804, 100) - Fr(3238, 1000))))
okn = all(Fr(2, n - 1) >= Fr(1, 4) for n in range(4, 10))
R.ok(okn, 'x_2 + x_3 - 2 >= 2u/(n - 1) >= u/4 for 4 <= n <= 9 (the u excess sits on n - 1 ordered goods)')

NU, NB = 40, 16
ranges = {k: [None, None] for k in ('P', 's', 'th', 'K', 'KTb', 'K4')}
good = True
nbox = 0
for i in range(NU):
    ul, uh = Fr(i, 100 * NU), Fr(i + 1, 100 * NU)
    U = I(ul, uh)
    for jb in range(NB):
        for jg in range(NB):
            bl, bh = uh * jb / NB, uh * (jb + 1) / NB
            gl, gh = uh * jg / NB, uh * (jg + 1) / NB
            if gl > bh or bl + gl > uh:      # no point with gamma <= beta, beta + gamma <= u in this box
                continue
            be, ga = I(bl, bh), I(gl, min(gh, bh))
            A, Bb, Dd = r0 - U, 1 + be, 1 + ga
            T = A + Bb + Dd
            P = A * Bb + A * Dd + Bb * Dd
            s = iv.sqrt(4 * Bb * Dd - (A - Bb - Dd) ** 2)
            th = atan(T / s)
            K = (T + th * s) / (2 * P)
            vals = dict(P=P, s=s, th=th, K=K, KTb=K * (A + Dd), K4=K * (4 * (Bb + Dd) - (A + Dd)))
            for key, v in vals.items():
                lo_, hi_ = mpf(v.a), mpf(v.b)
                ranges[key][0] = lo_ if ranges[key][0] is None else min(ranges[key][0], lo_)
                ranges[key][1] = hi_ if ranges[key][1] is None else max(ranges[key][1], hi_)
            nbox += 1
rg = {k: (mp.nstr(v[0], 6), mp.nstr(v[1], 6)) for k, v in ranges.items()}
R.ok(ranges['P'][0] > mpf('5.476') and ranges['P'][1] < mpf('5.54'), '5.476 < P < 5.54 (boxes give %s)' % (rg['P'],))
R.ok(ranges['s'][0] > mpf('1.98') and ranges['s'][1] <= mpf('2.01'), '1.98 < s <= 2.01 (boxes give %s)' % (rg['s'],))
R.ok(ranges['th'][1] < mpf('1.14'), 'theta < 1.14 (boxes give %s)' % (rg['th'],))
R.ok(ranges['K'][0] > mpf('0.37') and ranges['K'][1] < mpf('0.60'), '.37 < K < .60 (boxes give %s)' % (rg['K'],))
R.ok(ranges['KTb'][0] > 1, 'K(T - b) = K(a + d) > 1 (boxes give %s)' % (rg['KTb'],))
R.ok(ranges['K4'][1] < 3, 'K[4(T - a) - (T - b)] = K[4(b + d) - (a + d)] < 3 (boxes give %s); %d boxes' % (rg['K4'], nbox))
R.note('hence along the segment dF <= u{K(T - a) - 1 + [1 - K(T - b)]/4}/(s sqrt P) < 0: the three-cycle gives a strict bound')

# test of the derivative formula by finite differences
rng = np.random.default_rng(1)
err = 0.0
for rep in range(200):
    x = np.array([2.2, 1.0, 1.0]) + rng.random(3) * .05
    def F(v):
        T = v.sum(); P = v[0] * v[1] + v[0] * v[2] + v[1] * v[2]
        return np.arctan(T / np.sqrt(4 * P - T * T)) / np.sqrt(P)
    T = x.sum(); P = x[0] * x[1] + x[0] * x[2] + x[1] * x[2]; s = np.sqrt(4 * P - T * T)
    K = (T + np.arctan(T / s) * s) / (2 * P)
    for i in range(3):
        e = np.zeros(3); e[i] = 1e-6
        err = max(err, abs((F(x + e) - F(x - e)) / 2e-6 - (1 - K * (T - x[i])) / (s * np.sqrt(P))))
R.ok(err < 1e-7, 'test (floating point): derivative formula by central differences (max error %.1e)' % err)

# ------------------------------------------------------------------ 3. the rational cover
print('3. The finite rational cover, n = 4..9')


def sin_low(x):
    """sum_{j=0..7} (-1)^j x^(2j+1)/(2j+1)!: a lower bound for sin x on 0 < x < pi/2 (exact)."""
    term = total = x
    for j in range(1, 8):
        term = -term * x * x / ((2 * j) * (2 * j + 1))
        total += term
    return total


def rouche(speeds, p, q, lag, Dd=D):
    """Exact test: a root of prod(g_i - l) - prod g_i in the disk |D l - p - iq| < 1 with lag < lag/D."""
    if p <= 1 or q <= 1:
        return False
    m = isqrt((p - 1) ** 2 + (q - 1) ** 2)
    r = Fr(m * lag, Dd * Dd)
    if not (0 < r < Fr(15707, 10000)):
        return False
    if not Fr(p + 1) < m * sin_low(r):
        return False
    poly = [(1, 0)]            # Gaussian-integer coefficients, ascending powers of z
    prod = 1
    for g in speeds:
        prod *= g
        c0r, c0i = g - p, -q   # factor (g - p - iq) - z
        new = [(0, 0)] * (len(poly) + 1)
        for j, (xr, xi) in enumerate(poly):
            nr, ni = new[j]
            new[j] = (nr + xr * c0r - xi * c0i, ni + xr * c0i + xi * c0r)
            mr, mi = new[j + 1]
            new[j + 1] = (mr - xr, mi - xi)
        poly = new
    poly[0] = (poly[0][0] - prod, poly[0][1])
    a1 = max(abs(poly[1][0]), abs(poly[1][1]))
    rest = sum(abs(xr) + abs(xi) for j, (xr, xi) in enumerate(poly) if j != 1)
    return a1 > rest


def witness(speeds, lag):
    g = np.array(speeds, dtype=float) / D
    k = len(g)
    M = np.diag(g) @ (np.eye(k) - np.roll(np.eye(k), 1, axis=1))
    for lam in np.linalg.eigvals(M):
        if lam.imag > 0 and rouche(speeds, int(round(D * lam.real)), int(round(D * lam.imag)), lag):
            return True
    return False


def tighten(a, b, n):
    for _ in range(2):
        for i in range(n - 1, 0, -1):
            a[i - 1] = max(a[i - 1], a[i])
        for i in range(n - 1):
            b[i + 1] = min(b[i + 1], b[i])
        for i in range(n):           # 0-based i is index i + 1 of the text
            b[i] = min(b[i], -((-(B - sum(a[i + 1:]))) // (i + 1)))
            a[i] = max(a[i], (B - sum(b[:i])) // (n - i))
        if sum(a) > B or sum(b) < B or any(x > y for x, y in zip(a, b)):
            return False
    return True


def cover(n):
    todo = [([0] * n, [B] * n)]
    st = Counter()
    splits = 0
    while todo:
        a, b = todo.pop()
        if not tighten(a, b, n):
            st['inconsistent'] += 1
            continue
        if 1249 * (B - a[0]) <= 10 * B:
            st['candidate'] += 1
            continue
        low = [D + (HH - D) * x // B for x in a]
        hit = next((k for k in range(3, n + 1) if witness(low[:k], CC)), None)
        if hit is not None:
            st['witness'] += 1
            st['cycle_%d' % hit] += 1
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


printed = {4: (31, 5, 1, 25), 5: (67, 9, 2, 56), 6: (91, 9, 1, 81),
           7: (119, 9, 2, 108), 8: (174, 9, 2, 163), 9: (334, 9, 2, 323)}
print('     n   terminal  inconsistent  candidate  witness   | printed            | witnesses by cycle length')
for n in range(4, 10):
    leaves, st = cover(n)
    got = (leaves, st['inconsistent'], st['candidate'], st['witness'])
    bylen = ' '.join('%s:%d' % (k[6:], v) for k, v in sorted(st.items(), key=lambda kv: kv[0]) if k.startswith('cycle'))
    print('     %d   %8d  %12d  %9d  %7d   | %-18s | %s' % ((n,) + got + (str(printed[n]), bylen)))
    R.ok(leaves == st['inconsistent'] + st['candidate'] + st['witness'],
         'n = %d: the cover closes, every terminal box decided by an exact test' % n)
    R.ok(got == printed[n], 'n = %d: counts %s equal the printed %s' % (n, got, printed[n]))

R.finish()
