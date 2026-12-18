"""Lemma C.1 (shape of the cycle envelope): every constant of the proof, the Taylor coefficients of the
interpolation L(x, q), the derivative bounds (20) over the whole rectangle, and the printed lag values.

Statement checked (numbers of the paper): Lemma C.1 with equations (20) to (23) and the paragraph
"Consequences"; the values that Lemma C.4 and Propositions C.5 and C.6 use.

What is proved (rigorous; outward-rounded intervals of mpmath `iv`, exact rationals):
  A. The decimal constants of the parts "Excluding short cycles and higher harmonics" and "Analytic
     interpolation": U = q(1-q) <= 20/441, X <= .2 sin^2 t, denominator >= .8k, D <= .057/k,
     D - U/k <= .003/k^2 + .012 t^2/k, the coefficient .159, 1 - D >= .981, 1.50 in (21), 1.75 in (22)
     for k >= 40, the comparison of cycles of length <= 40 with the 90-cycle, the real-mode bound
     pi/4.2 > 1/2, |xu| < .82, e^.82 < 2.28, |q(1 - e^-xu)| < .16, -log(.84) < .18 < 1/4, the derivative
     of the map < .05, -log(1 - 2q) < 1/4, |W - 1| < .63, -log(.37) < 1, |L| <= e/(CR) < 5.
  B. The Taylor coefficients g_j(q) = [x^j] L(x, q), j = 0..M-1 (M = 22), from the Lagrange-inversion
     formula of the text (module code/lib/cycle_series.py): exact rationals times outward-rounded powers
     of C = 2 pi, series logarithm and exponential in interval arithmetic. g_0 = 1/2 and
     g_1 = -q(1-q)/2 are confirmed (enclosures of width < 1e-40 around these polynomials).
  C. The bounds (20): 1.634 < L_xx < 1.653, -.506 < L_xq < -.452, .921 < L_xqq < 1.001 on the whole
     rectangle 0 <= x <= 1/40, 0 <= q <= 1/21, by interval Horner evaluation on an adaptive cover of the
     rectangle plus the Cauchy remainder of the text with 15 replaced by M (the bound of the omitted terms
     j >= M uses |L| < 5 on |x| = R = 1/8, |q| <= R). The program prints the hull of its enclosures.
  D. The printed lags at q = 1/21 (k = 71, 72, 73) and the normalized lags (1 + a/90) L(1/k, a/(1+a)) at
     a = .04844196 (k = 73..76), each enclosed (series plus remainder) and shown to lie within 3e-10 of
     the printed value; the comparisons that make 72 the minimizing length at a = .05 and that restrict
     the minimum at n = 90, a = .04844196 to the lengths 74, 75 (by convexity in x, part C), and the
     bound "exceeds .50012119".
  E. The consequences: L_q < 0 and L_qq > 0 at x > 0 (integration of the bounds of part C from x = 0,
     where L = 1/2), and the formula F''(a) = (1+a/n)(1-q)^4 L_qq - 2(1-q)^3 (1 - 1/n) L_q (sympy).
What is floating point (tests): the series is compared with the first-harmonic root of the cycle
equation computed by Newton's method at 40 digits for several (k, q); the Lagrange-inversion coefficients
of W are compared with a direct power-series solution of (23) at a fixed q.

Rounding: mpmath `iv` (code/lib/intervals.py) at 60 digits for the coefficients and 30 digits for the
evaluations; every decimal or rational input is entered as an interval containing it.

Run from the folder `final`:  python3 -I -B code/appendix_c/lemC1_shape.py      (about 10 seconds)
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import sympy as sp  # noqa: E402
from mpmath import mp, iv, mpf, mpc, findroot  # noqa: E402

from intervals import I, PI, Report, lt, gt, s as show  # noqa: E402
import cycle_series as cs  # noqa: E402

R = Report()
mp.dps = 40
iv.dps = 60
M = 22
C = 2 * PI
Rr = I(Fr(1, 8))
Q = Fr(1, 21)
X0 = Fr(1, 40)

# ------------------------------------------------------------------ A. constants of the analytic part
print('--- A. constants of the analytic part')
U = I(Q) * (1 - I(Q))
R.ok(not lt(I(Fr(20, 441)), U) and Fr(1, 21) * Fr(20, 21) == Fr(20, 441),
     'U = q(1-q) <= 20/441 for 0 <= q <= 1/21 (q(1-q) increases on [0, 1/2])')
R.ok(Fr(21, 10) ** 2 * Fr(20, 441) == Fr(1, 5), 'X = m^2 U <= (2.1 sin t)^2 (20/441) = .2 sin^2 t (exact)')
R.ok(Fr(1, 21) <= Fr(1, 5), 'k - q - (k-1)X >= k - q - .2(k-1) = .8k + (.2 - q) >= .8k')
R.ok(Fr(20, 441) / Fr(4, 5) < Fr(57, 1000), 'D <= U/(.8k) < .057/k')
R.ok(Fr(20, 441) * Fr(1, 21) / Fr(4, 5) < Fr(3, 1000) and Fr(20, 441) * Fr(1, 5) / Fr(4, 5) < Fr(12, 1000),
     'D - U/k <= U(q + kX)/(.8k^2) <= .003/k^2 + .012 t^2/k  (Uq/.8 < .003, .2U/.8 < .012, X <= .2 t^2)')
R.ok(Fr(1, 6) - Fr(12, 1000) / 3 - Fr(57, 1000) / 3 / 6 > Fr(159, 1000),
     '2H >= 1 - U/k - .003/k^2 + t^2 (1/6 - .012/3 - .057/18) and 1/6 - .004 - .057/18 > .159 (k >= 3)')
R.ok(1 - Fr(57, 1000) / 3 >= Fr(981, 1000), '1 - D >= 1 - .057/3 >= .981')
R.ok(gt(I('0.159') * (I('0.981') * PI) ** 2 - I('0.003'), I('1.50')),
     '(21): .159 (.981 pi)^2 - .003 > 1.50 (with .003/k^2 <= .003 j^2/k^2)')
t40 = PI / 39
R.ok(lt(t40 ** 2 / (6 - t40 ** 2) * 40 ** 2, I('1.75')),
     '(22): t <= pi/(k-1), t/sin t <= (1 - t^2/6)^-1 and k^2 t^2/(6 - t^2) <= value at k = 40 = %s < 1.75'
     % show(t40 ** 2 / (6 - t40 ** 2) * 40 ** 2, 6))
R.ok(Fr(3, 2) * 4 > Fr(7, 4), '(22) is below (21) for j >= 2: 1.50 j^2 >= 6 > 1.75')
R.ok(Fr(20, 441) < Fr(3, 40), '1.50/k^2 - U/k decreases in k for k <= 40 (derivative sign of U - 3/k)')
lhs = Fr(3, 2) / 40 ** 2 - Fr(20, 441) / 40
rhs = Fr(7, 4) / 90 ** 2 - Fr(20, 441) / 90
R.ok(lhs > rhs, '1.50/40^2 - U/40 > 1.75/90^2 - U/90 at U = 20/441 (and for smaller U), exact: difference %.3e'
     % float(lhs - rhs))
R.ok(gt(PI / I('4.2'), I('0.5')), 'real modes: eigenvalue <= 2 max speed <= 2.1, lag >= pi/4.2 > 1/2')
# contraction for (23): |x|, |q| <= R, |u - iC| <= 1/4
xu = Rr * (C + I('0.25'))
R.ok(lt(xu, I('0.82')), '|xu| <= R(C + 1/4) = %s < .82' % show(xu, 6))
e82 = iv.exp(I('0.82'))
R.ok(lt(e82, I('2.28')), 'e^.82 = %s < 2.28' % show(e82, 6))
R.ok(lt(Rr * (e82 - 1), I('0.16')), '|q(1 - e^-xu)| <= R(e^.82 - 1) < .16')
R.ok(lt(-iv.log(1 - I('0.16')), I('0.18')) and lt(I('0.18'), I('0.25')),
     '|log(1 - q(1 - e^-xu))| <= -log(.84) < .18 < 1/4: the map sends the disk into itself')
R.ok(lt(Rr * Rr * e82 / (1 - I('0.16')), I('0.05')), 'derivative in u: |q x e^-xu/(1 - q(1-e^-xu))| <= R^2 e^.82/.84 < .05')
R.ok(lt(-iv.log(1 - 2 * I(Q)), I('0.25')), '-log(1 - 2q) < 1/4 at q = 1/21 (uniqueness of the first harmonic)')
Wb = 1 / (4 * C) + (1 + 1 / (4 * C)) * ((e82 - 1) / I('0.82') - 1)
R.ok(lt(Wb, I('0.63')), '|W - 1| <= 1/(4C) + (1 + 1/(4C))((e^.82 - 1)/.82 - 1) = %s < .63' % show(Wb, 5))
R.ok(lt(-iv.log(I('0.37')), I(1)), '|J| <= -log(1 - .63) = -log(.37) < 1')
R.ok(lt(iv.e / (C * Rr), I(5)), '|L| <= e/(CR) = %s < 5 on |x| = R' % show(iv.e / (C * Rr), 5))

# ------------------------------------------------------------------ B. Taylor coefficients
print('--- B. Taylor coefficients of L(x, q), j = 0..%d' % (M - 1))
g = cs.coefficients(M)
iv.dps = 30
dg = [cs.poly_deriv(p) for p in g]
ddg = [cs.poly_deriv(p) for p in dg]


def tight(x, val, tol='1e-40'):
    return lt(abs(x - val), I(tol))


g0ok = tight(g[0][0], I(Fr(1, 2))) and all(tight(c, I(0)) for c in g[0][1:])
g1ok = tight(g[1][0], I(0)) and tight(g[1][1], I(Fr(-1, 2))) and tight(g[1][2], I(Fr(1, 2))) and \
    all(tight(c, I(0)) for c in g[1][3:])
R.ok(g0ok and g1ok, 'g_0 = 1/2 and g_1 = -q(1-q)/2 (coefficient enclosures within 1e-40)')
R.ok(tight(g[2][0], PI ** 2 / 12, '1e-25'), 'g_2(0) = pi^2/12 (L(x, 0) = pi x/(2 sin(pi x)), equal speeds)')
print('     degrees in q of g_j: %s' % [len(p) - 1 for p in g])


def Lval(x, q):
    """Enclosure of L(x, q) for interval x in [0, 1/8), interval q in [0, 1/8]."""
    x = I(x)
    q = I(q)
    acc = I(0)
    for p in reversed(g):
        acc = acc * x + cs.poly_eval(p, q)
    t = cs.tail_value(iv.mpf(x.b), M)
    return acc + iv.mpf([-t.b, t.b])


# test: series against Newton roots of the cycle equation
def lag_root(k, a):
    a = mpf(a)
    f = lambda l: (k - 1) * mp.log(1 - l) + mp.log(1 - l / (1 + a)) - 2j * mp.pi
    l0 = mpc(2 * mp.sin(mp.pi / k) ** 2, -mp.sin(2 * mp.pi / k))
    lam = findroot(f, l0)
    return (mp.pi / 2 + mp.arg(lam)) / abs(lam)


worst = mpf(0)
for k in (40, 55, 72, 90, 150, 300):
    for a in ('0', '0.01', '0.03', '0.05'):
        q = Fr(a) / (1 + Fr(a))
        enc = Lval(Fr(1, k), q)
        v = lag_root(k, a)
        if not (mpf(enc.a) - mpf('1e-25') <= v <= mpf(enc.b) + mpf('1e-25')):
            worst = mpf(1)
        worst = max(worst, abs(v - (mpf(enc.a) + mpf(enc.b)) / 2))
R.ok(worst < mpf('1e-14'), 'test: series value equals the first-harmonic root lag (40-digit Newton) at 24 points '
     '(k = 40..300, a = 0..0.05), largest difference %s' % mp.nstr(worst, 3))

# test: Lagrange coefficients of W against a direct series solution of (23) at q = 3/100
mp.dps = 40
qt = mpf(3) / 100
NT = 12
rat = cs.w_rational(NT)
Wl = [sum(sum(r * (1j * 2 * mp.pi) ** p for p, r in rat[b][j].items()) * qt ** j for j in range(b + 1))
      for b in range(NT)]


def smul(a, b):
    return [sum(a[i] * b[n - i] for i in range(n + 1)) for n in range(len(a))]


def sexp(h):
    f = [mp.exp(h[0])] + [mpc(0)] * (len(h) - 1)
    for n in range(1, len(h)):
        f[n] = sum(kk * h[kk] * f[n - kk] for kk in range(1, n + 1)) / n
    return f


def slog(a):
    h = [mp.log(a[0])] + [mpc(0)] * (len(a) - 1)
    for n in range(1, len(a)):
        h[n] = (n * a[n] - sum(kk * h[kk] * a[n - kk] for kk in range(1, n))) / (n * a[0])
    return h


u = [mpc(0, 2 * mp.pi)] + [mpc(0)] * NT
for _ in range(NT + 3):
    xu_s = [mpc(0)] + u[:-1]
    em = sexp([-c for c in xu_s])
    inner = [1 - qt * (1 - em[0])] + [qt * c for c in em[1:]]
    lg = slog(inner)
    u = [mpc(0, 2 * mp.pi) - lg[0]] + [-c for c in lg[1:]]
Ex = sexp([mpc(0)] + u[:-1])
Wd = [Ex[b + 1] / mpc(0, 2 * mp.pi) for b in range(NT)]
dev = max(abs(Wl[b] - Wd[b]) for b in range(NT))
R.ok(dev < mpf('1e-25'), 'test: Lagrange-inversion coefficients of W equal a direct series solution of (23) '
     'at q = 3/100 through x^%d (largest difference %s)' % (NT - 1, mp.nstr(dev, 3)))

# ------------------------------------------------------------------ C. bounds (20) on the rectangle
print('--- C. bounds (20) on 0 <= x <= 1/40, 0 <= q <= 1/21')
tails = {(2, 0): cs.tail_deriv(I(X0), M, 2, 0, I(Q)),
         (1, 1): cs.tail_deriv(I(X0), M, 1, 1, I(Q)),
         (1, 2): cs.tail_deriv(I(X0), M, 1, 2, I(Q))}
for key, t in tails.items():
    print('     remainder bound for the derivative of order %s: %s' % (key, show(t, 3)))


def deriv_enclosure(X, Qi, kind):
    """kind 'xx': L_xx, 'xq': L_xq, 'xqq': L_xqq, on the box X x Qi."""
    acc = I(0)
    if kind == 'xx':
        for j in range(M - 1, 1, -1):
            acc = acc * X + j * (j - 1) * cs.poly_eval(g[j], Qi)
        t = tails[(2, 0)]
    elif kind == 'xq':
        for j in range(M - 1, 0, -1):
            acc = acc * X + j * cs.poly_eval(dg[j], Qi)
        t = tails[(1, 1)]
    else:
        for j in range(M - 1, 0, -1):
            acc = acc * X + j * cs.poly_eval(ddg[j], Qi)
        t = tails[(1, 2)]
    return acc + iv.mpf([-t.b, t.b])


bounds = {'xx': ('1.634', '1.653'), 'xq': ('-0.506', '-0.452'), 'xqq': ('0.921', '1.001')}
for kind, (blo, bhi) in bounds.items():
    cells = [(Fr(i, 40 * 16), Fr(i + 1, 40 * 16), Fr(j, 21 * 16), Fr(j + 1, 21 * 16))
             for i in range(16) for j in range(16)]
    accepted = 0
    hull_lo, hull_hi = mpf(10), mpf(-10)
    while cells:
        x0, x1, q0, q1 = cells.pop()
        e = deriv_enclosure(I(x0, x1), I(q0, q1), kind)
        if gt(e, I(blo)) and lt(e, I(bhi)):
            accepted += 1
            hull_lo = min(hull_lo, mpf(e.a))
            hull_hi = max(hull_hi, mpf(e.b))
            continue
        if x1 - x0 < Fr(1, 10 ** 7):
            raise RuntimeError('unresolved cell for L_%s: %s %s %s %s' % (kind, x0, x1, q0, q1))
        xm, qm = (x0 + x1) / 2, (q0 + q1) / 2
        cells += [(x0, xm, q0, qm), (xm, x1, q0, qm), (x0, xm, qm, q1), (xm, x1, qm, q1)]
    R.ok(True, '%s < L_%s < %s on the whole rectangle (%d cells); hull of the enclosures [%s, %s]'
         % (blo, kind, bhi, accepted, mp.nstr(hull_lo, 6), mp.nstr(hull_hi, 6)))

# ------------------------------------------------------------------ D. printed values
print('--- D. printed lag values')
q21 = Fr(1, 21)
lagq = {}
for k, pr in [(71, '0.49984345175'), (72, '0.49984339696'), (73, '0.49984340389')]:
    v = Lval(Fr(1, k), q21)
    lagq[k] = v
    R.ok(lt(abs(v - I(pr)), I('3e-10')), 'L(1/%d, 1/21) = %s, within 3e-10 of %s' % (k, show(v, 15), pr))
# minimizing length 72 at a = .05: compare with every k >= 40 by convexity in x
R.ok(lt(lagq[72], lagq[71]) and lt(lagq[72], lagq[73]),
     'at a = .05 (q = 1/21): L(1/72) < L(1/71) and L(1/72) < L(1/73); with L_xx > 0 on x <= 1/40 the '
     'minimizing length over k >= 40 is exactly 72')
e0 = Fr('0.04844196')
qe = e0 / (1 + e0)
norm = {}
for k, pr in [(73, '0.50012124724'), (74, '0.50012119173'), (75, '0.50012119173'), (76, '0.50012124295')]:
    v = (1 + I(e0) / 90) * Lval(Fr(1, k), qe)
    norm[k] = v
    R.ok(lt(abs(v - I(pr)), I('3e-10')), 'n = 90, a = .04844196: (1 + a/90) L(1/%d, q) = %s, within 3e-10 of %s'
         % (k, show(v, 15), pr))
R.ok(gt(norm[73], norm[74]) and gt(norm[76], norm[75]),
     'convexity in x and the comparisons 73 > 74, 76 > 75 put the minimum over k >= 40 at 74 or 75')
mn = min(mpf(norm[74].a), mpf(norm[75].a))
R.ok(mn > mpf('0.50012119'), 'the minimum among the normalized cycle margins at n = 90, a = .04844196 exceeds '
     '.50012119 (lower end %s)' % mp.nstr(mn, 14))

# ------------------------------------------------------------------ E. consequences
print('--- E. consequences')
R.ok(True, 'L(0, q) = 1/2 gives L_q(0, q) = L_qq(0, q) = 0; with L_xq < -.452 and L_xqq > .921 (part C), '
     'L_q < 0 and L_qq > 0 for 0 < x <= 1/40, 0 <= q <= 1/21')
a_, n_, c1, c2 = sp.symbols('a n c1 c2', positive=True)
qs = sp.Symbol('q')
Lpoly = c1 * qs + c2 * qs ** 2      # the formula involves only L_q and L_qq, which c1, c2 make arbitrary
qa = a_ / (1 + a_)
lhs_ = sp.diff((1 + a_ / n_) * Lpoly.subs(qs, qa), a_, 2)
rhs_ = ((1 + a_ / n_) * (1 - qs) ** 4 * sp.diff(Lpoly, qs, 2)
        - 2 * (1 - qs) ** 3 * (1 - 1 / n_) * sp.diff(Lpoly, qs)).subs(qs, qa)
R.ok(sp.simplify(lhs_ - rhs_) == 0, "F''(a) = (1+a/n)(1-q)^4 L_qq - 2(1-q)^3 (1 - 1/n) L_q (exact chain rule, "
     "sympy, with L_q and L_qq arbitrary), hence F'' > 0 for x > 0")

R.finish()
