"""Section 9: forward pricing at equal speeds (Theorem 9.1, Sections 9.1 and 9.2, the completion table).

Rigorous parts
 - delta_c: the positive root of delta^3 + 12 delta = 16 lies in (1.192143275, 1.192143285), so it is
   1.19214328 to the printed digits (exact rational sign change; the cubic is increasing).
 - The completion table of Theorem 9.1 (rows (pi/10, .85) and (pi/13, 1)): t, arctan t and theta t^2 G
   enclosed (a) by outward-rounded interval arithmetic (code/lib/intervals.py) and (b) by the recipe of
   the text in exact rational arithmetic: 3.1415926 < pi < 3.1415927, alternating sine and cosine sums
   (adjacent partial sums through degrees 11/13 and 12/14), arctangent partial sums with 16 and 17
   terms, rational square-root bounds; every box of the table is confirmed. Also cos^2(2 pi/13)/cos(pi/13)
   < .81 and pi/10 > .3 (interval).
Symbolic parts (sympy): the boundary curve z = (-q x^2 - i x) e^{ix}, its curvature numerator
q^2 x^4 + (6q^2 - 3q + 1) x^2 + 2 - 2q and its positivity for q > 1 from q^2 x^2 >= 3(q - 1) and
6 - 3/q + 1/q^2 >= 4; the two forms of G; d/dt [t int_0^1 (1-u^2)/(1+t^2 u^2) du] = 2(t - arctan t)/t^3.
Tests (floating point, mpmath 30 digits, fixed seeds): the hull bound |lambda - 1| <= 1, theta >= pi/n for
nonzero modes of I - A; points of the boundary curve lie on {H_delta = h}; convexity of {H_delta > h}
(4000 random midpoints); sign f_delta' = sign G, G increasing in theta and delta, its limit
delta^2/12 + 1 - 4/(3 delta); the minimizer over F_n is pi/n for delta >= delta_c (n = 2..14); the
seven-good example (2 pi/7; turning angle between pi/4 and pi/3); sqrt(delta) f_delta -> (theta +
pi/2)/sqrt(2 sin theta); J = a beta/(delta t) = max over b of the support expression; a brute-force check
of the uniform mean-age guarantee U_{n, delta} over random modes of the hull and random mixed modes in the
disk; the circle mode pi/7 at delta = 2 is pure.

Run from the folder final:  python3 -I -B code/forward/equal_speeds.py
"""
import os
import random
import sys
from fractions import Fraction as Fr
from math import isqrt, factorial

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, PI, Report, atan, gt, iv, lt, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

mp.mp.dps = 30
iv.dps = 40
PI = iv.pi
R = Report()


def wfun(m, d):
    return mp.sqrt(d**2 * (mp.sqrt(1 + 4 * mp.mpf(m)**2 / d**2) - 1) / 2)


def H(m, th, d):
    ww = wfun(m, d)
    return (th + mp.atan(ww / d)) / ww


def f(th, d):
    return H(2 * mp.sin(th), th, d)


# ---------------------------------------------------------------- delta_c, exact
cub = lambda x: x**3 + 12 * x - 16
R.ok(cub(Fr('1.192143275')) < 0 < cub(Fr('1.192143285')),
     'Theorem 9.1: delta_c^3 + 12 delta_c = 16 has its root in (1.192143275, 1.192143285), printed 1.19214328 (exact)')
dc = mp.findroot(cub, mp.mpf('1.2'))

# ---------------------------------------------------------------- completion table
rows = ((10, '0.85', ('0.61840', '0.61841'), ('0.55383', '0.55386'), '-0.008'),
        (13, '1', ('0.43836', '0.43837'), ('0.41312', '0.41315'), '-0.0009'))
for k, dtext, tbox, abox, gmax in rows:
    thI = PI / k
    K = 2 * iv.sin(thI) / I(dtext)
    tI = iv.sqrt((iv.sqrt(1 + 4 * K**2) - 1) / 2)
    aI = atan(tI)
    GI = (1 + 2 * tI**2) * iv.tan(thI) - (1 + tI**2) * (thI + aI) + tI
    R.note('(pi/%d, %s): t in %s, arctan t in %s, theta t^2 G in %s' % (k, dtext, istr(tI, 10), istr(aI, 10), istr(GI, 8)))
    R.ok(gt(tI, I(tbox[0])) and lt(tI, I(tbox[1])) and gt(aI, I(abox[0])) and lt(aI, I(abox[1])) and lt(GI, I(gmax)),
         'completion table row (pi/%d, %s): t in (%s, %s), arctan t in (%s, %s), theta t^2 G < %s (interval)'
         % (k, dtext, *tbox, *abox, gmax))

# the recipe of the text, exact rationals
P_LO, P_HI = Fr('3.1415926'), Fr('3.1415927')


def sin_bounds(x_lo, x_hi):
    """sin on [x_lo, x_hi] in (0, 1): lower = partial sum through degree 11 at x_lo, upper = through 13 at x_hi."""
    s = lambda x, deg: sum((-1)**i * x**(2 * i + 1) / factorial(2 * i + 1) for i in range((deg - 1) // 2 + 1))
    return s(x_lo, 11), s(x_hi, 13)


def cos_bounds(x_lo, x_hi):
    """cos decreasing on (0, 1): lower = sum through degree 14 at x_hi, upper = through 12 at x_lo."""
    c = lambda x, deg: sum((-1)**i * x**(2 * i) / factorial(2 * i) for i in range(deg // 2 + 1))
    return c(x_hi, 14), c(x_lo, 12)


def atan_bounds(t_lo, t_hi):
    """arctan on (0, 1): lower = 16 terms at t_lo, upper = 17 terms at t_hi (adjacent alternating sums)."""
    a = lambda t, terms: sum((-1)**i * t**(2 * i + 1) / (2 * i + 1) for i in range(terms))
    return a(t_lo, 16), a(t_hi, 17)


def sqrt_bounds(x, den=10**15):
    lo = Fr(isqrt(int(x * den * den)), den)
    return lo, lo + Fr(1, den)


for k, dtext, tbox, abox, gmax in rows:
    d = Fr(dtext)
    th_lo, th_hi = P_LO / k, P_HI / k
    s_lo, s_hi = sin_bounds(th_lo, th_hi)
    c_lo, c_hi = cos_bounds(th_lo, th_hi)
    K_lo, K_hi = 2 * s_lo / d, 2 * s_hi / d
    t_lo = sqrt_bounds((sqrt_bounds(1 + 4 * K_lo**2)[0] - 1) / 2)[0]
    t_hi = sqrt_bounds((sqrt_bounds(1 + 4 * K_hi**2)[1] - 1) / 2)[1]
    a_lo, a_hi = atan_bounds(t_lo, t_hi)
    tan_hi = s_hi / c_lo
    G_hi = (1 + 2 * t_hi**2) * tan_hi - (1 + t_lo**2) * (th_lo + a_lo) + t_hi
    R.ok(t_lo > Fr(tbox[0]) and t_hi < Fr(tbox[1]) and a_lo > Fr(abox[0]) and a_hi < Fr(abox[1]) and G_hi < Fr(gmax),
         'completion table row (pi/%d, %s) by the printed recipe: t in (%.7f, %.7f), arctan t in (%.7f, %.7f), '
         'theta t^2 G < %.6f (exact rationals)' % (k, dtext, t_lo, t_hi, a_lo, a_hi, G_hi))
val13 = iv.cos(2 * PI / 13)**2 / iv.cos(PI / 13)
R.ok(lt(val13, I('0.81')) and gt(PI / 10, I('0.3')),
     'completion: cos^2(2pi/13)/cos(pi/13) = %s < .81 and pi/10 > .3 (interval)' % istr(val13, 8))

# ---------------------------------------------------------------- Section 9.1, symbolic
x, q = sp.symbols('x q', positive=True)
zc = (-q * x**2 - sp.I * x) * sp.exp(sp.I * x)
curv = sp.simplify(sp.im(sp.expand_complex(sp.conjugate(sp.diff(zc, x)) * sp.diff(zc, x, 2))))
R.ok(sp.simplify(curv - (q**2 * x**4 + (6 * q**2 - 3 * q + 1) * x**2 + 2 - 2 * q)) == 0,
     "Section 9.1: Im(conj(z') z'') = q^2 x^4 + (6q^2 - 3q + 1) x^2 + 2 - 2q (symbolic)")
R.ok(sp.factor(6 - 3 / q + 1 / q**2 - 4) == sp.factor((q - 1) * (2 * q - 1) / q**2)
     and sp.expand(4 * q**2 * 3 * (q - 1) / q**2 + 2 - 2 * q - 10 * (q - 1)) == 0,
     'Section 9.1: 6 - 3/q + 1/q^2 - 4 = (q-1)(2q-1)/q^2 >= 0 for q > 1, and with q^2 x^2 >= 3(q-1) the numerator '
     'is >= 4 q^2 x^2 + 2 - 2q >= 10(q - 1) > 0 (symbolic)')
th, t, u = sp.symbols('theta t u', positive=True)
G1 = ((1 + 2 * t**2) * sp.tan(th) - (1 + t**2) * (th + sp.atan(t)) + t) / (th * t**2)
G2 = (sp.tan(th) - th) / (th * t**2) + 2 * sp.tan(th) / th - 1 - (t / th) * sp.integrate((1 - u**2) / (1 + t**2 * u**2), (u, 0, 1))
R.ok(sp.simplify(sp.expand(G1 - G2)) == 0, 'Section 9.1: the two forms of G agree (symbolic)')
prod = t * sp.integrate((1 - u**2) / (1 + t**2 * u**2), (u, 0, 1))
R.ok(sp.simplify(sp.diff(prod, t) - 2 * (t - sp.atan(t)) / t**3) == 0,
     'Section 9.1: d/dt [t int (1-u^2)/(1+t^2u^2) du] = 2(t - arctan t)/t^3 (symbolic)')

# ---------------------------------------------------------------- Section 9.1, tests
rng = np.random.default_rng(9)
bad = 0
for trial in range(3000):
    n = int(rng.integers(2, 9))
    A = rng.random((n, n)) * (rng.random((n, n)) < rng.uniform(0.2, 1)) + 1e-3 * np.roll(np.eye(n), 1, axis=0)
    A /= A.sum(axis=0, keepdims=True)
    for lam in sorted(np.linalg.eigvals(np.eye(n) - A), key=abs)[1:]:
        if abs(lam - 1) > 1 + 1e-9 or np.pi / 2 - abs(np.angle(lam)) < np.pi / n - 1e-9:
            bad += 1
R.ok(bad == 0, 'Section 9.1: nonzero modes of I - A have |lambda - 1| <= 1 and theta >= pi/n (test, 3000 random)')
random.seed(3)


def Hl(lam, d):
    lam = mp.mpc(lam)
    return H(abs(lam), mp.pi / 2 - abs(mp.arg(lam)), d)


bad = 0
for trial in range(300):
    d = mp.mpf(10 ** random.uniform(-1.5, 1.5))
    h = mp.mpf(10 ** random.uniform(-1, 1))
    qv = 1 / (d * h)
    x0 = mp.findroot(lambda xx: xx - mp.atan(qv * xx), mp.mpf(3)) if qv > 1 else mp.mpf(0)
    xmax = mp.findroot(lambda xx: xx - mp.atan(qv * xx) - mp.pi / 2, mp.mpf(3))
    xv = x0 + (xmax - x0) * mp.mpf(random.uniform(0.01, 0.99))
    lam = (-qv * xv**2 - 1j * xv) * mp.exp(1j * xv) / h
    thv = mp.pi / 2 - abs(mp.arg(lam))
    if abs(H(abs(lam), thv, d) - h) > mp.mpf(10)**-20 or abs(thv - (xv - mp.atan(qv * xv))) > mp.mpf(10)**-20:
        bad += 1
R.ok(bad == 0, 'Section 9.1: z = (-q x^2 - i x) e^{ix} lies on {H_delta = h} with theta = x - arctan(qx) (test, 300 random)')
bad = 0
for trial in range(4000):
    d = mp.mpf(10 ** random.uniform(-1.5, 1.5))
    h = mp.mpf(10 ** random.uniform(-1, 1))
    pts = []
    while len(pts) < 2:
        lam = mp.mpc(random.uniform(1e-4, 5), random.uniform(-5, 5)) / h    # box scaled with 1/h
        if Hl(lam, d) > h:
            pts.append(lam)
    if not Hl((pts[0] + pts[1]) / 2, d) > h:
        bad += 1
R.ok(bad == 0, 'Section 9.1: {H_delta > h} is convex (test, 4000 random midpoints)')


def Gval(th_, d):
    K = 2 * mp.sin(th_) / d
    tt = mp.sqrt((mp.sqrt(1 + 4 * K**2) - 1) / 2)
    return ((1 + 2 * tt**2) * mp.tan(th_) - (1 + tt**2) * (th_ + mp.atan(tt)) + tt) / (th_ * tt**2)


bad = 0
for d in [mp.mpf(v) for v in ('0.05', '0.3', '0.85', '1', '1.19', '1.2', '3', '30')]:
    prev = None
    for thv in mp.linspace(mp.mpf('0.001'), mp.pi / 2 - mp.mpf('0.001'), 400):
        gv = Gval(thv, d)
        fd = f(thv + mp.mpf('1e-12'), d) - f(thv - mp.mpf('1e-12'), d)
        if (gv > 0) != (fd > 0) and abs(gv) > 1e-8:
            bad += 1
        if prev is not None and gv <= prev:
            bad += 1
        prev = gv
        if Gval(thv, d * mp.mpf('1.01')) <= gv:
            bad += 1
    if abs(Gval(mp.mpf('1e-6'), d) - (d**2 / 12 + 1 - 4 / (3 * d))) > 1e-4:
        bad += 1
R.ok(bad == 0, "Section 9.1: sign f_delta' = sign G; G increasing in theta and in delta; limit delta^2/12 + 1 - 4/(3 delta) "
     "at theta -> 0 (grid of 400 angles, 8 discounts)")
bad = 0
for n in range(2, 15):
    Fn = sorted(set(mp.pi * j / k for k in range(2, n + 1) for j in range(1, k // 2 + 1)))
    for d in (dc, mp.mpf(2), mp.mpf(10)):
        if abs(min(Fn, key=lambda a: f(a, d)) - mp.pi / n) > 1e-20:
            bad += 1
R.ok(bad == 0, 'Theorem 9.1: for delta >= delta_c the minimizer over F_n is pi/n (n = 2..14, delta = delta_c, 2, 10)')
gfun = lambda a: (a + mp.pi / 2) / mp.sqrt(2 * mp.sin(a))
R.ok(all(gfun(2 * mp.pi / 7) < gfun(mp.pi / k) for k in range(2, 8)),
     'Section 9.1: at n = 7 the limit (theta + pi/2)/sqrt(2 sin theta) is smaller at 2pi/7 than at every pi/k, k = 2..7')
R.ok(2 * mp.tan(mp.pi / 4) - mp.pi / 4 - mp.pi / 2 < 0 < 2 * mp.tan(mp.pi / 3) - mp.pi / 3 - mp.pi / 2,
     'Section 9.1: 2 tan(theta) - theta - pi/2 changes sign between pi/4 and pi/3 (closest first harmonics)')
F7 = sorted(set(mp.pi * j / k for k in range(2, 8) for j in range(1, k // 2 + 1)))
R.ok(abs(min(F7, key=lambda a: f(a, mp.mpf('0.001'))) - 2 * mp.pi / 7) < 1e-20,
     'Section 9.1: at delta = .001, n = 7, the minimizer over F_7 is the higher harmonic 2pi/7')
R.ok(abs(mp.sqrt(mp.mpf('1e-8')) * f(mp.mpf(1), mp.mpf('1e-8')) - gfun(mp.mpf(1))) < 1e-3,
     'Section 9.1: sqrt(delta) f_delta(theta) -> (theta + pi/2)/sqrt(2 sin theta) (delta = 1e-8, theta = 1)')


# ---------------------------------------------------------------- Section 9.2
def Ab(b):
    return (mp.sin(b) - b * mp.cos(b)) / (1 - mp.cos(b))


def Bb(b):
    return b * mp.cot(b / 2) - 1


def J(m, th_, d, tt):
    z = (d * tt / m) * mp.exp(1j * th_) * (1 + 1j * tt)
    beta = 2 * mp.atan2(1 - mp.re(z), mp.im(z))
    a = abs(1 - z)**2 / (2 * (1 - mp.re(z)))
    return a * beta / (d * tt), beta


def Fmean(m, th_, d, N=90):
    """Least mean age of the mode: J is strictly convex in t, golden-section search on (0, t0]."""
    t0 = wfun(m, d) / d
    lo, hi = t0 * mp.mpf('1e-6'), t0
    gr = (mp.sqrt(5) - 1) / 2
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    f1, f2 = J(m, th_, d, x1)[0], J(m, th_, d, x2)[0]
    for _ in range(N):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = J(m, th_, d, x1)[0]
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = J(m, th_, d, x2)[0]
    tb = (x1 + x2) / 2
    return min(f1, f2, J(m, th_, d, t0)[0]), tb, t0


bad = 0
for trial in range(300):
    m = mp.mpf(random.uniform(0.05, 2))
    th_ = mp.mpf(random.uniform(0.02, 1.5))
    d = mp.mpf(10 ** random.uniform(-1.5, 1))
    tt = wfun(m, d) / d * mp.mpf(random.uniform(0.05, 1))
    val, beta = J(m, th_, d, tt)
    sup_expr = lambda b: Ab(b) / (d * tt) + (Ab(b) * (tt * mp.sin(th_) - mp.cos(th_)) + Bb(b) * (mp.sin(th_) + tt * mp.cos(th_))) / m
    sup = max(sup_expr(b) for b in mp.linspace(mp.mpf('0.001'), mp.pi - mp.mpf('0.001'), 300))
    if abs(sup_expr(beta) - val) > mp.mpf(10)**-20 or sup > val + mp.mpf(10)**-20:
        bad += 1
R.ok(bad == 0, 'Section 9.2: J = a beta/(delta t) = max over b of the support expression, attained at b = beta (test, 300 random)')

bad = nm = 0
for trial in range(240):
    n = random.randint(3, 14)
    d = mp.mpf(10 ** random.uniform(-2, 0.3))
    Fn = sorted(set(mp.pi * j / k for k in range(2, n + 1) for j in range(1, k // 2 + 1)))
    U = min(f(a, d) for a in Fn)
    phis = sorted(set(2 * a for a in Fn))                     # hull vertices 1 - e^{i phi}
    i = random.randrange(len(phis) - 1) if random.random() < 0.7 else 0
    va, vb = 1 - mp.exp(1j * phis[i]), 1 - mp.exp(1j * phis[i + 1])
    w0 = mp.mpf(random.random())**4 * mp.mpf('0.9')
    wa = (1 - w0) * mp.mpf(random.random())
    lam = wa * va + (1 - w0 - wa) * vb
    Fm, tb, t0 = Fmean(abs(lam), mp.pi / 2 - abs(mp.arg(lam)), d)
    if tb < t0 * (1 - mp.mpf('1e-6')):
        nm += 1
    if Fm < U * (1 - mp.mpf('1e-9')):
        bad += 1
R.ok(bad == 0, 'Theorem 9.1: random modes of the hull never have a mean-age radius below U_{n,delta} (test, 240 random, %d mixed)' % nm)
bad = nm = 0
for trial in range(120):
    n = random.randint(11, 30)
    d = mp.mpf(10 ** random.uniform(-2, -0.1))
    Fn = sorted(set(mp.pi * j / k for k in range(2, n + 1) for j in range(1, k // 2 + 1)))
    U = min(f(a, d) for a in Fn)
    thv = mp.pi / n + (mp.mpf('0.3') - mp.pi / n) * mp.mpf(random.random())
    mv = 2 * mp.sin(thv) * mp.mpf(1 - random.random()**3 * 0.5)
    Fm, tb, t0 = Fmean(mv, thv, d)
    if tb < t0 * (1 - mp.mpf('1e-6')):
        nm += 1
        if Fm < U * (1 - mp.mpf('1e-9')):
            bad += 1
R.ok(bad == 0 and nm > 0, 'Theorem 9.1 completion: mixed modes in the disk m <= 2 sin theta, theta >= pi/n never go below '
     'U_{n,delta} (test, 120 random, %d mixed)' % nm)
Fm, tb, t0 = Fmean(2 * mp.sin(mp.pi / 7), mp.pi / 7, mp.mpf(2))
R.ok(abs(Fm - f(mp.pi / 7, mp.mpf(2))) < 1e-15, 'Theorem 9.1: the circle mode pi/7 at delta = 2 is pure, F = f_delta(pi/7)')

R.finish()
