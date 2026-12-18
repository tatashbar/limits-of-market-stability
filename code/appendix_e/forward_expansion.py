"""Appendix E (Theorem E.1, eventual forward design): coefficients, expansions and large-n numbers;
also the forward check at n = 10^6 reported in Section 10.1 and the orders of Section 9.3.

Rigorous parts
 - Symbolic (sympy): h_k = f_delta(pi/k) has constant term H_0 = 1/2 + 1/delta, theta^2 coefficient
   1/12 + 1/delta^2 - 4/(3 delta^3) = (delta^3 + 12 delta - 16)/(12 delta^3) and theta^4 coefficient
   (7 delta^5 - 120 delta^3 + 320 delta^2 - 3600 delta + 6144)/(720 delta^5); the printed p = 4 expression
   7/720 - 1/(6 delta^2) + 4/(9 delta^3) - 5/delta^4 + 128/(15 delta^5) differs from it by a multiple of
   delta^3 + 12 delta - 16, so the two agree at delta_c; the difference quotient on [L, U] built from (38)
   is eta^4 (15/2 s*^2 - 2 s*) + O(eta^5), negative for d = 4 s* = 1 and positive for d = 2..50; s* = 2pA
   cancels the eta^3 slope; the gain s*^2 eta^(2p - 1) has order n^-3 (p = 2) and n^-7 (p = 4).
 - Exact / interval: 1.19 < delta_c < 1.20 (exact rational sign change); A > 0 for delta > delta_c (p = 2,
   exact sign of the cubic) and A > 0 at delta_c using only 1.19 < delta_c < 1.20 (interval, as printed).
Floating point (mpmath, 70 digits, the Section 10.1 part at 90 digits; numerical evidence for an asymptotic
statement, not a proof):
 - one-fast designs (a, u, ..., u), u = 1 - s eta^p, a = u + s eta^(p-1), eta = 1/n; F_k(s) = forward point
   margin of the first harmonic of the k-cycle through the fast good. At delta = 2 and 10 (n = 1500) and
   delta = 1.5 (n = 10^5) the crossing l = floor(4 s*) wins among l - 2..l + 2, the gain over h_n is
   s*^2 eta^3 (1 + o(1)) and the first-order term of s_n is matched; at delta = 1.5 the crossing j = 21 beats
   j = l = 20 at n = 1500 (the asymptotic index is reached late), and (V_20 - V_21)/eta^4 tends to
   (s*/2)(21 - 4 s*); at delta_c (p = 4, n = 300, 600, 1200) j = 0 wins, the gain is s*^2 eta^7 (1 + o(1))
   and the error of the first-order term of s_n halves when n doubles;
 - Section 10.1 (90 digits): at n = 10^6, for delta_c, the three discounts with 4 s* = 1, 2, 13 and the discounts 1.35,
   2, 10, the gain F_{n-l}(s_n) - h_n divided by s*^2 eta^(2p-1) differs from 1 by less than .002, and the
   crossing l beats its neighbours (the largest relative error is printed; the text says it is below 5e-5).

Run from the folder final:  python3 -I -B code/appendix_e/forward_expansion.py
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, Report, gt, iv, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402

R = Report()

# ---------------------------------------------------------------- symbolic coefficients
th, d = sp.symbols('theta delta', positive=True)
m = 2 * sp.sin(th)
w = sp.sqrt(d**2 * (sp.sqrt(1 + 4 * m**2 / d**2) - 1) / 2)
Hs = (th + sp.atan(w / d)) / w
ser = sp.series(Hs, th, 0, 6).removeO()
c0, c2, c4 = [sp.simplify(ser.coeff(th, k)) for k in (0, 2, 4)]
R.ok(sp.simplify(c0 - (sp.Rational(1, 2) + 1 / d)) == 0, 'Appendix E: constant term H_0 = 1/2 + 1/delta (symbolic)')
R.ok(sp.simplify(c2 - (sp.Rational(1, 12) + 1 / d**2 - sp.Rational(4, 3) / d**3)) == 0
     and sp.simplify(c2 - (d**3 + 12 * d - 16) / (12 * d**3)) == 0,
     'Appendix E: theta^2 coefficient 1/12 + 1/delta^2 - 4/(3 delta^3) = (delta^3 + 12 delta - 16)/(12 delta^3), so '
     'p = 2, A = pi^2 (...) for delta > delta_c (symbolic)')
true4 = (7 * d**5 - 120 * d**3 + 320 * d**2 - 3600 * d + 6144) / (720 * d**5)
R.ok(sp.simplify(c4 - true4) == 0, 'Appendix E: theta^4 coefficient = (7d^5 - 120d^3 + 320d^2 - 3600d + 6144)/(720 d^5) (symbolic)')
printed4 = sp.Rational(7, 720) - 1 / (6 * d**2) + sp.Rational(4, 9) / d**3 - 5 / d**4 + sp.Rational(128, 15) / d**5
num = sp.numer(sp.together(c4 - printed4))
rem = sp.rem(sp.Poly(sp.expand(num), d), sp.Poly(d**3 + 12 * d - 16, d))
R.ok(rem.as_expr() == 0, 'Appendix E: the printed p = 4 coefficient equals the theta^4 coefficient modulo delta^3 + 12 delta - 16, '
     'hence at delta_c (exact polynomial remainder 0)')
cub = lambda x: x**3 + 12 * x - 16
R.ok(cub(Fr('1.19')) < 0 < cub(Fr('1.20')), 'Appendix E: 1.19 < delta_c < 1.20 (exact)')
R.ok(sp.expand(sp.diff(d**3 + 12 * d - 16, d) - 3 * (d**2 + 4)) == 0,
     'Appendix E: delta^3 + 12 delta - 16 is increasing, so A > 0 exactly for delta > delta_c when p = 2 (symbolic)')
iv.dps = 30
D = I('1.19', '1.20')
A4 = I(7) / 720 - 1 / (6 * D**2) + I(4) / (9 * D**3) - 5 / D**4 + I(128) / (15 * D**5)
R.ok(gt(A4, 0), 'Appendix E: the p = 4 bracket is in %s > 0 for every delta in [1.19, 1.20] (interval), so A > 0 at delta_c' % istr(A4, 6))
s, sst, eta, j, A = sp.symbols('s s_star eta j A')
F38 = eta**3 * ((2 * A - s / 2) * j + s**2) + eta**4 * ((3 * A - s / 2) * j**2 + (j - 1) * s**2 - sp.Rational(3, 2) * s**3)
sub = {A: sst / 4, j: 4 * sst}
Lx = sst + eta * ((4 * sst - 1 + sp.Rational(1, 2)) * sst + 2 * sst**2)
Ux = sst + eta * ((4 * sst + sp.Rational(1, 2)) * sst + 2 * sst**2)
Fd = F38.subs(sub)
quot = sp.series(sp.simplify((Fd.subs(s, Ux) - Fd.subs(s, Lx)) / (Ux - Lx)), eta, 0, 5).removeO()
R.ok(sp.simplify(sp.expand(quot) - eta**4 * (sp.Rational(15, 2) * sst**2 - 2 * sst)) == 0,
     'proof of Theorem E.1: (F_{n-d}(U) - F_{n-d}(L))/(U - L) = eta^4 (15/2 s*^2 - 2 s*) + O(eta^5) from (38) (symbolic)')
dsym = sp.Symbol('d', positive=True, integer=True)
val = sp.Rational(15, 2) * (dsym / 4)**2 - 2 * dsym / 4
R.ok(val.subs(dsym, 1) < 0 and all(val.subs(dsym, k) > 0 for k in range(2, 51)),
     'proof of Theorem E.1: 15/2 s*^2 - 2 s* is negative for d = 4 s* = 1 (index 0) and positive for d = 2..50 (index d) (exact)')
R.ok(sp.simplify(2 * A - (4 * A) / 2) == 0, 'p = 2: s* = 2pA = 4A cancels the eta^3 slope 2A - s/2 of F_{n-j} - F_{n-j-1}')
R.ok([2 * p - 1 for p in (2, 4)] == [3, 7], 'Section 9.3: the gain s*^2 eta^(2p - 1) has order n^-3 for p = 2 and n^-7 at delta_c')

# ---------------------------------------------------------------- numerics
mp.mp.dps = 70


def Hd(lam, delta):
    mm = abs(lam)
    thh = mp.pi / 2 - abs(mp.arg(lam))
    ww = mp.sqrt(delta**2 * (mp.sqrt(1 + 4 * mm**2 / delta**2) - 1) / 2)
    return (thh + mp.atan(ww / delta)) / ww


def Fk(k, sv, n, p, delta):
    """First-harmonic forward margin of the k-cycle with speeds (a, u, ..., u)."""
    et = mp.mpf(1) / n
    u = 1 - sv * et**p
    a = u + sv * et**(p - 1)
    z = u * (1 - mp.expj(2 * mp.pi / k))
    for _ in range(80):
        f = (k - 1) * mp.log(1 - z / u) + mp.log(1 - z / a) - 2j * mp.pi
        dz = f / (-(k - 1) / (u - z) - 1 / (a - z))
        z -= dz
        if abs(dz) < abs(z) * mp.mpf(10)**(-mp.mp.dps + 5):
            break
    assert mp.im(z) < 0
    return Hd(z, delta)


def hk(k, delta):
    return Hd(1 - mp.expj(2 * mp.pi / k), delta)


def coefA(delta, p):
    if p == 2:
        return mp.pi**2 * (mp.mpf(1) / 12 + 1 / delta**2 - mp.mpf(4) / (3 * delta**3))
    return mp.pi**4 * (mp.mpf(7) / 720 - 1 / (6 * delta**2) + mp.mpf(4) / (9 * delta**3) - 5 / delta**4 + mp.mpf(128) / (15 * delta**5))


def crossing(jj, n, p, delta, sst):
    """s with F_{n-jj}(s) = F_{n-jj-1}(s): secant from the first-order prediction."""
    et = mp.mpf(1) / n
    s0 = sst + et * ((p - 1) * (jj + mp.mpf(1) / 2) * sst + (2 * sst**2 if p == 2 else 0))
    g = lambda sv: Fk(n - jj, sv, n, p, delta) - Fk(n - jj - 1, sv, n, p, delta)
    x0, x1 = s0, s0 * (1 + mp.mpf('1e-4'))
    g0, g1 = g(x0), g(x1)
    for _ in range(60):
        if g1 == g0:
            break
        x2 = x1 - g1 * (x1 - x0) / (g1 - g0)
        x0, g0, x1 = x1, g1, x2
        g1 = g(x1)
        if abs(x1 - x0) < mp.mpf(10)**-40 * abs(x1):
            break
    return x1


def run(delta, p, n, js):
    A = coefA(delta, p)
    sst = 2 * p * A
    et = mp.mpf(1) / n
    out = {}
    for jj in js:
        sj = crossing(jj, n, p, delta, sst)
        pred = sst + et * ((p - 1) * (jj + mp.mpf(1) / 2) * sst + (2 * sst**2 if p == 2 else 0))
        out[jj] = (Fk(n - jj, sj, n, p, delta), sj, pred)
    return sst, out


dcm = mp.findroot(cub, mp.mpf('1.19'))
for delta, n in ((mp.mpf(2), 1500), (mp.mpf(10), 1500), (mp.mpf('1.5'), 100000)):
    l = int(mp.floor(16 * coefA(delta, 2)))
    sst, vals = run(delta, 2, n, [l - 2, l - 1, l, l + 1, l + 2])
    et = mp.mpf(1) / n
    win = max(vals, key=lambda kk: vals[kk][0])
    Fv, sl, pred = vals[l]
    ratio = (Fv - hk(n, delta)) / (sst**2 * et**3)
    rel_s = abs(sl - pred) / abs(sl - sst)
    R.ok(win == l and abs(ratio - 1) < 0.03 and rel_s < 0.15,
         'delta = %s, n = %d: s* = %s, l = %d wins among l-2..l+2; s_n = %s vs first-order %s; gain/(s*^2 eta^3) = %s (test)'
         % (mp.nstr(delta, 4), n, mp.nstr(sst, 8), l, mp.nstr(sl, 10), mp.nstr(pred, 10), mp.nstr(ratio, 8)))
delta = mp.mpf('1.5')
sst = 4 * coefA(delta, 2)
pred_gap = sst / 2 * (21 - 4 * sst)
gaps = {}
for n in (1500, 6000, 24000, 100000, 400000):
    _, vals = run(delta, 2, n, [20, 21])
    gaps[n] = (vals[20][0] - vals[21][0]) * mp.mpf(n)**4
    R.note('delta = 1.5, n = %d: (V_20 - V_21)/eta^4 = %s (limit (s*/2)(21 - 4s*) = %s)' % (n, mp.nstr(gaps[n], 8), mp.nstr(pred_gap, 7)))
R.ok(gaps[1500] < 0 and gaps[400000] > 0 and abs(gaps[400000] / pred_gap - 1) < 0.03,
     'delta = 1.5 (4s* = %s, l = 20): j = 21 beats j = 20 at n = 1500; at n = 4x10^5 j = 20 wins and the scaled gap is within '
     '3%% of (s*/2)(21 - 4s*) (test)' % mp.nstr(4 * sst, 7))
errs = []
for n in (300, 600, 1200):
    sst, vals = run(dcm, 4, n, [0, 1, 2])
    et = mp.mpf(1) / n
    win = max(vals, key=lambda kk: vals[kk][0])
    Fv, sl, pred = vals[0]
    ratio = (Fv - hk(n, dcm)) / (sst**2 * et**7)
    errs.append(abs(sl - pred) / abs(sl - sst))
    R.ok(win == 0 and abs(ratio - 1) < 0.01, 'delta_c, n = %d: s* = %s, j = 0 wins; gain/(s*^2 eta^7) = %s; relative error of '
         'the first-order term of s_n %s (test)' % (n, mp.nstr(sst, 9), mp.nstr(ratio, 8), mp.nstr(errs[-1], 4)))
R.ok(errs[1] < 0.6 * errs[0] and errs[2] < 0.6 * errs[1], 'delta_c: the error of the first-order term of s_n halves as n doubles (test)')

# ---------------------------------------------------------------- Section 10.1, n = 10^6
mp.mp.dps = 90
dcm = mp.findroot(cub, mp.mpf('1.19'))
cases = [('critical', dcm, 4, 0)]
for v in (1, 2, 13):
    dv = mp.findroot(lambda t: 16 * coefA(t, 2) - v, mp.mpf('1.2') if v < 13 else mp.mpf('1.33'))
    cases.append(('4s* = %d' % v, dv, 2, 0 if v == 1 else v))
for dtext in ('1.35', '2', '10'):
    dv = mp.mpf(dtext)
    cases.append((dtext, dv, 2, int(mp.floor(16 * coefA(dv, 2)))))
n = 10**6
et = mp.mpf(1) / n
worst = 0
for name, dv, p, l in cases:
    sst = 2 * p * coefA(dv, p)
    js = [l, l + 1] + ([l - 1] if l > 0 else [])
    _, vals = run(dv, p, n, js)
    Fv, sl, pred = vals[l]
    gain = (Fv - hk(n, dv)) / (sst**2 * et**(2 * p - 1))
    worst = max(worst, abs(gain - 1))
    beats = all(Fv > vals[jj][0] for jj in js if jj != l)
    R.ok(abs(gain - 1) < mp.mpf('0.002') and beats,
         'Section 10.1, n = 10^6, %s (delta = %s, p = %d, l = %d): gain/(s*^2 eta^(2p-1)) = %s, crossing l beats its neighbours (test)'
         % (name, mp.nstr(dv, 10), p, l, mp.nstr(gain, 10)))
R.ok(worst < 0.002, 'Section 10.1: relative error of the leading gain below .002 in all seven examples (largest %s)' % mp.nstr(worst, 4))

R.finish()
