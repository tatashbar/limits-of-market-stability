"""Section 9.2: Lemma 9.2 (location of mixed modes) and its use in the completion of Theorem 9.1.

Rigorous parts
 - The three polynomial inequalities of the proof, in exact rational arithmetic (sympy rationals):
   (a) the degree-7 lower bound for -D in the case theta >= .3, b < 1.2: its eight Bernstein coefficients
       on [0, .6] and on [.6, .9] all exceed .007;
   (b) P(u) <= u/3 + u^3/72 on [0, 1.2] from u - sin u <= u^3/6 - u^5/120 + u^7/5040 and
       1 - cos u >= u^2/2 - u^4/24 > 0 (the residual u^5/720 - (1/1728 + 1/5040) u^7 is >= 0 for u^2 <= 1.44);
   (c) the upper bound for D in the case eta <= 2 theta equals eta^3(-23/192 + 173 eta^2/960) < 0 for
       0 < eta < .8; (1.5)^3/72 = 3/64.
 - Every decimal constant of the proof by outward-rounded interval arithmetic (code/lib/intervals.py):
   A_1.2 > .77, 1.2 - 2P(1.2) > .35, 3pi/4 - 2P(3pi/4) > .35, 4(.77)(.35) > 1 (exact), B_{3pi/4} < 0,
   P'(1.2) < .39, P(1.2) < .351 x 1.2, P'(3pi/4) < 1 (so A_b = b - P increases).
 - The alternating-series step of the Taylor bounds: the terms of sin^2 x and sin(2x)/2 decrease for
   0 <= x <= .9 (exact ratio bound).
Symbolic parts (sympy): A_b sin b + B_b cos b = 1 and B_b sin b - A_b cos b = P(b) (exact, half-angle
reduction); P(b) = b - A_b; P' = (2 - b cot(b/2))/(1 - cos b); the sign of P'' is that of
x(1 + 2cos^2 x) - 3 sin x cos x (x = b/2) with derivative 4 sin x (sin x - x cos x); the condition
"left derivative of J at t0 > 0" equals D > 0 (four points, 30 digits).
Tests (floating point, fixed seeds): the sign of a one-sided difference of the chord mean J at t0 agrees
with the sign of D on 3000 random (m, theta, delta), and J(t0) = H_delta; on a 399 x 399 grid of
(theta, eta) in (0, pi/2)^2, D > 0 only where theta < .3 and eta > 2 theta; the disk consequence
delta < cos^2(2 theta)/cos theta < 1 (2000 random cases); cos^2(2 theta)/cos theta < 1 and decreasing on
(0, .3) (grid).

Run from the folder final:  python3 -I -B code/forward/mixed_modes.py
"""
import os
import random
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, PI, Report, iv, lt, gt, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402

R = Report()

# ---------------------------------------------------------------- polynomial inequalities, exact
x = sp.symbols('x')
Q = sp.expand((x + sp.Rational(3, 10)) * (1 - sp.Rational(351, 1000) * (1 + x**2 - x**4 / 3 + 2 * x**6 / 45))
              - x + 2 * x**3 / 3 - 2 * x**5 / 15)
R.ok(sp.degree(Q, x) == 7, 'Lemma 9.2 proof: the lower bound for -D is a polynomial of degree 7')


def bernstein(poly, l, r):
    y = sp.symbols('y')
    qq = sp.Poly(sp.expand(poly.subs(x, l + (r - l) * y)), y)
    deg = qq.degree()
    p = [qq.coeff_monomial(y**i) for i in range(deg + 1)]
    return [sum(p[i] * sp.binomial(j, i) / sp.binomial(deg, i) for i in range(j + 1)) for j in range(deg + 1)]


for (l, r) in ((0, sp.Rational(3, 5)), (sp.Rational(3, 5), sp.Rational(9, 10))):
    bc = bernstein(Q, l, r)
    R.ok(len(bc) == 8 and all(b > sp.Rational(7, 1000) for b in bc),
         'Lemma 9.2: all eight Bernstein coefficients on [%s, %s] exceed .007 (smallest %s; exact)'
         % (l, r, sp.N(min(bc), 6)))
u = sp.symbols('u')
Ru = sp.expand((u / 3 + u**3 / 72) * (u**2 / 2 - u**4 / 24) - (u**3 / 6 - u**5 / 120 + u**7 / 5040))
R.ok(sp.simplify(Ru - (u**5 / 720 - (sp.Rational(1, 1728) + sp.Rational(1, 5040)) * u**7)) == 0
     and sp.Rational(1, 720) / (sp.Rational(1, 1728) + sp.Rational(1, 5040)) > sp.Rational(144, 100)
     and sp.Rational(144, 100) < 12,
     'Lemma 9.2: P(u) <= u/3 + u^3/72 on [0, 1.2] (residual u^5/720 - (1/1728 + 1/5040)u^7 >= 0 for u^2 <= 1.44, '
     'and u^2/2 - u^4/24 > 0; exact)')
eta = sp.symbols('eta')
Dub = sp.expand(eta - 2 * eta**3 / 3 + 2 * eta**5 / 15 - sp.Rational(3, 2) * eta + (eta / 2 + 3 * eta**3 / 64) * (1 + eta**2))
R.ok(sp.simplify(Dub - eta**3 * (-sp.Rational(23, 192) + sp.Rational(173, 960) * eta**2)) == 0
     and sp.Rational(23, 192) / sp.Rational(173, 960) > sp.Rational(64, 100) and sp.Rational(27, 8) / 72 == sp.Rational(3, 64),
     'Lemma 9.2: the bound for D equals eta^3(-23/192 + 173 eta^2/960) < 0 for 0 < eta < .8; (1.5)^3/72 = 3/64 (exact)')
# alternating series: sin^2 x = sum (-1)^(k+1) (2x)^(2k)/(2 (2k)!), sin(2x)/2 = sum (-1)^k (2x)^(2k+1)/(2 (2k+1)!);
# consecutive term ratios are (2x)^2/((2k+1)(2k+2)) and (2x)^2/((2k+2)(2k+3)), below 1 for 2x <= 1.8 and k >= 1
R.ok(Fr(18, 10)**2 < 3 * 4, 'Lemma 9.2: the series terms of sin^2 x and sin(2x)/2 decrease for 0 <= x <= .9, so the '
     'alternating partial sums used are upper bounds (exact ratio bound 3.24 < 12)')

# ---------------------------------------------------------------- symbolic identities
b, et = sp.symbols('b eta', positive=True)
Ab = (sp.sin(b) - b * sp.cos(b)) / (1 - sp.cos(b))
Bb = b * sp.cot(b / 2) - 1
Pb = (b - sp.sin(b)) / (1 - sp.cos(b))
sv, cv, bv = sp.symbols('s c bv')
sb, cb = 2 * sv * cv, 1 - 2 * sv**2
Ab_h, Bb_h, Pb_h = (sb - bv * cb) / (1 - cb), bv * cv / sv - 1, (bv - sb) / (1 - cb)
e1 = sp.numer(sp.together(Ab_h * sb + Bb_h * cb - 1))
e2 = sp.numer(sp.together(Bb_h * sb - Ab_h * cb - Pb_h))
r1 = sp.rem(sp.Poly(sp.expand(e1), cv), sp.Poly(cv**2 + sv**2 - 1, cv))
r2 = sp.rem(sp.Poly(sp.expand(e2), cv), sp.Poly(cv**2 + sv**2 - 1, cv))
R.ok(sp.expand(r1.as_expr()) == 0 and sp.expand(r2.as_expr()) == 0,
     'A_b sin b + B_b cos b = 1 and B_b sin b - A_b cos b = P(b) (exact, half-angle reduction)')
R.ok(sp.simplify(Pb - (b - Ab)) == 0, 'P(b) = b - A_b (symbolic)')
R.ok(abs(sp.N((sp.diff(Pb, b) - (2 - b * sp.cot(b / 2)) / (1 - sp.cos(b))).subs(b, sp.Rational(7, 10)), 30)) < 1e-25,
     "P'(b) = (2 - b cot(b/2))/(1 - cos b) (value at b = .7, 30 digits)")
X = sp.symbols('X', positive=True)
Pp = (sp.sin(X) - X * sp.cos(X)) / sp.sin(X)**3                 # P'(b) with X = b/2
R.ok(sp.simplify(sp.diff(Pp, X) * sp.sin(X)**4 - (X * (1 + 2 * sp.cos(X)**2) - 3 * sp.sin(X) * sp.cos(X))) == 0,
     "sign of P'' is that of x(1 + 2cos^2 x) - 3 sin x cos x, x = b/2 (symbolic)")
gX = X * (1 + 2 * sp.cos(X)**2) - 3 * sp.sin(X) * sp.cos(X)
R.ok(sp.simplify(sp.diff(gX, X) - 4 * sp.sin(X) * (sp.sin(X) - X * sp.cos(X))) == 0,
     'its derivative is 4 sin x (sin x - x cos x) > 0 (symbolic)')
lhs = sp.sin(et) * (Ab * sp.sin(b - et) + Bb * sp.cos(b - et)) - Ab
Dexpr = sp.sin(et) * sp.cos(et) + Pb * sp.sin(et)**2 - Ab
diffs = [abs(sp.N((lhs - Dexpr).subs({b: sp.Rational(bb, 100), et: sp.Rational(ee, 100)}), 30))
         for bb, ee in ((50, 20), (120, 70), (200, 150), (90, 10))]
R.ok(max(diffs) < 1e-25, 'sin(eta)[A sin(b - eta) + B cos(b - eta)] - A = D (four points, 30 digits)')

# ---------------------------------------------------------------- interval constants
iv.dps = 40
A_iv = lambda v: (iv.sin(v) - v * iv.cos(v)) / (1 - iv.cos(v))
P_iv = lambda v: (v - iv.sin(v)) / (1 - iv.cos(v))
B_iv = lambda v: v * iv.cos(v / 2) / iv.sin(v / 2) - 1
Pp_iv = lambda v: (2 - v * iv.cos(v / 2) / iv.sin(v / 2)) / (1 - iv.cos(v))
b12 = I('1.2')
b34 = 3 * iv.pi / 4
R.ok(gt(A_iv(b12), I('0.77')), 'A_1.2 = %s > .77 (interval)' % istr(A_iv(b12), 8))
R.ok(gt(b12 - 2 * P_iv(b12), I('0.35')) and gt(b34 - 2 * P_iv(b34), I('0.35')),
     'b - 2P(b) > .35 at b = 1.2 (%s) and b = 3pi/4 (%s) (interval)' % (istr(b12 - 2 * P_iv(b12), 6), istr(b34 - 2 * P_iv(b34), 6)))
R.ok(Fr(4) * Fr(77, 100) * Fr(35, 100) > 1, '4(.77)(.35) = %s > 1 (exact)' % (Fr(4) * Fr(77, 100) * Fr(35, 100)))
R.ok(lt(B_iv(b34), 0), 'B_{3pi/4} = %s < 0, so B_b > 0 forces b < 3pi/4 (interval)' % istr(B_iv(b34), 8))
R.ok(lt(Pp_iv(b12), I('0.39')) and lt(P_iv(b12), I('0.351') * b12),
     "P'(1.2) = %s < .39 and P(1.2) = %s < .351 x 1.2 (interval)" % (istr(Pp_iv(b12), 8), istr(P_iv(b12), 8)))
R.ok(lt(Pp_iv(b34), 1), "P'(3pi/4) = %s < 1, so A_b = b - P(b) increases on (0, 3pi/4) (interval)" % istr(Pp_iv(b34), 8))

# ---------------------------------------------------------------- tests
mp.mp.dps = 30
ths = [mp.mpf(i) / 1000 for i in range(1, 300)]
vals = [mp.cos(2 * q)**2 / mp.cos(q) for q in ths]
R.ok(all(v < 1 for v in vals) and all(vals[i + 1] < vals[i] for i in range(len(vals) - 1)),
     'cos^2(2 theta)/cos theta < 1 and decreasing on (0, .3) (grid of 299 points)')


def Jt(tt, mm, thh, dd):
    z = (dd * tt / mm) * mp.expj(thh) * (1 + 1j * tt)
    a = abs(1 - z)**2 / (2 * (1 - mp.re(z)))
    beta = 2 * mp.atan2(1 - mp.re(z), mp.im(z))
    return a * beta / (dd * tt)


def Dval(thh, ee):
    bb = thh + ee
    A = (mp.sin(bb) - bb * mp.cos(bb)) / (1 - mp.cos(bb))
    return mp.sin(ee) * mp.cos(ee) + (bb - A) * mp.sin(ee)**2 - A


random.seed(9204)
agree = tested = mixed_seen = bad = 0
for it in range(3000):
    thh = mp.mpf(random.uniform(0.005, 1.5707))
    dd = mp.mpf(10 ** random.uniform(-1.5, 1.5))
    mm = mp.mpf(10 ** random.uniform(-2, 1.2))
    w = mp.sqrt(dd**2 * (mp.sqrt(1 + 4 * mm**2 / dd**2) - 1) / 2)
    t0 = w / dd
    ee = mp.atan(t0)
    Dv = Dval(thh, ee)
    if abs(Dv) < mp.mpf('1e-6'):
        continue
    hstep = t0 * mp.mpf('1e-12')
    der = (Jt(t0, mm, thh, dd) - Jt(t0 - hstep, mm, thh, dd)) / hstep
    tested += 1
    agree += ((der > 0) == (Dv > 0))
    if Dv > 0:
        mixed_seen += 1
        if not (thh < 0.3 and ee > 2 * thh):
            bad += 1
    if it < 50 and abs(Jt(t0, mm, thh, dd) - (thh + mp.atan(w / dd)) / w) > mp.mpf('1e-20'):
        bad += 1
R.ok(agree == tested and bad == 0 and mixed_seen > 20,
     'Lemma 9.2: sign of the left derivative of J at t0 = sign of D in %d random cases (%d mixed, all with theta < .3, '
     'eta > 2 theta); J(t0) = H_delta (test)' % (tested, mixed_seen))
viol = cnt = 0
for i in range(1, 400):
    for k in range(1, 400):
        thh, ee = mp.mpf(i) * mp.pi / 800, mp.mpf(k) * mp.pi / 800
        if Dval(thh, ee) > 0:
            cnt += 1
            if not (thh < 0.3 and ee > 2 * thh):
                viol += 1
R.ok(viol == 0 and cnt > 0, 'Lemma 9.2: on a 399 x 399 grid of (0, pi/2)^2, D > 0 at %d points, none outside '
     '{theta < .3, eta > 2 theta} (test)' % cnt)
viol = 0
for it in range(2000):
    thh = mp.mpf(random.uniform(0.001, 0.2999))
    ee = mp.mpf(random.uniform(float(2 * thh) + 1e-9, 1.5707))
    mm = mp.mpf(random.uniform(0, 1)) * 2 * mp.sin(thh)
    if mm == 0:
        continue
    dd = mm / (mp.tan(ee) / mp.cos(ee))           # m/delta = tan(eta) sec(eta)
    if not (dd < mp.cos(2 * thh)**2 / mp.cos(thh) < 1):
        viol += 1
R.ok(viol == 0, 'Lemma 9.2: eta > 2 theta and m <= 2 sin theta give delta < cos^2(2 theta)/cos theta < 1 (test, 2000 random)')

R.finish()
