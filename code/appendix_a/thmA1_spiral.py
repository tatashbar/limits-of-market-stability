"""Theorem A.1 (one fast market, gains (c, 1, ..., 1)): every inequality the proof leaves to a computation.

Statement checked (numbers of the paper): Theorem A.1 and equation (15). For n >= 3 and every
irreducible spending matrix, every nonzero mode of D(I - P), D = diag(c, 1, ..., 1), has myopic lag
(pi/2 - |arg lambda|)/|lambda| >= H = pi/(2(1+c)); H is attained by the two layered witnesses.

What is proved here (rigorous):
  1. The constant c: f(c) = asin((c+2)/(2 sqrt(1+2c))) - pi sqrt(1+2c)/(2(1+c)) changes sign on the
     printed bracket (2.24809, 2.24810) and on a box of width about 1.4e-42 (module split_constants);
     f(1) < 0 < f(4); the derivatives of the two terms (exact, sympy) have opposite signs on (1, 4).
     theta_* = H sqrt(1+2c) in (1.133, 1.134); a = 1/H > 2; a(a - 2) > .138.
  2. Small angles: S + 2x = 3 - 4 a theta sin theta + a^2 theta^2 (exact); 2(sin t/t + cos t) > a at
     1.134 and on every cell of (0, 1.134]; the angle bounds phi < pi/4, pi/3, pi/2 on (0, .28],
     [.28, .44], [.44, .63]; (K - 1) phi + 2 theta < 2 pi; the Bernoulli step on (0, .28] (exact
     rational); dS/dtheta > 0 on [.28, 1.134]; the cells S(l)^K cos^2 r > 1 of length .001 (K = 6, 4, 3).
  3. Large angles, on the 438 cells [j, j+1]/1000 intersected with [0, pi/2], j = 1133..1570 (bisected
     when needed): F_1' > 0 on [1.133, pi/2], F_2' < 0 on [1.133, 1.2], F_2 < 2/5 on [1.2, pi/2], and
     (2/5) a theta - sin theta + cos theta > sqrt2 S^(-3/2) on [1.133, pi/2]; 2/5 < 1/c.
  4. Exact identities (sympy, symbolic): m Im z_k = cos theta - S^(-k/2) cos(theta + k phi) is used in
     the text; checked here are F_1 = N/S, F_2 = F_1 + T/S^2, Im z_1 = y/S, Im z_2 = y(S + 2x)/S^2;
     at theta_*: S + 2x = 0, S = c, z_2 = 1/c; F_1(pi/2) = 1/c; the three-cycle polynomial
     z^2 - (c+2) z + (1+2c); the lag of its roots equals H (interval containment, since it is the
     defining equation of c).
What is floating point (tests, not part of the proof): Im z_k > 0 for k <= 200 on a grid of angles;
the layered witnesses attain H; 30000 random split economies; 120 local minimisations. Seeds fixed.

Rounding: all interval computations use mpmath `iv` at 50 digits through code/lib/intervals.py
(outward rounding; atan/asin outward rounded; decimal inputs entered as enclosing intervals); a
cell is accepted only when the whole interval lies on the required side. Exact identities use sympy
(symbolic) or fractions.Fraction.

Run from the folder `final`:  python3 -I -B code/appendix_a/thmA1_spiral.py      (about a minute)
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, PI, Report, atan, asin, lt, gt, s as show  # noqa: E402
from split_constants import enclose_c, f_c  # noqa: E402

R = Report()
iv.dps = 50

# ------------------------------------------------------------------ 1. the constant c
print('1. The constant c')
Cn = enclose_c()
C, H, a, TH = Cn['c'], Cn['H'], Cn['a'], Cn['theta']
mp.dps = 50
R.ok(True, 'c enclosed by a verified sign change: c in %s (width %s)'
     % (show(C, 30), mp.nstr(mpf(C.b) - mpf(C.a), 3)))
R.ok(f_c(I('2.24809')).b < 0 and f_c(I('2.24810')).a > 0, 'printed bracket: c in (2.24809, 2.24810)')
R.ok(f_c(I(1)).b < 0, 'f(1) < 0')
cs = sp.symbols('c', positive=True)
argc = (cs + 2) / (2 * sp.sqrt(1 + 2 * cs))
R.ok(sp.simplify(argc.subs(cs, 4) - 1) == 0, 'at c = 4 the arcsine argument is exactly 1, so f(4) = pi/2 - 3pi/10 > 0')
R.ok(sp.simplify(sp.diff(argc, cs) - (cs - 1) / (2 * (1 + 2 * cs) ** sp.Rational(3, 2))) == 0,
     'd/dc of the arcsine argument = (c-1)/(2(1+2c)^(3/2)) > 0 on (1,4) (exact)')
rhs = sp.sqrt(1 + 2 * cs) / (1 + cs)
R.ok(sp.simplify(sp.diff(rhs, cs) + cs / ((1 + cs) ** 2 * sp.sqrt(1 + 2 * cs))) == 0,
     'd/dc of sqrt(1+2c)/(1+c) = -c/((1+c)^2 sqrt(1+2c)) < 0 (exact): the zero c in (1,4) is unique')
R.ok(gt(TH, I('1.133')) and lt(TH, I('1.134')), 'theta_* = H sqrt(1+2c) in (1.133, 1.134): %s' % show(TH, 15))
R.ok(gt(a, I(2)), 'a = 1/H > 2: a in %s' % show(a, 15))
R.ok(gt(a * (a - 2), I('0.138')), 'a(a - 2) > .138: %s' % show(a * (a - 2), 10))

# ------------------------------------------------------------------ 2. small angles
print('2. Small angles 0 < theta < theta_*')
th, A_ = sp.symbols('theta a', positive=True)
xs = 1 - A_ * th * sp.sin(th)
ys = A_ * th * sp.cos(th)
Ss = xs ** 2 + ys ** 2
R.ok(sp.simplify(Ss - (1 + A_ * th * (A_ * th - 2 * sp.sin(th)))) == 0 and
     sp.simplify(Ss + 2 * xs - (3 - 4 * A_ * th * sp.sin(th) + A_ ** 2 * th ** 2)) == 0,
     'S = 1 + a theta (a theta - 2 sin theta) and S + 2x = 3 - 4 a theta sin theta + a^2 theta^2 (exact)')
R.ok(sp.simplify(sp.diff(Ss + 2 * xs, th) - 2 * A_ * th * (A_ - 2 * (sp.sin(th) / th + sp.cos(th)))) == 0,
     'd(S + 2x)/dtheta = 2 a theta (a - 2(sin theta/theta + cos theta)) (exact)')
t = I('1.134')
R.ok(lt(a, 2 * (iv.sin(t) / t + iv.cos(t))), '2(sin t/t + cos t) > a at t = 1.134 (the text: monotone, evaluate there)')
# the same on whole cells of [.001, 1.134], and on (0, .001] by sin t/t + cos t >= 2 - 2t^2/3
cells = 0
lo = mpf('0.001')
ok_all = True
while lo < mpf('1.134'):
    hi = min(lo + mpf('0.001'), mpf('1.134'))
    T = iv.mpf([lo, hi])
    ok_all &= lt(a, 2 * (iv.sin(T) / T + iv.cos(T)))
    cells += 1
    lo = hi
ok_all &= lt(a, 2 * (2 - 2 * I('0.001') ** 2 / 3))
R.ok(ok_all, 'also directly: 2(sin t/t + cos t) > a on %d cells covering [.001, 1.134] and on (0, .001]' % cells)

# first interval (0, .28]: S > 1 + .138 theta^2, Bernoulli, cos^2 >= 1 - theta^2
x2 = Fr(28, 100) ** 2
R.ok(x2 < Fr(104, 1000) / Fr(1104, 1000),
     '(0,.28]: (1 + 8(.138) th^2)(1 - th^2) - 1 = th^2(.104 - 1.104 th^2) > 0 since .28^2 < .104/1.104 (exact)')
R.ok(8 * Fr(138, 1000) == Fr(1104, 1000), '8(.138) = 1.104; S^8 >= (1 + .138 th^2)^8 >= 1 + 1.104 th^2 (Bernoulli)')
# angle bounds: tan phi = y/x <= a theta / (1 - a theta^2) on the whole interval
for (l_, r_, den, K) in (('0', '0.28', 4, 8), ('0.28', '0.44', 3, 6), ('0.44', '0.63', 2, 4)):
    T = I(l_, r_)
    xlow = 1 - a * T * T
    ratio = a * T / xlow
    if den == 2:
        bound = PI / 2
        cond = gt(xlow, 0)
        txt = 'x >= 1 - a theta^2 > 0 so phi < pi/2'
    else:
        bound = PI / den
        cond = gt(xlow, 0) and lt(atan(ratio), bound)
        txt = 'tan phi <= a theta/(1 - a theta^2) < tan(pi/%d), so phi < pi/%d' % (den, den)
    R.ok(cond, '[%s, %s]: %s' % (l_, r_, txt))
    R.ok(lt((K - 1) * bound + 2 * I(r_), 2 * PI),
         '[%s, %s]: (K - 1) phi + 2 theta < 2 pi with K = %d, so cos(theta + k phi) < cos theta for 3 <= k < K'
         % (l_, r_, K))
# S increasing on [.28, 1.134] (dS/dtheta = 2a(a theta - sin theta - theta cos theta) > 0)
mono = True
nc = 0
lo = mpf('0.28')
while lo < mpf('1.134'):
    hi = min(lo + mpf('0.01'), mpf('1.134'))
    T = iv.mpf([lo, hi])
    mono &= gt(2 * a * (a * T - iv.sin(T) - T * iv.cos(T)), 0)
    nc += 1
    lo = hi
R.ok(mono, 'dS/dtheta = 2a(a theta - sin theta - theta cos theta) > 0 on [.28, 1.134] (%d cells)' % nc)


def S_at(T):
    return 1 + a * T * (a * T - 2 * iv.sin(T))


for (l_, r_, K) in (('0.28', '0.44', 6), ('0.44', '0.63', 4), ('0.63', '1.134', 3)):
    j0, j1 = int(Fr(l_) * 1000), int(Fr(r_) * 1000)
    good = True
    worst = None
    for j in range(j0, j1):
        L, Rr = I(Fr(j, 1000)), I(Fr(j + 1, 1000))
        v = S_at(L) ** K * iv.cos(Rr) ** 2
        good &= gt(v, 1)
        worst = v if worst is None or v.a < worst.a else worst
    R.ok(good, 'cells [l, l+.001] of [%s, %s]: S(l)^%d cos^2(r) > 1 (%d cells; smallest lower end %s)'
         % (l_, r_, K, j1 - j0, mp.nstr(mpf(worst.a), 8)))
R.ok(lt(TH, I('1.134')), 'the cells reach 1.134 > theta_*, so (0, theta_*] is covered')

# test: Im z_k > 0 for k <= 200 on a grid (floating point)
af = float((mpf(a.a) + mpf(a.b)) / 2)
thf = float((mpf(TH.a) + mpf(TH.b)) / 2)
ts = np.linspace(1e-4, thf - 1e-6, 20001)
u = 1 - af * ts * np.sin(ts) + 1j * af * ts * np.cos(ts)
acc = np.zeros_like(u)
worst = np.inf
for k in range(1, 201):
    acc = acc - u ** (-k)
    worst = min(worst, acc.imag.min())
R.ok(worst > 0, 'test (floating point): Im z_k > 0 for 1 <= k <= 200 at 20001 angles in (0, theta_*) (min %.2e)' % worst)

# ------------------------------------------------------------------ 3. large angles
print('3. Large angles theta_* <= theta <= pi/2')
xs2, ys2 = sp.symbols('x y', real=True)
u_ = xs2 + sp.I * ys2
S_ = xs2 ** 2 + ys2 ** 2
z1 = -1 / u_
z2 = -1 / u_ - 1 / u_ ** 2
F1 = sp.simplify(sp.re(sp.expand_complex(z1)) - sp.im(sp.expand_complex(z1)))
F2 = sp.simplify(sp.re(sp.expand_complex(z2)) - sp.im(sp.expand_complex(z2)))
N_ = -xs2 - ys2
T_ = ys2 ** 2 - xs2 ** 2 - 2 * xs2 * ys2
R.ok(sp.simplify(F1 - N_ / S_) == 0 and sp.simplify(F2 - (N_ / S_ + T_ / S_ ** 2)) == 0,
     'F_1 = N/S and F_2 = F_1 + T/S^2 with N = -x - y, T = y^2 - x^2 - 2xy (exact)')
R.ok(sp.simplify(sp.im(sp.expand_complex(z1)) - ys2 / S_) == 0 and
     sp.simplify(sp.im(sp.expand_complex(z2)) - ys2 * (S_ + 2 * xs2) / S_ ** 2) == 0,
     'Im z_1 = y/S and Im z_2 = y(S + 2x)/S^2 (exact)')


def large(T):
    s, co = iv.sin(T), iv.cos(T)
    x = 1 - a * T * s
    y = a * T * co
    S = x * x + y * y
    xp = -a * (s + T * co)
    yp = a * (co - T * s)
    Sp = 2 * (x * xp + y * yp)
    N = -x - y
    Np = -xp - yp
    Tt = y * y - x * x - 2 * x * y
    Tp = 2 * y * yp - 2 * x * xp - 2 * (xp * y + x * yp)
    num1 = Np * S - N * Sp
    num2 = num1 * S + Tp * S - 2 * Tt * Sp
    F2 = N / S + Tt / (S * S)
    lin = I('0.4') * a * T - s + co
    return num1, num2, F2, lin, lin * lin * S ** 3


ONE2 = mpf('1.2')


def prove_large(lo, hi, depth=0):
    num1, num2, F2, lin, tail = large(iv.mpf([lo, hi]))
    good = (num1.a > 0 and (hi > ONE2 or num2.b < 0) and (lo < ONE2 or lt(F2, I('0.4')))
            and lin.a > 0 and tail.a > 2)
    if good:
        return 1
    if depth > 20:
        raise ArithmeticError('unresolved large-angle cell [%s, %s]' % (lo, hi))
    m = (lo + hi) / 2
    return prove_large(lo, m, depth + 1) + prove_large(m, hi, depth + 1)


top = mpf(PI.b) / 2     # upper end of an enclosure of pi/2: the last cell contains pi/2
acc_cells = 0
base = 0
for j in range(1133, 1571):
    lo = mpf(j) / 1000
    hi = min(mpf(j + 1) / 1000, top)
    acc_cells += prove_large(lo, hi)
    base += 1
R.ok(True, "F_1' > 0 on [1.133, pi/2], F_2' < 0 on [1.133, 1.2], F_2 < 2/5 on [1.2, pi/2], "
     "(2/5)a th - sin th + cos th > 0 and its square times S^3 > 2 on [1.133, pi/2] "
     "(%d base cells, printed 438; %d accepted after bisection)" % (base, acc_cells))
R.ok(lt(I('0.4'), 1 / C), '2/5 < 1/c')
R.ok(lt(I('1.133'), TH), 'theta_* > 1.133, so [theta_*, pi/2] is inside the certified range')

# ------------------------------------------------------------------ 4. endpoint identities
print('4. Endpoint identities')
cc = sp.symbols('c', positive=True)
w = sp.sqrt(1 + 2 * cc)
sin_th = (cc + 2) / (2 * w)          # defining equation: sin theta_* = (c+2)/(2 sqrt(1+2c))
x_ = 1 - w * sin_th                  # a theta_* = sqrt(1+2c), so x = 1 - a theta sin theta
y2_ = w ** 2 * (1 - sin_th ** 2)     # y^2 = (a theta)^2 cos^2 theta
S_e = sp.simplify(x_ ** 2 + y2_)
R.ok(sp.simplify(S_e - cc) == 0 and sp.simplify(S_e + 2 * x_) == 0,
     'at theta_*: S = c and S + 2x = 0 (exact, from sin theta_* = (c+2)/(2 sqrt(1+2c)), a theta_* = sqrt(1+2c))')
R.ok(sp.simplify(sp.re(sp.expand_complex(z2)) - (-xs2 / S_ + (ys2 ** 2 - xs2 ** 2) / S_ ** 2)) == 0,
     'Re z_2 = -x/S + (y^2 - x^2)/S^2 (exact)')
re_z2 = -x_ / S_e + (y2_ - x_ ** 2) / S_e ** 2
R.ok(sp.simplify(re_z2 - 1 / cc) == 0,
     'at theta_*: Im z_2 = y(S + 2x)/S^2 = 0 and Re z_2 = 1/S = 1/c (exact)')
R.ok(sp.simplify((1 - (2 * (1 + cc) / sp.pi) * sp.pi / 2) + cc) == 0,
     'at pi/2: x = 1 - a pi/2 = -c, y = 0, F_1 = -x/x^2 = 1/c (exact)')
# the same by intervals at the enclosures
s_ = iv.sin(TH)
xI = 1 - a * TH * s_
yI = a * TH * iv.cos(TH)
SI = xI * xI + yI * yI
uI_re, uI_im = xI, yI
inv_re, inv_im = xI / SI, -yI / SI
z2_re = -inv_re - (inv_re * inv_re - inv_im * inv_im)
z2_im = -inv_im - 2 * inv_re * inv_im
R.ok(0 in (SI + 2 * xI) and 0 in (SI - C) and 0 in (z2_re - 1 / C) and 0 in z2_im,
     'interval containment at the enclosure of theta_*: S + 2x, S - c, z_2 - 1/c contain 0 (widths %s, %s, %s)'
     % tuple(mp.nstr(mpf(v.b) - mpf(v.a), 2) for v in (SI + 2 * xI, SI - C, z2_re - 1 / C)))
ll = sp.Symbol('l')
R.ok(sp.expand(-ll * (ll ** 2 - (cc + 2) * ll + 1 + 2 * cc) - ((cc - ll) * (1 - ll) ** 2 - cc)) == 0 and
     sp.expand(ll * (ll - 1 - cc) - ((cc - ll) * (1 - ll) - cc)) == 0,
     '(c - l)(1 - l)^2 - c = -l (l^2 - (c+2) l + (1+2c)) and (c - l)(1 - l) - c = l(l - 1 - c) (exact): '
     'three-state and two-state cycle modes')
lag3 = asin((C + 2) / (2 * iv.sqrt(1 + 2 * C))) / iv.sqrt(1 + 2 * C)
lag2 = (PI / 2) / (1 + C)
R.ok(0 in (lag3 - H) and 0 in (lag2 - H),
     'the lag of the three-cycle roots, asin(Re/|l|)/|l| with |l| = sqrt(1+2c), and of the real mode 1+c contain H')

# ------------------------------------------------------------------ 5. tests with economies
print('5. Tests (floating point)')
cf, Hf = float((mpf(C.a) + mpf(C.b)) / 2), float((mpf(H.a) + mpf(H.b)) / 2)


def lag_min(g, P):
    M = np.diag(g) @ (np.eye(len(g)) - P)
    ev = np.linalg.eigvals(M)
    lags = [(np.pi / 2 - abs(np.angle(l))) / abs(l) for l in ev if abs(l) > 1e-9]
    return min(lags) if lags else np.inf


rng = np.random.default_rng(20261218)
dev = 0.0
for n in range(3, 9):
    for rep in range(50):
        P = np.zeros((n, n)); wv = rng.random(n - 1) + .1; P[0, 1:] = wv / wv.sum(); P[1:, 0] = 1
        dev = max(dev, abs(lag_min([cf] + [1] * (n - 1), P) - Hf))
        k1 = int(rng.integers(1, n - 1))
        L1, L2 = list(range(1, 1 + k1)), list(range(1 + k1, n))
        P = np.zeros((n, n)); wv = rng.random(k1) + .1; P[0, L1] = wv / wv.sum()
        for i in L1:
            wv = rng.random(len(L2)) + .1; P[i, L2] = wv / wv.sum()
        for i in L2:
            P[i, 0] = 1
        dev = max(dev, abs(lag_min([cf] + [1] * (n - 1), P) - Hf))
R.ok(dev < 1e-10, 'test: layered witnesses (real mode and two layers), n = 3..8, attain H (max deviation %.1e)' % dev)
worst = np.inf
for rep in range(30000):
    n = int(rng.integers(3, 9))
    P = rng.random((n, n)) ** rng.choice([1, 4, 12])
    P = P * (rng.random((n, n)) < rng.uniform(.2, 1)) + 1e-12
    P = P / P.sum(1, keepdims=True)
    worst = min(worst, lag_min([cf] + [1] * (n - 1), P) / Hf)
R.ok(worst >= 1 - 1e-9, 'test: 30000 random split economies, n = 3..8: min lag/H = %.10f' % worst)
from scipy.optimize import minimize  # noqa: E402
best = np.inf
for n in (3, 4, 5):
    for rep in range(40):
        def obj(v, n=n):
            v = np.clip(v, -40, 40)
            Pm = np.exp(v.reshape(n, n)); Pm /= Pm.sum(1, keepdims=True)
            return lag_min([cf] + [1] * (n - 1), Pm)
        r = minimize(obj, rng.normal(size=n * n) * 3, method='Nelder-Mead',
                     options={'maxiter': 4000, 'xatol': 1e-10, 'fatol': 1e-12})
        best = min(best, r.fun / Hf)
R.ok(best >= 1 - 1e-9, 'test: local minimisation of the lag from 120 starts (n = 3, 4, 5): min lag/H = %.10f' % best)

R.finish()
