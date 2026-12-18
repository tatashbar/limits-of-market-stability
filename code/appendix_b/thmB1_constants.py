"""Theorem B.1: the certified constants H_k, t_k, u_k, a_k, R_k (k = 9, 10), the analytic tail bounds of
the certificate, and tests with economies.

Statement checked (numbers of the paper): Theorem B.1 (table of H_k, a_k, R_k with the stated error bounds),
equation (16) and the subsections "Removing the infinite tails" and "Defining the constants".

What is proved (rigorous):
  1. Enclosures (module code/lib/split_constants.py, which verifies the tangency conditions of the text
     on a t-box of width about 1.4e-17 and an h-box of width about 7.9e-31, the sign change of Z across a
     u-box of width about 1e-28, and evaluates a_k = -1/Re S_k and R_k = ((u_k/H_k)^2 - 1)/2 over the
     boxes). Compared here with the printed table (centres and error bounds 2e-16, 1e-7, 1e-9), the printed
     centres of t_k and u_k (radius 1e-11), the printed h-range (centre +- 1e-16) and the printed critical
     modes (1e-7 per component). Also .4836 < H_k < .494607, a_k < R_k, H_k(R_k + 1) < pi/2 (real modes
     are at most r + 1 <= R_k + 1, so their lag pi/(2 lambda) exceeds H_k), pi/10 > .314.
  2. Tail bounds for every h in [.4836, .494607] (intervals over the whole h-range):
     U > 1 + .044 t^2 + .63 t^4 on (0, 1] (coefficients 1/h^2 - 2/h > .044 and 19/(60h) > .63, from
     sin t < t - t^3/6 + t^5/120 and t^6 <= t^4); Bernoulli for j >= 25 (25(.044) >= 1, 25(.63) >= 2);
     (1 + x + 2x^2)(1 - x/2)^2 - 1 = x^2 (x - 1)(x - 5/2)/2 >= 0 on [0, 1] (exact, sympy) and
     cos t >= 1 - t^2/2 > 0 on [0, 1] (alternating series), so U^j > sec^2 t and G_j < 1;
     U > 1.29^2 on [1, pi/2] (bisected cells), m < 3.25, 3.25/1.29 < 3, 1.29^(-j)(1 + 3j) < 1 for j >= 25
     (exact: true at 25 and decreasing); for 0 < t <= .1: tan(phi) = md/(1 - ms) < tan(.212),
     24(.212) + 2(.1) < 2 pi, and Z >= 3 - 4ms > 0.
What is floating point (tests): the home-share witnesses for r = a_k, 2.007, R_k (n = 10, 11, 14) have
lag H_k; random split economies with a_k <= r <= R_k never go below H_k; the sector bound
|arg lambda| <= pi/2 - pi/n on random economies. Seeds fixed.

Rounding: mpmath `iv` at 50 digits via code/lib/intervals.py (outward); exact rationals by
fractions.Fraction; exact algebra by sympy.

Run from the folder `final`:  python3 -I -B code/appendix_b/thmB1_constants.py      (about 5 seconds)
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, PI, Report, atan, lt, gt, s as show  # noqa: E402
from split_constants import enclose_split  # noqa: E402

R = Report()
iv.dps = 50
mp.dps = 50


def inside(x, centre, rad):
    """x (interval) lies in the open interval (centre - rad, centre + rad), all decimal inputs exact."""
    return gt(x, I(centre) - I(rad)) and lt(x, I(centre) + I(rad))


def width(x):
    return mp.nstr(mpf(x.b) - mpf(x.a), 2)


printed = {9: dict(H='0.49460636401255504', a='2.00020051', R='2.009738056', t='0.32210471155015699',
                   u='1.10812536476317707', lr='0.20615721', li='0.61774229'),
           10: dict(H='0.49455280777273484', a='2.00276703', R='2.010737075', t='0.29217253643925790',
                    u='1.10822587914183828', lr='0.17016472', li='0.56574418')}
print('1. Certified constants')
KK = {}
for k in (9, 10):
    K = enclose_split(k)
    KK[k] = K
    p = printed[k]
    print('     k = %d:' % k)
    for key in ('H', 't', 'u', 'a', 'R', 'lam_re', 'lam_im'):
        x = K[key]
        print('       %-6s [%s, %s]  width %s' % (key, mp.nstr(mpf(x.a), 34), mp.nstr(mpf(x.b), 34), width(x)))
    R.ok(inside(K['H'], p['H'], '2e-16'), 'k = %d: |H_k - %s| < 2e-16 (printed error bound)' % (k, p['H']))
    R.ok(inside(K['H'], p['H'], '1e-16'), 'k = %d: the h-box lies in the printed range %s +- 1e-16' % (k, p['H']))
    R.ok(inside(K['a'], p['a'], '1e-7'), 'k = %d: |a_k - %s| < 1e-7' % (k, p['a']))
    R.ok(inside(K['R'], p['R'], '1e-9'), 'k = %d: |R_k - %s| < 1e-9' % (k, p['R']))
    R.ok(inside(K['t'], p['t'], '1e-11'), 'k = %d: the t-box lies within 1e-11 of the printed centre %s' % (k, p['t']))
    R.ok(inside(K['u'], p['u'], '1e-11'), 'k = %d: the u-box lies within 1e-11 of the printed centre %s' % (k, p['u']))
    R.ok(inside(K['lam_re'], p['lr'], '1e-7') and inside(K['lam_im'], p['li'], '1e-7'),
         'k = %d: critical mode within 1e-7 of %s + %si in each component' % (k, p['lr'], p['li']))
    R.ok(gt(K['H'], I('0.4836')) and lt(K['H'], I('0.494607')), 'k = %d: .4836 < H_k < .494607' % k)
    R.ok(lt(K['a'], K['R']), 'k = %d: a_k < R_k' % k)
    R.ok(lt(K['H'] * (K['R'] + 1), PI / 2), 'k = %d: H_k (R_k + 1) < pi/2: real modes (at most r + 1) are safe' % k)
    R.ok(0 in (K['R'] - K['R_check']), 'k = %d: R_k = -1/Re S_2(u_k, H_k) (interval overlap)' % k)
R.ok(lt(I('0.314'), PI / 10), 'pi/10 > .314 (sector bound t >= pi/n for n = 10)')

# ------------------------------------------------------------------ 2. tails
print('2. Removing the infinite tails (every h in [.4836, .494607])')
Hr = I('0.4836', '0.494607')
c2 = (1 - 2 * Hr) / Hr ** 2      # = 1/h^2 - 2/h, written without repeated h so that the interval is sharp
c4 = 1 / (3 * Hr) - 1 / (60 * Hr)
R.ok(gt(c2, I('0.044')), '1/h^2 - 2/h > .044: %s' % show(c2, 6))
R.ok(gt(c4, I('0.63')), '1/(3h) - 1/(60h) = 19/(60h) > .63: %s' % show(c4, 6))
t_, h_ = sp.symbols('t h', positive=True)
Upoly = 1 + (t_ / h_) ** 2 - 2 * (t_ / h_) * (t_ - t_ ** 3 / 6 + t_ ** 5 / 120)
R.ok(sp.expand(Upoly - (1 + t_ ** 2 * (1 / h_ ** 2 - 2 / h_) + t_ ** 4 / (3 * h_) - t_ ** 6 / (60 * h_))) == 0,
     'with sin t < t - t^3/6 + t^5/120: U > 1 + t^2(1/h^2 - 2/h) + t^4/(3h) - t^6/(60h) >= 1 + .044t^2 + .63t^4 on (0,1] (exact)')
R.ok(25 * Fr('0.044') >= 1 and 25 * Fr('0.63') >= 2, 'Bernoulli: U^j >= U^25 > 1 + 25(.044 t^2 + .63 t^4) >= 1 + t^2 + 2t^4 (j >= 25)')
x_ = sp.symbols('x')
R.ok(sp.expand((1 + x_ + 2 * x_ ** 2) * (1 - x_ / 2) ** 2 - 1 - x_ ** 2 * (x_ - 1) * (x_ - sp.Rational(5, 2)) / 2) == 0,
     '(1 + x + 2x^2)(1 - x/2)^2 - 1 = x^2 (x - 1)(x - 5/2)/2 >= 0 on [0,1] (exact): 1 + t^2 + 2t^4 >= (1 - t^2/2)^(-2)')
R.ok(gt(1 - I(1) / 2, 0), 'cos t >= 1 - t^2/2 > 0 on [0,1] (alternating series), so (1 - t^2/2)^(-2) >= sec^2 t and G_j <= sec t |z|^(-j) < 1')
# |z| > 1.29 on [1, pi/2] (cells), m < 3.25
cells = 0
okz = okm = True
lo = mpf(1)
top = mpf(PI.b) / 2
hmax = I('0.494607')
while lo < top:
    hi = min(lo + mpf('0.001'), top)
    T = iv.mpf([lo, hi])
    okm &= gt(T / Hr - iv.sin(T), 0)            # dU/dm = 2(m - sin t) > 0: U decreases in h
    m = T / hmax
    okz &= gt(1 + m * (m - 2 * iv.sin(T)), I('1.29') ** 2)
    cells += 1
    lo = hi
R.ok(okm, 'm - sin t > 0 on [1, pi/2] for every h in the range, so U = 1 + m^2 - 2m sin t decreases in h')
R.ok(okz, 'U(t, .494607) > 1.29^2 on [1, pi/2] (%d cells), hence |z| > 1.29 for every h <= .494607' % cells)
R.ok(lt(PI / 2 / I('0.4836'), I('3.25')), 'm = t/h < (pi/2)/.4836 < 3.25')
R.ok(Fr(325, 100) / Fr(129, 100) < 3, '3.25/1.29 < 3: |G_j| <= |z|^(-j)(1 + j m s/|z|) < 1.29^(-j)(1 + 3j)')
R.ok(Fr(129, 100) ** 25 > 1 + 3 * 25, '1.29^(-25)(1 + 3*25) < 1 (exact)')
jj = sp.symbols('j')
R.ok(sp.expand(sp.Rational(129, 100) * (1 + 3 * jj) - (4 + 3 * jj) - (sp.Rational(87, 100) * jj - sp.Rational(271, 100))) == 0
     and Fr(87, 100) * 4 > Fr(271, 100),
     '1.29(1 + 3j) - (1 + 3(j + 1)) = .87j - 2.71 > 0 for j >= 4 (exact): 1.29^(-j)(1 + 3j) decreases, < 1 for all j >= 25')
T = I('0', '0.1')
m = T / Hr
tanphi = m * iv.cos(T) / (1 - m * iv.sin(T))
R.ok(gt(1 - m * iv.sin(T), 0) and lt(atan(tanphi), I('0.212')), '0 < t <= .1: phi = atan(md/(1 - ms)) < .212: %s' % show(atan(tanphi), 6))
R.ok(lt(24 * I('0.212') + 2 * I('0.1'), 2 * PI), '24(.212) + 2(.1) < 2 pi: G_j = |z|^(-j) cos(t + j phi)/d < 1 for 3 <= j <= 24')
R.ok(gt(3 - 4 * m * iv.sin(T), 0), '0 < t <= .1: Z >= 3 - 4ms > 0')

# ------------------------------------------------------------------ 3. tests
print('3. Tests (floating point)')


def lags(g, P):
    M = np.diag(g) @ (np.eye(len(g)) - P)
    ev = np.linalg.eigvals(M)
    return [(np.pi / 2 - abs(np.angle(l))) / abs(l) for l in ev if abs(l) > 1e-9]


def midf(x):
    return float((mpf(x.a) + mpf(x.b)) / 2)


rng = np.random.default_rng(7)
for n, k in ((10, 9), (11, 10), (14, 10)):
    H, a, Rk = midf(KK[k]['H']), midf(KK[k]['a']), midf(KK[k]['R'])
    dev = 0.0
    for r in (a, 2.007, Rk):
        P = np.eye(n)
        for i in range(k + 1):
            P[i] = 0
            P[i, (i + 1) % (k + 1)] = 1
        P[0, 0] = 1 - a / r
        P[0, 1] = a / r
        for e in range(k + 1, n):     # duplicate slow good 1
            P[e] = P[1]
        if n > k + 1:
            P[0, 1] = a / r / (n - k)
            P[0, k + 1:] = a / r / (n - k)
        dev = max(dev, abs(min(lags([r] + [1] * (n - 1), P)) - H))
    R.ok(dev < 1e-9, 'test n = %d: home-share witnesses (r = a_k, 2.007, R_k) have lag H_k (max deviation %.1e)' % (n, dev))
    worst = np.inf
    for rep in range(4000):
        r = rng.uniform(a, Rk)
        P = rng.random((n, n)) ** rng.choice([1, 6, 20])
        P = P / P.sum(1, keepdims=True)
        worst = min(worst, min(lags([r] + [1] * (n - 1), P)) / H)
    R.ok(worst >= 1 - 1e-9, 'test n = %d: 4000 random split economies, a_k <= r <= R_k: min lag/H_k = %.6f' % (n, worst))
worst = np.inf
for rep in range(3000):
    n = int(rng.integers(2, 12))
    P = rng.random((n, n)) ** 8
    P /= P.sum(1, keepdims=True)
    g = rng.random(n) * 3 + .1
    for l in np.linalg.eigvals(np.diag(g) @ (np.eye(n) - P)):
        if abs(l) > 1e-9:
            worst = min(worst, (np.pi / 2 - np.pi / n) - abs(np.angle(l)))
R.ok(worst > -1e-9, 'test: sector bound |arg lambda| <= pi/2 - pi/n on 3000 random economies (min slack %.2e)' % worst)

R.finish()
