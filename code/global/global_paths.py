"""Section 8: global paths, independent delays (Theorem 8.1), misrouting, and the two counterexamples.

Checks
 8.1  G = (delta/2)[I - (I + 4D(I-A)/delta)^(1/2)] satisfies G^2 - delta G = delta D(I-A), has
      nonnegative off-diagonal entries, l^T G = 0 and a stable tangent spectrum (300 random economies;
      floating point, a test). Boundary escape: an old history near a vertex drives a quote below zero
      within half a lag (exact for the constant old history used).
 8.2  Theorem 8.1: the inequality x - (a/sin a) sin x >= (1 - a cot a) sin(x - a) for x in [0, 40]
      and 1 - a cot a >= 0, a = pi/n, n = 2..29 (grid, 30 digits); Re<v, Lv> >= ||Lv||^2/2 and
      |arg<v, Lv>| <= pi/2 - pi/n in the stationary inner product (3000 random cases); the n-cycle mode
      gives pi/(2n sin(pi/n)) (exactly: m = 2 sin(pi/n), theta = pi/n); 400 random economies with
      different two-point age laws whose largest mean is below the bound have no imaginary root
      (smallest singular value on a frequency grid; a test).
 8.3  Misrouting: restoring eigenvalue 1 - 2b; forward right half-plane count 1 below b = 1/2 and
      2 above (a test).
 8.4  Spillover example (b = 33/50, delta = 1): S is invertible and doubly stochastic; its restoring mode
      is .01 - i 33 sqrt3/100 (exact); .9563 < a beta/omega < .9564 < .9592 < H_1 < .9593 by outward-
      rounded interval arithmetic (code/lib/intervals.py), with 0 < a < 1; the printed common mean
      .957796175240 is the midpoint of the two enclosed values (interval).
 8.5  Existence example: rho = |1 - lambda| < 1 (m < 2 sin theta); power sums of (1, mu/c, conj, rho/c,
      rho/c) are >= 1 for k < 400 at c = (rho + 1)/2 (a test); w/delta = 1 and gamma = 3pi/10 (exact);
      the real modes 1 - rho and 1 have t < 5/2 and larger lags; (pi/2 + arctan(5/2))/(5/2) > 3pi/10,
      1 + g + (2g - 1)cos g - 3 sin g > 0 at g = 3pi/10 and the decimal bounds .942, .884, .587, .810
      (interval); 1 + .942 + .884 x .587 - 3 x .810 > 0 (exact); the derivative identity
      sqrt2 (1 - cos g) E'(1) = 1 + g + (2g - 1) cos g - 3 sin g (15 values, 30 digits).

Run from the folder final:  python3 -I -B code/global/global_paths.py
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, PI, Report, atan, gt, iv, lt, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402

mp.mp.dps = 30
iv.dps = 50
PI = iv.pi
R = Report()


def in_cell(x, text):
    dec = len(text.split('.')[1]) if '.' in text else 0
    half = Fr(5, 10**(dec + 1))
    p = Fr(text)
    return gt(x, I(p - half)) and lt(x, I(p + half))


rng = np.random.default_rng(35)

# ---------------------------------------------------------------- 8.1
bad = 0
for trial in range(300):
    n = int(rng.integers(2, 7))
    A = rng.random((n, n)) * (rng.random((n, n)) < 0.6) + 0.02 * np.roll(np.eye(n), 1, axis=0)
    A /= A.sum(axis=0, keepdims=True)
    g = rng.random(n) + 0.1
    g *= n / g.sum()
    d = float(10 ** rng.uniform(-1.5, 1.5))
    M = np.diag(g) @ (np.eye(n) - A)
    G = np.real_if_close((d / 2) * (np.eye(n) - sla.sqrtm(np.eye(n) + 4 * M / d)), tol=1e6)
    if np.max(np.abs(G @ G - d * G - d * M)) > 1e-8 * (1 + d * d):
        bad += 1
    if (G - np.diag(np.diag(G))).min() < -1e-10:
        bad += 1
    if np.max(np.abs((1 / g) @ G)) > 1e-9 * (1 + d):
        bad += 1
    if max(e.real for e in sorted(np.linalg.eigvals(G), key=abs)[1:]) >= 0:
        bad += 1
R.ok(bad == 0, 'Section 8.1: G^2 - delta G = delta D(I-A), G has nonnegative off-diagonals, l^T G = 0, stable '
     'tangent spectrum (test, 300 random economies)')
tau = Fr(3, 10)
Acyc = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
yold = [Fr(98, 100), Fr(1, 100), Fr(1, 100)]
b_old = [sum(Fr(Acyc[i][j]) * yold[j] for j in range(3)) - yold[i] for i in range(3)]
cc = -b_old[0] * Fr(99, 100)
y0 = cc * tau / 4
R.ok(b_old[0] < 0 and y0 + (tau / 2) * b_old[0] < 0,
     'Section 8.1: boundary escape - with g_1 b_1 = %s < 0 held for half a lag, the quote %s reaches zero (exact)'
     % (b_old[0], y0))

# ---------------------------------------------------------------- 8.2 Theorem 8.1
bad = 0
for n in range(2, 30):
    al = mp.pi / n
    for x in mp.linspace(0, 40, 2000):
        if x - al / mp.sin(al) * mp.sin(x) < (1 - al * mp.cot(al)) * mp.sin(x - al) - mp.mpf(10)**-25:
            bad += 1
    if 1 - al * mp.cot(al) < 0:
        bad += 1
R.ok(bad == 0, 'Theorem 8.1 proof: x - (a/sin a) sin x >= (1 - a cot a) sin(x - a) on [0, 40], 1 - a cot a >= 0 '
     '(a = pi/n, n = 2..29; grid)')


def stationary(W):
    ev, V = np.linalg.eig(W.T)
    p = np.real(V[:, np.argmin(abs(ev - 1))])
    return p / p.sum()


bad = 0
for trial in range(3000):
    n = int(rng.integers(2, 8))
    W = rng.random((n, n)) * (rng.random((n, n)) < 0.5) + 0.01 * np.roll(np.eye(n), 1, axis=1)
    W /= W.sum(axis=1, keepdims=True)
    p0 = stationary(W)
    v = rng.normal(size=n) + 1j * rng.normal(size=n)
    w = v - W @ v
    form = np.sum(p0 * np.conj(v) * w)
    if form.real < np.sum(p0 * abs(w)**2) / 2 - 1e-12 or abs(np.angle(form)) > np.pi / 2 - np.pi / n + 1e-9:
        bad += 1
R.ok(bad == 0, 'Theorem 8.1 proof: Re<v, Lv> >= ||Lv||^2/2 and |arg<v, Lv>| <= pi/2 - pi/n (test, 3000 random)')
bad = 0
for n in range(2, 40):
    lam = 1 - mp.exp(2j * mp.pi / n)
    if abs((mp.pi / 2 - abs(mp.arg(lam))) / abs(lam) - mp.pi / (2 * n * mp.sin(mp.pi / n))) > mp.mpf(10)**-25:
        bad += 1
R.ok(bad == 0, 'Theorem 8.1: the n-cycle mode 1 - e^(2 pi i/n) gives pi/(2n sin(pi/n)) (n = 2..39)')
bad = 0
closest = 1e9
for trial in range(400):
    n = int(rng.integers(2, 5))
    if rng.random() < 0.3:
        W = np.roll(np.eye(n), 1, axis=1) * 0.97 + 0.03 / n
    else:
        W = rng.random((n, n)) * (rng.random((n, n)) < 0.6) + 0.02 * np.roll(np.eye(n), 1, axis=1)
        W /= W.sum(axis=1, keepdims=True)
    L = np.eye(n) - W
    bound = np.pi / (2 * n * np.sin(np.pi / n))
    laws = []
    for i in range(n):
        mean = bound * rng.uniform(0.5, 0.999)
        a2 = rng.uniform(0.05, 1)
        laws.append((a2, mean / a2))
    sig = 1e9
    for om in np.linspace(1e-3, 2.5, 1500):
        k = np.array([(1 - a2) + a2 * np.exp(-1j * om * x2) for (a2, x2) in laws])
        sig = min(sig, np.linalg.svd(1j * om * np.eye(n) + np.diag(k) @ L, compute_uv=False)[-1])
    closest = min(closest, sig)
    if sig < 1e-6:
        bad += 1
R.ok(bad == 0, 'Theorem 8.1: no imaginary root below the bound in 400 random economies with different age laws '
     '(smallest singular value seen %.2e; test)' % closest)

# ---------------------------------------------------------------- 8.3 misrouting
bad = 0
for bfr in (0.1, 0.3, 0.49, 0.51, 0.7):
    S = (1 - bfr) * np.eye(3) + bfr * np.eye(3)[[1, 0, 2]]
    if abs(sorted(np.linalg.eigvals(S).real)[0] - (1 - 2 * bfr)) > 1e-12:
        bad += 1
    for d in (0.5, 1.0, 3.0):
        n_rhp = sum(r.real > 0 for r in np.roots([1, -d, -d * (1 - 2 * bfr)]))
        if n_rhp != (1 if bfr < 0.5 else 2):
            bad += 1
R.ok(bad == 0, 'Section 8.3: restoring eigenvalue 1 - 2b; forward right half-plane count 1 below b = 1/2, 2 above')

# ---------------------------------------------------------------- 8.4 spillover example
bq = mp.mpf(33) / 50
lam = (1 - bq) + bq * mp.conj(mp.exp(2j * mp.pi / 3))
R.ok(abs(lam - (mp.mpf('0.01') - 1j * 33 * mp.sqrt(3) / 100)) < mp.mpf(10)**-25,
     'Section 8.4: S = (1-b)I + bC has the mode .01 - i 33 sqrt3/100 on the zero-sum plane (b = 33/50)')
Snp = 0.34 * np.eye(3) + 0.66 * np.roll(np.eye(3), 1, axis=0)
R.ok(abs(np.linalg.det(Snp)) > 1e-3 and np.allclose(Snp.sum(0), 1) and np.allclose(Snp.sum(1), 1),
     'Section 8.4: S is invertible and doubly stochastic')
Re_, Im_ = I('0.01'), 33 * iv.sqrt(3) / 100
m = iv.sqrt(Re_**2 + Im_**2)
th = atan(Re_ / Im_)
w = iv.sqrt((iv.sqrt(1 + 4 * m**2) - 1) / 2)
om = I('0.98') * w
zr = (om / m) * (iv.cos(th) - om * iv.sin(th))     # z = (omega/m) e^{i theta}(1 + i omega), delta = 1
zi = (om / m) * (iv.sin(th) + om * iv.cos(th))
a = ((1 - zr)**2 + zi**2) / (2 * (1 - zr))
beta = 2 * atan((1 - zr) / zi)
mixed = a * beta / om
H1 = (th + atan(w)) / w
R.ok(gt(mixed, I('0.9563')) and lt(mixed, I('0.9564')) and gt(H1, I('0.9592')) and lt(H1, I('0.9593'))
     and gt(a, 0) and lt(a, 1) and gt(zi, 0) and gt(1 - zr, 0),
     'Section 8.4: .9563 < a beta/omega = %s < .9564 < .9592 < H_1 = %s < .9593, 0 < a < 1 (interval)'
     % (istr(mixed, 12), istr(H1, 12)))
mid = (mixed + H1) / 2
R.ok(in_cell(mid, '.957796175240'),
     'Section 10: the common mean .957796175240 is the midpoint %s of the two values (interval)' % istr(mid, 14))

# ---------------------------------------------------------------- 8.5 existence example
th5 = mp.pi / 20
m5 = mp.mpf(1) / 4
lam5 = m5 * mp.exp(1j * (th5 - mp.pi / 2))
mu = 1 - lam5
rho = abs(mu)
dl5 = m5 / mp.sqrt(2)
R.ok(rho < 1 and lt(I(1) / 4, 2 * iv.sin(PI / 20)), 'Section 8.5: m = 1/4 < 2 sin(pi/20), so rho = |1 - lambda| = %s < 1'
     % mp.nstr(rho, 10))
cc5 = (rho + 1) / 2
R.ok(all(1 + 2 * mp.re((mu / cc5)**k) + 2 * (rho / cc5)**k >= 1 for k in range(1, 400)),
     'Section 8.5: power sums of (1, mu/c, conj, rho/c, rho/c) are >= 1 for k = 1..399, c = (rho + 1)/2 (test)')
wv = mp.sqrt(dl5**2 * (mp.sqrt(1 + 4 * m5**2 / dl5**2) - 1) / 2)
R.ok(abs(wv / dl5 - 1) < mp.mpf(10)**-25 and abs(th5 + mp.atan(wv / dl5) - 3 * mp.pi / 10) < mp.mpf(10)**-25,
     'Section 8.5: w/delta = 1 and gamma = pi/20 + pi/4 = 3 pi/10 (exact: delta sqrt2 = m)')
Hpair = (th5 + mp.pi / 4) / wv
for mr in (1 - rho, mp.mpf(1)):
    wr = mp.sqrt(dl5**2 * (mp.sqrt(1 + 4 * mr**2 / dl5**2) - 1) / 2)
    Hr = (mp.pi / 2 + mp.atan(wr / dl5)) / wr
    R.ok(wr / dl5 < 2.5 and Hr > Hpair, 'Section 8.5: real mode %s has t = %s < 5/2 and lag %s > pair lag %s'
         % (mp.nstr(mr, 6), mp.nstr(wr / dl5, 6), mp.nstr(Hr, 6), mp.nstr(Hpair, 6)))
R.ok(gt((PI / 2 + atan(I('2.5'))) / I('2.5'), 3 * PI / 10), 'Section 8.5: (pi/2 + arctan(5/2))/(5/2) > 3 pi/10 (interval)')
G3 = 3 * PI / 10
expr = 1 + G3 + (2 * G3 - 1) * iv.cos(G3) - 3 * iv.sin(G3)
R.ok(gt(expr, 0), 'Section 8.5: 1 + g + (2g - 1) cos g - 3 sin g = %s > 0 at g = 3pi/10 (interval)' % istr(expr, 6))
R.ok(gt(G3, I('0.942')) and gt(2 * G3 - 1, I('0.884')) and gt(iv.cos(G3), I('0.587')) and lt(iv.sin(G3), I('0.810'))
     and 1 + Fr('0.942') + Fr('0.884') * Fr('0.587') - 3 * Fr('0.810') > 0,
     'Section 8.5: g > .942, 2g - 1 > .884, cos g > .587, sin g < .810 (interval) and 1 + .942 + .884 x .587 - 3 x .810 '
     '= %s > 0 (exact)' % (1 + Fr('0.942') + Fr('0.884') * Fr('0.587') - 3 * Fr('0.810')))
bad = 0
for gg in mp.linspace(mp.mpf('0.8'), mp.mpf('1.5'), 15):
    thv = gg - mp.pi / 4
    A_ = (mp.sin(gg) - gg * mp.cos(gg)) / (1 - mp.cos(gg))
    B_ = gg * mp.cot(gg / 2) - 1
    Ep = A_ * (mp.sin(thv) - mp.sqrt(2)) + B_ * mp.cos(thv)     # derivative of the Theorem 4.1 bound at t0 = 1
    if abs(mp.sqrt(2) * (1 - mp.cos(gg)) * Ep - (1 + gg + (2 * gg - 1) * mp.cos(gg) - 3 * mp.sin(gg))) > mp.mpf(10)**-25:
        bad += 1
R.ok(bad == 0, "Section 8.5: sqrt2 (1 - cos g) E'(1) = 1 + g + (2g - 1) cos g - 3 sin g (15 values, 30 digits)")

R.finish()
