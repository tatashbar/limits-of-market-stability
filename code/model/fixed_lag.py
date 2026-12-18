"""Sections 2 and 3: the price system and the fixed-lag test (Theorem 3.1).

Checks
 1. Section 2.1: for x' = -a x(t - tau) the crossing frequency is a, the crossing lag pi/(2a), and
    Re[(ds/dtau)^(-1)] = 1/a^2 at the crossing (symbolic, sympy).
 2. Section 2.2, equation (1): b = (A - I) y, Walras' law y^T z = 0, off-diagonal derivative A_ij/y_i,
    own log derivative A_ii - (Ay)_i/y_i, which equals -(1 - A_ii) at the clearing vector
    (symbolic, three goods, column-stochastic A).
 3. Section 2.3: the Euler-Lagrange equation of the setter's problem (2) at q = y_i gives
    y'' - delta y' = -delta g B, and the velocity formula (3) solves it (symbolic).
 4. Section 2.3: D(I - A) has a simple zero along p*, its other eigenvalues have positive real
    parts, and l^T D(I - A) = 0 for l_i = 1/g_i (300 random irreducible economies, floating point).
 5. Section 3 (proof of Theorem 3.1): the inverse crossing derivatives -1/s^2 - tau/s (M) and
    -[1/s + 1/(s - delta) + tau]/s (F), with real parts 1/w^2 and 1/w^2 + 1/(delta^2 + w^2) on the
    imaginary axis (symbolic).
 6. Equation (5) and Theorem 3.1 on 200 random modes (mpmath, 30 digits): at the lag H_delta the
    characteristic factor of the mode or of its conjugate has the root i w; a two-point law with
    all ages below H_delta has no root on the sampled imaginary segment (0, w]; and
    T_delta > T_infinity. H_delta decreases in m and increases in theta (500 random pairs).
 7. Proof of Theorem 3.1: at zero lag the forward factor has one root with real part above delta
    (500 random modes).
Items 1, 2, 3 and 5 are exact symbolic identities; items 4, 6 and 7 are floating-point tests with
fixed seeds.

Run from the folder final:  python3 -I -B code/model/fixed_lag.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import Report  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

mp.mp.dps = 30
R = Report()

# ---------------------------------------------------------------- 1. Section 2.1
s, tau, a = sp.symbols('s tau a')
w = sp.Symbol('w', positive=True)
ap = sp.Symbol('a', positive=True)
Fs = s + a * sp.exp(-s * tau)
inv = sp.simplify((-sp.diff(Fs, s) / sp.diff(Fs, tau)).subs(a, -s * sp.exp(s * tau)))
re_at = sp.simplify(sp.re(sp.expand_complex(inv.subs(s, sp.I * ap).subs(tau, sp.pi / (2 * ap)))))
root_ok = sp.simplify(sp.expand_complex((sp.I * ap + ap * sp.exp(-sp.I * ap * sp.pi / (2 * ap))))) == 0
R.ok(root_ok and sp.simplify(re_at - 1 / ap**2) == 0,
     'Section 2.1: s = i a solves s + a exp(-s tau) = 0 at a tau = pi/2, and Re[(ds/dtau)^-1] = 1/a^2 there')

# ---------------------------------------------------------------- 2. Section 2.2
n = 3
Asym = sp.Matrix(n, n, lambda i, j: sp.Symbol('a%d%d' % (i, j), positive=True))
y = sp.Matrix(sp.symbols('y0:3', positive=True))
Ac = Asym.subs({Asym[2, j]: 1 - Asym[0, j] - Asym[1, j] for j in range(n)})
z = sp.Matrix([(Ac * y)[i] / y[i] - 1 for i in range(n)])
b = sp.Matrix([y[i] * z[i] for i in range(n)])
R.ok(sp.simplify(b - (Ac - sp.eye(n)) * y) == sp.zeros(n, 1), 'equation (1): b(y) = (A - I) y')
R.ok(sp.simplify((y.T * z)[0]) == 0, "equation (1): Walras' law y^T z(y) = 0")
R.ok(sp.simplify(sp.diff(z[0], y[1]) - Ac[0, 1] / y[0]) == 0, 'Section 2.2: off-diagonal derivative A_ij/y_i')
own = sp.simplify(y[0] * sp.diff(z[0], y[0]) - (Ac[0, 0] - (Ac * y)[0] / y[0]))
R.ok(own == 0, 'Section 2.2: own log-price derivative A_ii - (Ay)_i/y_i, = -(1 - A_ii) where Ay = y')

# ---------------------------------------------------------------- 3. Section 2.3
t, d, g = sp.symbols('t delta g', positive=True)
q = sp.Function('q')(t)
Y = sp.Function('Y')(t)
Bf = sp.Function('B')(t)
Lag = sp.exp(-d * t) * ((q - Y - d * g * Bf)**2 + sp.diff(q, t)**2) / 2
EL = sp.diff(Lag, q) - sp.diff(sp.diff(Lag, sp.diff(q, t)), t)
EL_at = sp.simplify((EL * sp.exp(d * t)).subs(q, Y).doit())
R.ok(sp.simplify(EL_at + (sp.diff(Y, t, 2) - d * sp.diff(Y, t) + d * g * Bf)) == 0,
     "Section 2.3: Euler-Lagrange equation of (2) at q = y_i is y'' - delta y' = -delta g B")
k = sp.Symbol('k', real=True)
uu = sp.Symbol('u', positive=True)
vel = sp.integrate(g * d * sp.exp(-d * uu) * sp.exp(k * (t + uu)), (uu, 0, sp.oo), conds='none')
R.ok(sp.simplify(sp.diff(vel, t) - d * vel + d * g * sp.exp(k * t)) == 0,
     "equation (3): v = g int delta e^(-delta u) B(t+u) du solves v' - delta v = -delta g B (B = e^(kt))")

# ---------------------------------------------------------------- 4. spectrum of D(I - A)
rng = np.random.default_rng(7)
bad = 0
for trial in range(300):
    nn = int(rng.integers(2, 7))
    Am = rng.random((nn, nn)) * (rng.random((nn, nn)) < 0.6)
    Am += np.roll(np.eye(nn), 1, axis=0) * 0.05          # a directed cycle keeps A irreducible
    Am /= Am.sum(axis=0, keepdims=True)
    gg = rng.random(nn) + 0.1
    gg *= nn / gg.sum()
    M = np.diag(gg) @ (np.eye(nn) - Am)
    ev = sorted(np.linalg.eigvals(M), key=abs)
    if abs(ev[0]) > 1e-9 or min(e.real for e in ev[1:]) <= 1e-12:
        bad += 1
    if np.max(np.abs((1 / gg) @ M)) > 1e-12:
        bad += 1
R.ok(bad == 0, 'Section 2.3: D(I-A) has a simple zero, other eigenvalues Re > 0, l^T D(I-A) = 0 '
     '(test, 300 random economies)')

# ---------------------------------------------------------------- 5. crossing directions
lam = sp.Symbol('lambda')
FM = s + lam * sp.exp(-s * tau)
invM = sp.simplify((-sp.diff(FM, s) / sp.diff(FM, tau)).subs(lam, -s * sp.exp(s * tau)))
R.ok(sp.simplify(invM - (-1 / s**2 - tau / s)) == 0, 'Theorem 3.1 proof, (M): (ds/dtau)^-1 = -1/s^2 - tau/s')
T = sp.Symbol('T', positive=True)
reM = sp.simplify(sp.re(sp.expand_complex((-1 / s**2 - T / s).subs(s, sp.I * w))))
R.ok(sp.simplify(reM - 1 / w**2) == 0, 'Theorem 3.1 proof, (M): real part 1/w^2 at s = i w')
FF = s * (s - d) - d * lam * sp.exp(-s * tau)
invF = sp.simplify((-sp.diff(FF, s) / sp.diff(FF, tau)).subs(lam, s * (s - d) * sp.exp(s * tau) / d))
R.ok(sp.simplify(invF + (1 / s + 1 / (s - d) + tau) / s) == 0,
     'Theorem 3.1 proof, (F): (ds/dtau)^-1 = -[1/s + 1/(s - delta) + tau]/s')
reF = sp.simplify(sp.re(sp.expand_complex((-(1 / s + 1 / (s - d) + T) / s).subs(s, sp.I * w))))
R.ok(sp.simplify(reF - 1 / w**2 - 1 / (d**2 + w**2)) == 0,
     'Theorem 3.1 proof, (F): real part 1/w^2 + 1/(delta^2 + w^2) at s = i w')


# ---------------------------------------------------------------- 6. equation (5), Theorem 3.1
def wfun(m, dl):
    if dl == mp.inf:
        return mp.mpf(m)
    return mp.sqrt(dl**2 * (mp.sqrt(1 + 4 * m**2 / dl**2) - 1) / 2)


def H(m, th, dl):
    ww = wfun(m, dl)
    return th / ww if dl == mp.inf else (th + mp.atan(ww / dl)) / ww


def factor(sv, lamv, dl, kv):
    return sv + lamv * kv if dl == mp.inf else sv * (sv - dl) - dl * lamv * kv


random.seed(1)
bad_root = bad_gap = bad_cmp = 0
for trial in range(200):
    m = mp.mpf(random.uniform(0.05, 4))
    th = mp.mpf(random.uniform(0.01, float(mp.pi / 2)))
    lamv = m * mp.exp(-1j * (mp.pi / 2 - th))        # theta measured from the imaginary axis
    for dl in (mp.inf, mp.mpf(random.uniform(0.05, 20))):
        h = H(m, th, dl)
        ww = wfun(m, dl)
        r1 = abs(factor(1j * ww, lamv, dl, mp.exp(-1j * ww * h)))
        r2 = abs(factor(1j * ww, mp.conj(lamv), dl, mp.exp(-1j * ww * h)))
        if min(r1, r2) > mp.mpf(10)**-20:
            bad_root += 1
        Lmax = h * mp.mpf(random.uniform(0.3, 0.999))
        pmass = mp.mpf(random.uniform(0, 1))
        U2 = Lmax * mp.mpf(random.uniform(0, 1))
        minabs = min(abs(factor(1j * wv, lv, dl, pmass * mp.exp(-1j * wv * Lmax) + (1 - pmass) * mp.exp(-1j * wv * U2)))
                     for wv in mp.linspace(ww / 400, ww, 400) for lv in (lamv, mp.conj(lamv)))
        if minabs < mp.mpf(10)**-6:
            bad_gap += 1
        if dl != mp.inf and not H(m, th, dl) > H(m, th, mp.inf):
            bad_cmp += 1
R.ok(bad_root == 0, 'equation (5): at the lag H_delta the factor has the imaginary root i w (test, 200 random modes, both rules)')
R.ok(bad_gap == 0, 'Theorem 3.1: two-point laws with all ages below H_delta have no root on i(0, w] (test)')
R.ok(bad_cmp == 0, 'Theorem 3.1: T_delta > T_infinity for every mode (test)')
bad = 0
for trial in range(500):
    dl = mp.mpf(random.choice([0.1, 1, 10, 1e6]))
    m1, m2 = sorted([random.uniform(0.01, 5), random.uniform(0.01, 5)])
    th = random.uniform(0.01, 1.57)
    if not H(mp.mpf(m1), th, dl) > H(mp.mpf(m2), th, dl):
        bad += 1
    t1, t2 = sorted([random.uniform(0.01, 1.57), random.uniform(0.01, 1.57)])
    if not H(mp.mpf(m1), t1, dl) < H(mp.mpf(m1), t2, dl):
        bad += 1
R.ok(bad == 0, 'Section 3: H_delta decreases in m and increases in theta (test, 500 random pairs)')

# ---------------------------------------------------------------- 7. zero-lag forward roots
bad = 0
for trial in range(500):
    dl = random.uniform(0.01, 10)
    lv = complex(random.uniform(1e-3, 5), random.uniform(-5, 5))
    if not mp.re(mp.sqrt(dl**2 + 4 * dl * lv)) > dl:
        bad += 1
R.ok(bad == 0, 'Theorem 3.1 proof: Re sqrt(delta^2 + 4 delta lambda) > delta, one root right of delta, one left of 0 (test)')

R.finish()
