"""Appendix D: the rule using sales reports and own quotes (Theorems D.2, D.4, D.5, Proposition D.3, Section D.4,
the table "How much correction is enough?").

Crossings of a fixed rule are computed from the characteristic factor (36),
    lambda + (q - C) e^{-lambda h} + int e^{-s lambda h} dmu(s) = 0,  at lambda = i omega, theta = omega h:
    F(theta) = (q - C) e^{-i theta} + sum_s m_s e^{-i s theta} = -i omega,
so the crossing lags are theta/omega at zeros of Re F with Im F < 0 (both conjugate modes are used).

Rigorous parts
 - Table "How much correction is enough?" (n = 3, b = 1/3, r = 3/4): the finite entries H_C = min over
   the roots of unity of order <= 3 of M_C(1 - r zeta), formula (35), are enclosed by outward-rounded
   interval arithmetic (code/lib/intervals.py) and the printed digits .742748, .973407, 1.455122 confirmed;
   which modes have |q - C| <= C (infinite margin) is decided exactly (|q|^2 and Re q are rational), so
   H_C is infinite at C = 7/8 and at C = 1 and finite just below 7/8; the floor 1/12, the thresholds
   (1 + r)/2 = 7/8 and 1 - min d_i = 11/12 and the all-history column (Theorem D.5) are exact.
 - Section D.4: 2g_{1/2} - g_0 = (sqrt2 - 1)(1 - pi/2) < 0 at alpha = pi/2 and
   sqrt3 - 3/2 + (pi/3)(sqrt3/2 - 1) > 0 at alpha = pi/3 (interval).
 - The numerical table of Section D.4 (r = .99, C = .01): for each of the four rule-economy pairs the zero
   of Re F that gives the first crossing is enclosed by an interval sign change, and the delay theta/omega
   is enclosed; the printed .792605, .792302, .611708, .611864 are confirmed digit by digit. That no other
   zero gives a smaller delay is a floating-point scan (a test). The other transposition mode q = .01
   cannot bind: its phase is at least pi/2 and its frequency at most .01 (exact bound 157 > .8).
 - Theorem D.2 example: for A = 11^T/n and C = 1 the tangent mode is q = 1 and both C delta_0 and
   (delta_0 + delta_1)/2 have |q - c| <= c (exact), so both rules pass every finite lag.
Symbolic: Theorem D.4 boundary z(theta) = D - (D + i theta) e^{i theta}: (Re z)' = (D + 1) sin theta +
theta cos theta and Im(conj(z') z'') = theta^2 + (D + 1)(D + 2).
Tests (floating point, fixed seeds): (35) equals the first crossing of current correction (300 random
modes); Theorem D.2 on 200 random rules; Proposition D.3 against the best single atom (12 random modes);
Theorem D.4 on 2400 strictly positive random matrices of orders 3 to 6 and 300 random B; H_C infinite exactly
when C >= (1 + r)/2 (300 random cases); random rules never fail below H_0; the first-order margin
alpha/R + eps g_s(alpha)/R^2; Theorem D.5 by simulation (method of steps) in both directions.

Run from the folder final:  python3 -I -B code/appendix_d/own_quotes.py
"""
import cmath
import math
import os
import random
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, PI, Report, atan, gt, iv, lo as ilo, lt, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

iv.dps = 50
PI = iv.pi
S3 = iv.sqrt(3)
R = Report()


def in_cell(x, text):
    dec = len(text.split('.')[1]) if '.' in text else 0
    half = Fr(5, 10**(dec + 1))
    p = Fr(text)
    return gt(x, I(p - half)) and lt(x, I(p + half))


# ---------------------------------------------------------------- floating helpers
def Mc(q, c):
    q = complex(q)
    if q.imag > 0:
        q = q.conjugate()
    u, v = q.real, -q.imag
    if abs(q - c) <= c:
        return math.inf
    w = math.sqrt(abs(q)**2 - 2 * c * u)
    return 2 / w * math.atan(u / (w + v))


def crossings(q, C, atoms, thmax, step=2e-3):
    """Smallest crossing lag theta/omega over q and conj(q) for the rule with atoms [(s, mass)]."""
    best = math.inf
    for qq in (complex(q), complex(q).conjugate()):
        F = lambda t: (qq - C) * cmath.exp(-1j * t) + sum(mm * cmath.exp(-1j * s * t) for s, mm in atoms)
        t, f0 = 1e-9, F(1e-9).real
        while t < thmax:
            t2 = t + step
            f1 = F(t2).real
            if f0 == 0 or f0 * f1 < 0:
                a, b, fa = t, t2, f0
                for _ in range(60):
                    md = (a + b) / 2
                    fm = F(md).real
                    if fa * fm <= 0:
                        b = md
                    else:
                        a, fa = md, fm
                th = (a + b) / 2
                w = -F(th).imag
                if w > 0:
                    best = min(best, th / w)
            t, f0 = t2, f1
    return best


# ---------------------------------------------------------------- table "How much correction is enough?"
r = Fr(3, 4)
d_floor = (1 - r) * Fr(1, 3)
R.ok(d_floor == Fr(1, 12) and (1 + r) / 2 == Fr(7, 8) and 1 - d_floor == Fr(11, 12),
     'table: floor d_i = 1/12, local threshold (1 + r)/2 = 7/8, all-history threshold 1 - min d_i = 11/12 (exact)')
# the roots of unity of order <= 3: zeta = 1, -1, omega (conj omega gives the conjugate mode)
modes = {'zeta=1': (1 - r, Fr(0), 1 - r), 'zeta=-1': (1 + r, Fr(0), 1 + r),
         'zeta=omega': (1 + r / 2, r * r * 3 / 4, None)}   # (Re q, (Im q)^2, q if real)


def w2_exact(name, C):
    re, im2, _ = modes[name]
    return re**2 + im2 - 2 * C * re          # |q|^2 - 2 C Re q; infinite margin iff <= 0


def M_iv(name, C):
    re, im2, _ = modes[name]
    u = I(re)
    v = iv.sqrt(I(im2)) if im2 else I(0)
    w = iv.sqrt(I(w2_exact(name, C)))
    return 2 / w * atan(u / (w + v))


printed = {Fr(0): '.742748', Fr(1, 4): '.973407', Fr(1, 2): '1.455122'}
for C, text in printed.items():
    finite = [nm for nm in modes if w2_exact(nm, C) > 0]
    vals = {nm: M_iv(nm, C) for nm in finite}
    best = min(vals, key=lambda nm: float(ilo(vals[nm])))
    others_larger = all(gt(vals[nm], vals[best]) for nm in vals if nm != best)
    R.ok(others_larger and in_cell(vals[best], text),
         'table, C = %s: H_C = %s attained at %s (printed %s; interval)' % (C, istr(vals[best], 10), best, text))
R.ok(all(w2_exact(nm, Fr(7, 8)) <= 0 for nm in modes) and all(w2_exact(nm, Fr(1)) <= 0 for nm in modes)
     and any(w2_exact(nm, Fr(7, 8) - Fr(1, 10**9)) > 0 for nm in modes),
     'table: every mode has |q - C| <= C at C = 7/8 and C = 1 (radius infinite), not just below 7/8 (exact)')
R.ok(Fr(7, 8) < Fr(11, 12) <= 1, 'table: all-history radius 0 for C < 11/12 (so at 0, 1/4, 1/2, 7/8) and infinite at C = 1 '
     '(Theorem D.5 with min d_i = 1/12; exact)')
for C in (0, 0.25, 0.5):
    Hf = min(Mc(1 - 0.75 * z, C) for z in (1, -1, cmath.exp(2j * math.pi / 3), cmath.exp(-2j * math.pi / 3)))
    direct = min(crossings(1 - 0.75 * z, C, [(0.0, C)], thmax=8) for z in (1, -1, cmath.exp(2j * math.pi / 3)))
    R.ok(abs(Hf - direct) < 1e-9, 'table, C = %s: formula (35) value %.6f equals the first crossing of current correction '
         '(floating scan)' % (C, Hf))

# ---------------------------------------------------------------- Section D.4
g_iv = lambda s, a: iv.cos(s * a) - iv.cos(a) + a * (iv.sin(a) - iv.sin(s * a))
v1 = 2 * g_iv(I(1) / 2, PI / 2) - g_iv(0, PI / 2)
v2 = 2 * g_iv(I(1) / 2, PI / 3) - g_iv(0, PI / 3)
R.ok(lt(abs(v1 - (iv.sqrt(2) - 1) * (1 - PI / 2)), I('1e-40')) and lt(v1, 0),
     'Section D.4: transposition 2g_{1/2} - g_0 = (sqrt2 - 1)(1 - pi/2) = %s < 0 (interval)' % istr(v1, 8))
R.ok(lt(abs(v2 - (S3 - I(3) / 2 + PI / 3 * (S3 / 2 - 1))), I('1e-40')) and gt(v2, 0),
     'Section D.4: three-cycle limit 2g_{1/2} - g_0 = sqrt3 - 3/2 + (pi/3)(sqrt3/2 - 1) = %s > 0 (interval)' % istr(v2, 8))

# numerical table r = .99, C = .01
rr, Cc = Fr(99, 100), Fr(1, 100)
rules = {'half current': [(Fr(0), Cc / 2), (Fr(1), Cc / 2)], 'full midpoint': [(Fr(1, 2), Cc)]}
qs = {'transposition': (1 + rr, Fr(0)), 'three-cycle': (1 + rr / 2, -I(rr) * S3 / 2)}     # q = 1 - r zeta, lower half-plane
printed = {('transposition', 'half current'): '.792605', ('transposition', 'full midpoint'): '.792302',
           ('three-cycle', 'half current'): '.611708', ('three-cycle', 'full midpoint'): '.611864'}


def F_iv(qre, qim, atoms, th):
    """Real and imaginary parts of (q - C) e^{-i th} + sum m e^{-i s th} (intervals)."""
    a, b = qre - I(Cc), qim
    re = a * iv.cos(th) + b * iv.sin(th)
    im = b * iv.cos(th) - a * iv.sin(th)
    for s, m in atoms:
        re += I(m) * iv.cos(I(s) * th)
        im -= I(m) * iv.sin(I(s) * th)
    return re, im


mp.mp.dps = 40
delays = {}
for (econ, rule), text in printed.items():
    qre, qim = I(qs[econ][0]), (I(qs[econ][1]) if isinstance(qs[econ][1], Fr) else qs[econ][1])
    atoms = rules[rule]
    best = None
    for sign in (1, -1):                               # the mode and its conjugate
        qi = qim * sign
        fre = lambda th: ilo(F_iv(qre, qi, atoms, I(th))[0])
        # first zero of Re F on (0, 3): scan then bisect
        grid = [mp.mpf(k) / 1000 for k in range(1, 3001)]
        lo = next((grid[k] for k in range(len(grid) - 1) if (fre(grid[k]) > 0) != (fre(grid[k + 1]) > 0)), None)
        if lo is None:
            continue
        a_, b_ = lo, lo + mp.mpf(1) / 1000
        for _ in range(110):
            md = (a_ + b_) / 2
            if (fre(md) > 0) == (fre(a_) > 0):
                a_ = md
            else:
                b_ = md
        th_lo, th_hi = I(a_ - mp.mpf('1e-30')), I(b_ + mp.mpf('1e-30'))
        r_lo, r_hi = F_iv(qre, qi, atoms, th_lo)[0], F_iv(qre, qi, atoms, th_hi)[0]
        sign_ok = (gt(r_lo, 0) and lt(r_hi, 0)) or (lt(r_lo, 0) and gt(r_hi, 0))
        TH = iv.mpf([th_lo.a, th_hi.b])
        om = -F_iv(qre, qi, atoms, TH)[1]
        if sign_ok and gt(om, 0):
            hval = TH / om
            if best is None or ilo(hval) < ilo(best):
                best = hval
    scan = crossings(complex(float(qs[econ][0]), float(qs[econ][1]) if isinstance(qs[econ][1], Fr) else -0.99 * math.sqrt(3) / 2),
                     0.01, [(float(s), float(m)) for s, m in atoms], thmax=6, step=1e-4)
    delays[(econ, rule)] = best
    R.ok(best is not None and in_cell(best, text) and abs(scan - float(ilo(best))) < 1e-9,
         'Section D.4 table, %s, %s: first modal delay %s (printed %s; interval for the crossing, floating scan for '
         '"first")' % (econ, rule, istr(best, 10), text))
R.ok(gt(delays[('transposition', 'half current')], delays[('transposition', 'full midpoint')])
     and gt(delays[('three-cycle', 'full midpoint')], delays[('three-cycle', 'half current')]),
     'Section D.4 table: half current wins on the transposition, full midpoint on the three-cycle (interval)')
R.ok(gt((PI / 2) / I('0.01'), I('0.8')), 'Section D.4: the mode q = .01 has phase >= pi/2 and frequency <= |q - C| + C = .01, '
     'so its delay is >= 157 and cannot bind (interval)')

# first-order margin
mp.mp.dps = 30
g = lambda s, a: mp.cos(s * a) - mp.cos(a) + a * (mp.sin(a) - mp.sin(s * a))
q = 1.3 - 0.4j
Rq, alpha = abs(q), math.pi / 2 - abs(cmath.phase(q))
bad = 0
for s in (0.0, 0.5, 0.8):
    eps = 1e-5
    h1 = crossings(q, eps, [(s, eps)], thmax=6, step=1e-3)
    if abs(h1 - (alpha / Rq + eps * float(g(s, alpha)) / Rq**2)) > 1e-8:
        bad += 1
R.ok(bad == 0, 'Section D.4: first modal margin alpha/R + eps g_s(alpha)/R^2 + O(eps^2) (s = 0, .5, .8; floating)')

# ---------------------------------------------------------------- Theorem D.2 example, symbolic D.4
R.ok(abs(Fr(1) - 1) <= 1 and abs(Fr(1) - Fr(1, 2)) <= Fr(1, 2),
     'Theorem D.2 example: A = 11^T/n, C = 1 gives q = 1; |q - 1| = 0 <= 1 (C delta_0) and |q - 1/2| = 1/2 <= 1/2 '
     '((delta_0 + delta_1)/2 acts as current correction 1/2): both pass every finite lag (exact)')
th, Dd = sp.symbols('theta D', real=True)
z = Dd - (Dd + sp.I * th) * sp.exp(sp.I * th)
zp, zpp = sp.diff(z, th), sp.diff(z, th, 2)
R.ok(sp.simplify(sp.re(sp.expand_complex(zp)) - ((Dd + 1) * sp.sin(th) + th * sp.cos(th))) == 0
     and sp.simplify(sp.im(sp.expand_complex(sp.conjugate(zp) * zpp)) - (th**2 + (Dd + 1) * (Dd + 2))) == 0,
     "Theorem D.4: (Re z)' = (D+1) sin theta + theta cos theta and Im(conj(z') z'') = theta^2 + (D+1)(D+2) (symbolic)")

# ---------------------------------------------------------------- tests
random.seed(5)
mx = 0
for trial in range(300):
    qv = complex(random.uniform(0.05, 2), -random.uniform(0, 1.2))
    c = random.uniform(0, 1)
    m = Mc(qv, c)
    if not math.isinf(m):
        mx = max(mx, abs(crossings(qv, c, [(0.0, c)], thmax=(abs(qv - c) + c) * m + 1) - m) / m)
R.ok(mx < 1e-8, 'formula (35) equals the first crossing of lambda + c + (q - c) e^{-lambda h} (test, 300 random modes, '
     'largest relative difference %.1e)' % mx)
viol = 0
for trial in range(200):
    qv = complex(random.uniform(0.1, 2), -random.uniform(0, 1.0))
    C = random.uniform(0.05, 1)
    M = Mc(qv, C)
    if math.isinf(M):
        continue
    ws = [random.random() for _ in range(random.randint(1, 3))]
    atoms = [(random.random(), C * w / sum(ws)) for w in ws]
    if crossings(qv, C, atoms, thmax=(abs(qv - C) + C) * M + 1) > M * (1 + 1e-9):
        viol += 1
R.ok(viol == 0, 'Theorem D.2: no random rule (200) has a first crossing above M_C(q) (test)')


def D3(qv, C):
    best = math.inf
    for qq in (complex(qv), complex(qv).conjugate()):
        N = 40000
        for i in range(1, N + 1):
            t = 4 * math.pi * i / N
            Z = (qq - C) * cmath.exp(-1j * t)
            X = -Z.real
            if abs(X) > C:
                continue
            Y = -math.sqrt(C * C - X * X)
            W = -Z.imag - Y
            if W <= 0:
                continue
            if t < 2 * math.pi and X * math.cos(t / 2) - Y * math.sin(t / 2) < C * math.cos(t / 2) - 1e-12:
                continue
            best = min(best, t / W)
    return best


md = 0
for trial in range(12):
    qv = complex(random.uniform(0.2, 1.8), -random.uniform(0, 0.8))
    C = random.uniform(0.1, 0.9)
    fv = D3(qv, C)
    sbest = min(crossings(qv, C, [(s, C)], thmax=(abs(qv - C) + C) * fv * 1.2 + 1) for s in [i / 200 for i in range(201)])
    for _ in range(5):
        ws = [random.random() for _ in range(3)]
        atoms = [(random.random(), C * w / sum(ws)) for w in ws]
        if crossings(qv, C, atoms, thmax=(abs(qv - C) + C) * fv * 1.2 + 1) < fv * (1 - 1e-3):
            md = 1
    if abs(sbest - fv) / fv > 2e-3:
        md = 1
R.ok(md == 0, 'Proposition D.3: the one-dimensional minimum equals the best single atom (grid of 201) and random mixtures '
     'are never lower (test, 12 random modes)')


def roots_of_unity(n):
    U = {1 + 0j}
    for k in range(2, n + 1):
        for j in range(1, k):
            U.add(cmath.exp(2j * math.pi * j / k))
    return U


def Hc(c, rv, n):
    return min(Mc(1 - rv * z, c) for z in roots_of_unity(n))


rng = np.random.RandomState(20261218)
viol = 0
for trial in range(2400):
    n = 3 + trial % 4
    rv = 0.75 if trial % 2 == 0 else random.uniform(0.2, 0.99)
    c = random.choice([0, 0.25, 0.5, random.uniform(0, 1)])
    B = rng.rand(n, n) ** random.choice([1, 4, 12]) + 1e-6
    B = B / B.sum(axis=0, keepdims=True)
    ev = np.linalg.eigvals(B)
    i1 = int(np.argmin(abs(ev - 1)))
    if min(Mc(1 - rv * ev[i], c) for i in range(n) if i != i1) < Hc(c, rv, n) * (1 - 1e-9):
        viol += 1
R.ok(viol == 0, 'Theorem D.4: M_c(A) >= H_c for 2400 strictly positive random matrices of orders 3, 4, 5, 6 (test)')
bad = 0
for trial in range(300):
    n = random.randint(2, 7)
    rv = random.uniform(0.05, 0.99)
    C = random.uniform(0, 1)
    if all(math.isinf(Mc(1 - rv * z, C)) for z in roots_of_unity(n)) != (C >= (1 + rv) / 2):
        bad += 1
R.ok(bad == 0, 'Theorem D.4: H_C is infinite exactly when C >= (1 + r)/2 (test, 300 random cases)')
viol = 0
for trial in range(60):
    rv = random.uniform(0.3, 0.95)
    C = random.uniform(0.05, 0.9)
    H0 = Hc(0, rv, 3)
    ws = [random.random() for _ in range(3)]
    atoms = [(random.random(), C * w / sum(ws)) for w in ws]
    for zz in roots_of_unity(3):
        qv = 1 - rv * zz
        if crossings(qv, C, atoms, thmax=(abs(qv - C) + C) * H0 + 1) < H0 * (1 - 1e-7):
            viol += 1
R.ok(viol == 0, 'Theorem D.4, second line: random rules never fail below H_0 (test, 60 rules on the permutation economies)')


def simulate(A, atoms, hist, h=1.0, T=60.0, dt=2e-3):
    """Euler method of steps for dp/dt = (A p(t-h)) - p(t-h) - sum m_s [p(t - s h) - p(t-h)]."""
    nlag = int(round(h / dt))
    buf = [np.array(hist(-h + j * dt)) for j in range(nlag + 1)]
    minp = min(x.min() for x in buf)
    for it in range(int(T / dt)):
        cur, old = buf[-1], buf[-1 - nlag]
        vel = A @ old - old
        for s, mm in atoms:
            vel -= mm * (buf[-1 - int(round(s * nlag))] - old)
        new = cur + dt * vel
        buf.append(new)
        if len(buf) > nlag + 2:
            buf.pop(0)
        minp = min(minp, new.min())
        if new.min() <= 0:
            return False, new, minp
    return True, buf[-1], minp


bvec = np.ones(3) / 3
dvec = 0.25 * bvec
Bc = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
A = np.outer(dvec, np.ones(3)) + 0.75 * Bc                 # A_ii = 1/12
pstar = np.linalg.solve(np.eye(3) - 0.75 * Bc, dvec)
hist = lambda t: (np.array([0.98, 0.01, 0.01]) if t < -0.5 else np.array([0.01, 0.01, 0.98]))
res, last, mn = simulate(A, [(0.0, 0.95)], lambda t: 0.999 * hist(t) + 0.001 * pstar)
R.ok(res and np.abs(last - pstar).max() < 1e-3,
     'Theorem D.5: with A_ii = 1/12 >= 1 - m0 = .05 an extreme history stays positive (min %.4f) and converges (test)' % mn)


def hist2(t):
    e0, e2 = np.eye(3)[0], np.eye(3)[2]
    return e0 + (e2 - e0) * (t + 0.01) / 0.01 if t >= -0.01 else e0


res, last, mn = simulate(A, [(0.0, 0.9)], lambda t: 0.995 * hist2(t) + 0.005 * pstar)
R.ok(not res, 'Theorem D.5: with A_ii = 1/12 < 1 - m0 = .1 the history of the proof reaches the boundary (test)')

R.finish()
