"""Three goods: Section 1 numbers, Theorems 5.1 and 6.1, Table 1, Sections 6.1 and 6.2.

Rigorous parts
 - The decimal inequalities of Steps 2 and 3 of the proof of Theorem 5.1 (v = 11/30, Theta(11/30) >
   1.196, log(Q/m) > .384, 1.196 + .98 x .384 > pi/2, the thresholds 2c - arctan c at c = .98, .80,
   .94, the bounds .80 and .94 of Step 3) and (2/sqrt3)(5/6) < 1 of Theorem 6.1: exact rational
   arithmetic (fractions), with pi in [3.14159, 3.14160] and the series bounds printed in the text.
 - Table 1 (all 20 entries) and the enclosures printed under it: the root v_delta of (13) is enclosed
   in an interval of width 2e-30 by a sign change of the two sides of (13) evaluated in outward-rounded
   interval arithmetic (code/lib/intervals.py; uniqueness of the root is Theorem 6.1); every entry is
   then enclosed and the enclosure is shown to lie inside the rounding cell of the printed decimal.
 - Section 1: .60 < pi/(3 sqrt3) < .61 and the forward threshold 1.66334... at discount one (interval).
Symbolic parts (sympy): the iso-delay slope (11), the threshold derivative of Step 1, the Step 3 bound
sqrt3 v/sqrt(1 - 4v^2) and dlog m/dx_i, f'' and f(0), f'(0) of Section 6.2.
Tests (floating point, fixed seeds): Theorem 5.1 against the spectra of 24,000 random capped economy-
rule pairs; eps-mixtures of the cycle and the transposition approach the bound; monotonicity of both
sides of (13); no random speed vector beats the optimum; the infimum formula; Section 6.1 (real parts
3/2 on the cycle; symmetric doubly stochastic realization, exact); Section 6.2 margin ratio.

Run from the folder final:  python3 -I -B code/three_goods/three_goods.py
"""
import os
import random
import sys
from fractions import Fraction as Fr
from math import isqrt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, PI, Report, atan, gt, iv, lo, lt, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

mp.mp.dps = 40
iv.dps = 60
PI = iv.pi
R = Report()


def in_cell(x, text):
    """True if the interval x lies strictly inside the rounding cell of the decimal text."""
    t = text.lstrip('-')
    dec = len(t.split('.')[1]) if '.' in t else 0
    half = Fr(5, 10**(dec + 1))
    p = Fr(text)
    return gt(x, I(p - half)) and lt(x, I(p + half))


# ---------------------------------------------------------------- exact rational checks (Steps 2-3)
PI_LO, PI_HI = Fr(314159, 100000), Fr(314160, 100000)


def sqrt_lo(x, den=10**12):
    return Fr(isqrt(int(x * den * den)), den)


def sqrt_hi(x, den=10**12):
    lo = sqrt_lo(x, den)
    return lo if lo * lo == x else lo + Fr(1, den)


def atan_hi(u):          # arctan u <= u - u^3/3 + u^5/5 for 0 <= u <= 1
    return u - u**3 / 3 + u**5 / 5


def atan_lo_near1(c):    # arctan c >= pi/4 - (1 - c)/(1 + c) for 0 < c <= 1
    return PI_LO / 4 - (1 - c) / (1 + c)


def log_lo(r):           # log r >= 2(z + z^3/3), z = (r - 1)/(r + 1), r >= 1
    zz = (r - 1) / (r + 1)
    return 2 * (zz + zz**3 / 3)


v1130 = Fr(11, 30)
u_sq = (1 - 4 * v1130**2) / 3
R.ok(u_sq == Fr(104, 675), 'Step 2: the square root in Theta(11/30) is sqrt(104/675) (exact)')
ratio_sq = (2 + v1130)**2 / (3 * (1 - v1130**2))
R.ok(ratio_sq == Fr(71**2, 2337), 'Step 2: the modulus ratio (2+v)/sqrt(3(1-v^2)) at 11/30 is 71/sqrt(2337) (exact)')
Theta1130_lo = PI_LO / 2 - atan_hi(sqrt_hi(u_sq))
logratio_lo = log_lo(sqrt_lo(ratio_sq))
R.ok(Theta1130_lo > Fr(1196, 1000), 'Step 2: Theta(11/30) > 1.196 (exact bound %.6f)' % float(Theta1130_lo))
R.ok(logratio_lo > Fr(384, 1000), 'Step 2: log(Q/m) > .384 at v = 11/30 (exact bound %.6f)' % float(logratio_lo))
R.ok(Fr(1196, 1000) + Fr(98, 100) * Fr(384, 1000) > PI_HI / 2, 'Step 2: 1.196 + .98 x .384 > pi/2 (exact)')
R.ok(Theta1130_lo > 2 * Fr(98, 100) - atan_lo_near1(Fr(98, 100)), 'Step 2: Theta(11/30) > 2(.98) - arctan(.98) (exact)')
R.ok(PI_LO / 3 > 2 * Fr(8, 10) - atan_lo_near1(Fr(8, 10)), 'Step 3: Theta(0) = pi/3 > 2(.80) - arctan(.80) (exact)')
Theta13_lo = PI_LO / 2 - atan_hi(sqrt_hi(Fr(5, 27)))
R.ok(Theta13_lo > 2 * Fr(94, 100) - atan_lo_near1(Fr(94, 100)), 'Step 3: Theta(1/3) > 2(.94) - arctan(.94) (exact)')
f2 = lambda v: 3 * v * v / (1 - 4 * v * v)    # square of sqrt3 v/sqrt(1-4v^2), increasing in v
R.ok(f2(Fr(1, 3)) < Fr(64, 100), 'Step 3: sqrt3 v/sqrt(1-4v^2) < .80 for v <= 1/3 (exact)')
R.ok(f2(v1130) < Fr(94, 100)**2, 'Step 3: sqrt3 v/sqrt(1-4v^2) < .94 for v <= 11/30 (exact)')
R.ok(Fr(4, 3) * Fr(25, 36) < 1, 'Theorem 6.1 proof: (2/sqrt3)(5/6) < 1 (exact)')

# ---------------------------------------------------------------- symbolic checks
th, t, c = sp.symbols('theta t c', positive=True)
dl = sp.Symbol('delta', positive=True)
w = sp.Symbol('w', positive=True)
dlogw_dlogm = 1 / sp.diff(sp.log(w) + sp.log(1 + w**2 / dl**2) / 2, w) / w
Hfun = (th + sp.atan(w / dl)) / w
slope = -(sp.diff(Hfun, w) * w * dlogw_dlogm) / sp.diff(Hfun, th)
Lform = ((1 + t**2) * (th + sp.atan(t)) - t) / (1 + 2 * t**2)
R.ok(sp.simplify(slope.subs(w, t * dl) - Lform) == 0, 'Step 1: iso-delay slope (11) (symbolic)')
phi = (c * (1 + 2 * t**2) + t) / (1 + t**2) - sp.atan(t)
R.ok(sp.simplify(sp.diff(phi, t) - 2 * t * (c - t) / (1 + t**2)**2) == 0
     and sp.simplify(phi.subs(t, c) - (2 * c - sp.atan(c))) == 0,
     'Step 1: threshold derivative 2t(c-t)/(1+t^2)^2, maximum 2c - arctan c at t = c (symbolic)')
v, T = sp.symbols('v T', positive=True)
P = T**2 * (1 - v**2) / 3
xi = (1 + 2 * v) * T / 3
R.ok(sp.simplify((2 * P / (T - xi) - T) / sp.sqrt(4 * P - T**2) - sp.sqrt(3) * v / sp.sqrt(1 - 4 * v**2)) == 0,
     'Step 3: right side of (12) at x_i = (1+2v)T/3 equals sqrt3 v/sqrt(1-4v^2) (symbolic)')
x1, x2, x3 = sp.symbols('x1 x2 x3', positive=True)
TT, PP = x1 + x2 + x3, x1 * x2 + x1 * x3 + x2 * x3
R.ok(sp.simplify(sp.diff(sp.log(sp.sqrt(PP)), x1) - (TT - x1) / (2 * PP)) == 0,
     'Step 3: dlog m/dx_i = (T - x_i)/(2P) (symbolic)')
dth = sp.diff(sp.asin(TT / (2 * sp.sqrt(PP))), x1)
expect = (1 - TT * (TT - x1) / (2 * PP)) / sp.sqrt(4 * PP - TT**2)
pt = {x1: sp.Rational(9, 10), x2: sp.Rational(11, 10), x3: 1}
R.ok(abs(sp.N((dth - expect).subs(pt), 30)) < 1e-25, 'Step 3: dtheta/dx_i formula (value at a point, 30 digits)')


# ---------------------------------------------------------------- interval versions of (5) and (13)
def w_iv(m, d):
    if d is None:
        return m
    return iv.sqrt(d**2 * (iv.sqrt(1 + 4 * m**2 / d**2) - 1) / 2)


def H_iv(m, th_, d):
    ww = w_iv(m, d)
    return th_ / ww if d is None else (th_ + atan(ww / d)) / ww


def Theta_iv(vv):
    return PI / 2 - atan(iv.sqrt((1 - 4 * vv**2) / 3))


def lhs_iv(vv, d):
    return H_iv(iv.sqrt(3 * (1 - vv**2)), Theta_iv(vv), d)


def rhs_iv(vv, d):
    return H_iv(2 + vv, PI / 2, d)


# floating versions (mpmath, 40 digits) to locate roots
def wfun(m, d):
    if d == mp.inf:
        return mp.mpf(m)
    return mp.sqrt(d**2 * (mp.sqrt(1 + 4 * mp.mpf(m)**2 / d**2) - 1) / 2)


def H(m, th_, d):
    ww = wfun(m, d)
    return th_ / ww if d == mp.inf else (th_ + mp.atan(ww / d)) / ww


def Theta(vv):
    return mp.pi / 2 - mp.atan(mp.sqrt((1 - 4 * vv**2) / 3))


def lhs61(vv, d):
    return H(mp.sqrt(3 * (1 - vv**2)), Theta(vv), d)


def rhs61(vv, d):
    return H(2 + vv, mp.pi / 2, d)


def bisect(fun, lo, hi, it=150):
    flo = fun(lo)
    for _ in range(it):
        md = (lo + hi) / 2
        fm = fun(md)
        if (fm > 0) == (flo > 0):
            lo, flo = md, fm
        else:
            hi = md
    return (lo + hi) / 2


# ---------------------------------------------------------------- Table 1
rows = [('Myopic', None, mp.inf, ('1.587603', '.706199', '.604600', '.684800', '13.265')),
        ('Forward, delta=10', I(10), mp.mpf(10), ('1.602660', '.698670', '.712394', '.797924', '12.006')),
        ('Forward, delta=1', I(1), mp.mpf(1), ('1.682500', '.658750', '1.663345', '1.826150', '9.788')),
        ('Forward, delta=.1', I('0.1'), mp.mpf('0.1'), ('1.614673', '.692664', '5.799099', '6.174971', '6.482'))]
R.note('Table 1, recomputed (v_delta enclosed; entries as enclosures, printed digits compared):')
encl = {}
for name, dI, dF, printed in rows:
    vd = bisect(lambda x: lhs61(x, dF) - rhs61(x, dF), mp.mpf(0), mp.mpf(11) / 30)
    vlo, vhi = I(vd - mp.mpf('1e-30')), I(vd + mp.mpf('1e-30'))
    sign_ok = lt(lhs_iv(vlo, dI) - rhs_iv(vlo, dI), 0) and gt(lhs_iv(vhi, dI) - rhs_iv(vhi, dI), 0)
    V = iv.mpf([vlo.a, vhi.b])
    e_cyc, e_pair = lhs_iv(I(0), dI), rhs_iv(I(0), dI)
    eq_ok = lt(e_cyc, e_pair)            # at equal speeds the cycle constraint is the smaller one
    eq = e_cyc
    opt = rhs_iv(V, dI)
    gain = 100 * (opt / eq - 1)
    vals = (1 + 2 * V, 1 - V, eq, opt, gain)
    good = [in_cell(x, p) for x, p in zip(vals, printed)]
    R.note('  %-18s v = %s  fast %s  slow %s  equal %s  optimal %s  gain %s%%'
           % (name, mp.nstr(vd, 12), *[mp.nstr(lo(x), 10) for x in vals]))
    R.ok(sign_ok and eq_ok and all(good) and 0 < vd < mp.mpf(11) / 30,
         'Table 1 row %s: v_delta in (0, 11/30) enclosed, all five printed entries %s are correct roundings (interval)'
         % (name, ' '.join(printed)))
    encl[name] = (opt, gain, vd, V)
opt, gain, vdM, VM = encl['Myopic']
R.ok(gt(opt, I('0.68480046235')) and lt(opt, I('0.68480046236')),
     'Table 1 note: (M) optimum %s inside (.68480046235, .68480046236) (interval)' % istr(opt, 14))
R.ok(gt(gain, I('13.26508474')) and lt(gain, I('13.26508476')),
     'Table 1 note: (M) gain %s %% inside (13.26508474, 13.26508476) (interval)' % istr(gain, 13))

# monotonicity of both sides of (13), brute-force speed vectors, the infimum formula
rng = np.random.default_rng(20261218)


def bound51(dvec, d):
    Tq = sum(dvec)
    Pq = dvec[0] * dvec[1] + dvec[0] * dvec[2] + dvec[1] * dvec[2]
    Q = Tq - min(dvec)
    Rr = H(Q, mp.pi / 2, d)
    Cc = H(mp.sqrt(Pq), mp.asin(Tq / (2 * mp.sqrt(Pq))), d) if 4 * Pq > Tq**2 else mp.inf
    return min(Rr, Cc)


for name, dI, dF, printed in rows:
    _, _, vd, _ = encl[name]
    optF = rhs61(vd, dF)
    vals = [(lhs61(x, dF), rhs61(x, dF)) for x in mp.linspace(0, mp.mpf('0.4999'), 200)]
    mono = all(vals[i + 1][0] > vals[i][0] and vals[i + 1][1] < vals[i][1] for i in range(len(vals) - 1))
    worse = 0
    for trial in range(3000):
        gvec = rng.random(3) + 1e-3
        gvec *= 3 / gvec.sum()
        if bound51([mp.mpf(float(x)) for x in gvec], dF) > optF * (1 + mp.mpf('1e-12')):
            worse += 1
    R.ok(mono and worse == 0, 'Theorem 6.1 (%s): both sides of (13) strictly monotone on a grid; no random speed '
         'vector (3000) beats the optimum (test)' % name)
for d in (mp.inf, mp.mpf(1)):
    inf_claim = min(H(3, mp.pi / 2, d), H(mp.sqrt(3), mp.pi / 3, d))
    smallest = min(bound51([mp.mpf(float(x)) for x in (lambda gv: gv * 3 / gv.sum())(rng.random(3) + 1e-9)], d)
                   for _ in range(2000))
    R.ok(smallest >= inf_claim * (1 - mp.mpf('1e-12')),
         'Theorem 6.1: the infimum formula is a lower bound over 2000 random speed vectors (delta = %s; test)' % d)

# ---------------------------------------------------------------- Section 1 and Figure 1 (left)
cycM = H_iv(iv.sqrt(3), PI / 3, None)
cycF = H_iv(iv.sqrt(3), PI / 3, I(1))
R.ok(gt(cycM, I('0.60')) and lt(cycM, I('0.61')),
     'Section 1: myopic threshold of the cycle at equal speeds pi/(3 sqrt3) = %s lies in (.60, .61) (interval)' % istr(cycM, 10))
R.ok(gt(cycF, I('1.66334')) and lt(cycF, I('1.66335')) and gt(cycF, I('0.61')),
     'Section 1: forward threshold at discount one = %s, printed 1.66334... (interval)' % istr(cycF, 12))
R.ok(in_cell(VM, '.29380') and in_cell(encl['Myopic'][0], '.6848')
     and in_cell(lhs_iv(I(0), None), '.6046') and lt(abs(rhs_iv(I(0), None) - PI / 4), I('1e-50')),
     'Figure 1 left: v = .29380, optimum .6848, curve values .6046 and pi/4 at v = 0 (interval)')


# ---------------------------------------------------------------- Theorem 5.1 stress test
def Hmode(lam, d):
    lam = mp.mpc(lam)
    return H(abs(lam), mp.pi / 2 - abs(mp.arg(lam)), d)


def radius_of(A, gvec, d):
    ev = sorted(np.linalg.eigvals(np.diag(gvec) @ (np.eye(3) - A)), key=abs)[1:]
    return min(Hmode(complex(e), d) for e in ev)


bad = cnt = 0
worst = mp.inf
for trial in range(6000):
    gvec = rng.random(3) + 0.02
    gvec *= 3 / gvec.sum()
    caps = np.where(rng.random(3) < 0.5, 1.0, rng.random(3) * 0.9 + 0.1)
    kind = rng.integers(0, 4)
    if kind == 0:
        B = rng.random((3, 3))
    elif kind == 1:
        B = np.roll(np.eye(3), 1, axis=0) + 1e-3 * rng.random((3, 3))
    elif kind == 2:
        p = rng.permutation(3)
        B = np.eye(3)[:, [1, 0, 2]][p][:, p] + 1e-3 * rng.random((3, 3))
    else:
        B = rng.random((3, 3)) * (rng.random((3, 3)) < 0.5) + 1e-4
    B /= B.sum(axis=0, keepdims=True)
    A = np.eye(3) - np.diag(caps) + B @ np.diag(caps)
    dvec = [mp.mpf(float(x)) for x in gvec * caps]
    for d in (mp.inf, mp.mpf(10), mp.mpf(1), mp.mpf('0.1')):
        r = radius_of(A, gvec, d)
        bd = bound51(dvec, d)
        cnt += 1
        if r < bd * (1 - mp.mpf('1e-9')):
            bad += 1
        worst = min(worst, r / bd)
R.ok(bad == 0, 'Theorem 5.1: bound (10) never violated, %d random capped economy-rule pairs, smallest ratio '
     'actual/bound %s (test)' % (cnt, mp.nstr(worst, 10)))
bad = 0
for trial in range(50):
    gvec = rng.random(3) + 0.05
    gvec *= 3 / gvec.sum()
    caps = rng.random(3) * 0.9 + 0.1
    dvec = [mp.mpf(float(x)) for x in gvec * caps]
    order = np.argsort(-gvec * caps)
    for d in (mp.inf, mp.mpf(1)):
        best = mp.inf
        Tr = np.eye(3)
        i, j = order[0], order[1]
        Tr[[i, j]] = Tr[[j, i]]
        for Bp in (np.roll(np.eye(3), 1, axis=0), Tr):
            B = (1 - 1e-7) * Bp + 1e-7 * np.ones((3, 3)) / 3
            A = np.eye(3) - np.diag(caps) + B @ np.diag(caps)
            best = min(best, radius_of(A, gvec, d))
        if abs(best / bound51(dvec, d) - 1) > 1e-5:
            bad += 1
R.ok(bad == 0, 'Theorem 5.1 Step 4: eps-mixtures of the cycle and the transposition approach the bound (test, 50 cases)')

# ---------------------------------------------------------------- Section 6.1
gv = np.array([1 + 2 * float(vdM), 1 - float(vdM), 1 - float(vdM)])
ev = sorted(np.linalg.eigvals(np.diag(gv) @ (np.eye(3) - np.roll(np.eye(3), 1, axis=0))), key=abs)[1:]
R.ok(all(abs(e.real - 1.5) < 1e-12 for e in ev), 'Section 6.1: both myopic rates of the cycle have real part 3/2 '
     '(= trace/2, exact for every speed vector with sum 3)')
bad = 0
for trial in range(1000):
    a = [Fr(int(x), 1000) for x in rng.integers(1, 1000, 3)]
    if not all(a[i] < a[(i + 1) % 3] + a[(i + 2) % 3] for i in range(3)):
        continue
    e = {(i, j): (a[i] + a[j] - a[k]) / 2 for (i, j, k) in ((0, 1, 2), (0, 2, 1), (1, 2, 0))}
    Aex = [[None] * 3 for _ in range(3)]
    for i in range(3):
        Aex[i][i] = 1 - a[i]
    for (i, j), val in e.items():
        Aex[i][j] = Aex[j][i] = val
    if not (all(sum(Aex[i]) == 1 for i in range(3)) and all(sum(Aex[i][j] for i in range(3)) == 1 for j in range(3))
            and all(Aex[i][j] >= 0 for i in range(3) for j in range(3)) and all(x > 0 for x in e.values())):
        bad += 1
R.ok(bad == 0, 'Section 6.1: (a_i + a_j - a_k)/2 on edge ij gives a symmetric doubly stochastic A (exact, random a)')
a = [Fr(1), Fr(3, 4), Fr(3, 4)]
R.ok((a[0] + a[1] - a[2]) / 2 == Fr(1, 2) and (a[1] + a[2] - a[0]) / 2 == Fr(1, 4),
     'Section 6.1: endpoint a = (1, 3/4, 3/4) is feasible (edge weights 1/2, 1/2, 1/4; exact)')

# ---------------------------------------------------------------- Section 6.2
tt, kap = sp.symbols('t kappa', positive=True)
bsym = 2 / sp.pi
Af = 1 + bsym * sp.atan(tt)
f = Af**2 * sp.sqrt(1 + tt**2) - Af - tt / kap
f2claim = (Af**2 + 2 * bsym**2) / (1 + tt**2)**sp.Rational(3, 2) + 2 * bsym * tt / (1 + tt**2)**2
R.ok(sp.simplify(sp.diff(f, tt, 2) - f2claim) == 0, "Section 6.2: f'' formula (symbolic)")
R.ok(sp.simplify(f.subs(tt, 0)) == 0 and sp.simplify(sp.diff(f, tt).subs(tt, 0) - (bsym - 1 / kap)) == 0,
     "Section 6.2: f(0) = 0, f'(0) = 2/pi - 1/kappa (symbolic), so forward wins for kappa >= pi/2")
random.seed(62)
bad = 0
for trial in range(3000):
    kv = mp.mpf(random.uniform(1, 4))
    yv = mp.mpf(10) ** random.uniform(-3, 2)
    Kv = kv * yv * (1 + yv)
    tv = mp.sqrt((mp.sqrt(1 + 4 * Kv**2) - 1) / 2)
    ratio = kv * yv * (1 + 2 / mp.pi * mp.atan(tv)) / tv
    fv = (1 + 2 / mp.pi * mp.atan(tv))**2 * mp.sqrt(1 + tv * tv) - (1 + 2 / mp.pi * mp.atan(tv)) - tv / kv
    myo = mp.pi / (2 * kv * yv)
    fwd = H(kv * yv * (1 + yv), mp.pi / 2, mp.mpf(1))
    if abs(fwd / myo - ratio) > 1e-20 * (1 + ratio) or ((ratio > 1) != (fv > 0)):
        bad += 1
R.ok(bad == 0, 'Section 6.2: margin ratio kappa y A(t)/t and "ratio > 1 iff f(t) > 0" (test, 3000 random)')

R.finish()
