"""Appendix E, Theorem E.1: which crossing gives the best one-fast design at finite n, and expansion (38).

One-fast designs (a, u, ..., u), u = 1 - s eta^p, a = u + s eta^(p-1), eta = 1/n. F_k(s) is the forward point
margin H_delta of the first-harmonic root of the k-cycle through the fast good, the root of
(k - 1) log(1 - z/u) + log(1 - z/a) = 2 pi i (Newton's method, mpmath, 50 digits). For each discount and n:
all crossings s_{j,n} of F_{n-j} and F_{n-j-1} (secant method), their values V_j, a check that every crossing
lies on the lower envelope of the whole design (all lengths in a window n - J..n, a geometric grid of
shorter lengths through the fast good, the cycles avoiding the fast good and the two-cycle), and the best
index argmax_j V_j, compared with the index l of Theorem E.1.
Discounts: delta_c (p = 4), 1.25, 1.5, 2, 3, 10, and the two discounts with 4 s* = 1 and 4 s* = 2 (the
integer branch of the proof); sizes n = 100, 300, 1000, 3000, 10^4, 3 x 10^4, 10^5.
Also: at delta = 1.5 the scaled gap (V_20 - V_21) n^4 at five sizes, its fit c4 + c5/n + c6/n^2 with
c4 = (s*/2)(21 - 4 s*), and the residual of expansion (38), [F_{n-j}(s) - h_n - eta^3(...) - eta^4(...)] n^5,
which settles as n doubles (delta = 2 and 1.5, j = 0, 3, 20).
All of this is floating point: numerical evidence for an asymptotic statement, not a proof. Theorem E.1
gives no threshold in n; these runs show how late the stated index can take over (see also
code/appendix_e/index_switch.py).

Run from the folder final:  python3 -I -B code/appendix_e/crossing_index.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import Report  # noqa: E402

import mpmath as mp  # noqa: E402

mp.mp.dps = 50
R = Report()
TWO_PI_I = 2j * mp.pi


def Hd(z, delta):
    m = abs(z)
    th = mp.pi / 2 - abs(mp.arg(z))
    w = mp.sqrt(delta**2 * (mp.sqrt(1 + 4 * m**2 / delta**2) - 1) / 2)
    return (th + mp.atan(w / delta)) / w


def root(k, a, u):
    z = u * (1 - mp.expj(2 * mp.pi / k))
    for _ in range(60):
        f = (k - 1) * mp.log(1 - z / u) + mp.log(1 - z / a) - TWO_PI_I
        dz = f / (-(k - 1) / (u - z) - 1 / (a - z))
        z -= dz
        if abs(dz) < abs(z) * mp.mpf(10)**(-mp.mp.dps + 5):
            break
    assert mp.im(z) < 0
    return z


def speeds(s, n, p):
    eta = mp.mpf(1) / n
    u = 1 - s * eta**p
    return u + s * eta**(p - 1), u


def Fk(k, s, n, p, delta):
    a, u = speeds(s, n, p)
    return Hd(root(k, a, u), delta)


def hk(k, delta):
    return Hd(1 - mp.expj(2 * mp.pi / k), delta)


def coefA(delta, p):
    if p == 2:
        return mp.pi**2 * (mp.mpf(1) / 12 + 1 / delta**2 - mp.mpf(4) / (3 * delta**3))
    return mp.pi**4 * (mp.mpf(7) / 720 - 1 / (6 * delta**2) + mp.mpf(4) / (9 * delta**3) - 5 / delta**4
                       + mp.mpf(128) / (15 * delta**5))


def crossing(j, n, p, delta, sst):
    eta = mp.mpf(1) / n
    s0 = sst + eta * ((p - 1) * (j + mp.mpf(1) / 2) * sst + (2 * sst**2 if p == 2 else 0))
    g = lambda s: Fk(n - j, s, n, p, delta) - Fk(n - j - 1, s, n, p, delta)
    x0, x1 = s0, s0 * (1 + mp.mpf('1e-4'))
    g0, g1 = g(x0), g(x1)
    for _ in range(60):
        if g1 == g0:
            break
        x2 = x1 - g1 * (x1 - x0) / (g1 - g0)
        x0, g0, x1 = x1, g1, x2
        g1 = g(x1)
        if abs(x1 - x0) < mp.mpf(10)**-22 * abs(x1):
            break
    return x1


def theorem_index(delta, p):
    if p == 4:
        return 0
    q = 16 * coefA(delta, 2)            # 4 s*
    if abs(q - 1) < mp.mpf(10)**-30:
        return 0
    return int(mp.floor(q + mp.mpf(10)**-30))


def analyse(delta, p, n, jmax):
    """Best crossing index, the values V_j and whether every crossing lies on the lower envelope."""
    sst = 2 * p * coefA(delta, p)
    jmax = min(jmax, n - 4)
    V, S = {}, {}
    j = 0
    while True:
        S[j] = crossing(j, n, p, delta, sst)
        V[j] = Fk(n - j, S[j], n, p, delta)
        best = max(V, key=lambda jj: V[jj])
        if (j >= jmax and best <= j - 4) or j >= n - 6:
            break
        j += 1
    J2 = j + 4
    env_ok = True
    for jj in V:
        sj = S[jj]
        vals = [Fk(k, sj, n, p, delta) for k in range(max(n - J2, 3), n + 1)]
        k = n - J2
        while k > 8:
            k = int(k * 0.7)
            if k >= 3:
                vals.append(Fk(k, sj, n, p, delta))
        a, u = speeds(sj, n, p)
        vals.append(Hd(u * (1 - mp.expj(2 * mp.pi / (n - 1))), delta))      # cycles avoiding the fast good
        vals.append(Hd(mp.mpc(a + u, -mp.mpf(10)**-40), delta))            # the two-cycle (real mode a + u)
        if min(vals) < V[jj] * (1 - mp.mpf(10)**-35):
            env_ok = False
    return max(V, key=lambda jj: V[jj]), V, S, env_ok


dc = mp.findroot(lambda d: d**3 + 12 * d - 16, mp.mpf('1.19'))
deltas = [('delta_c', dc, 4), ('1.25', mp.mpf('1.25'), 2), ('1.5', mp.mpf('1.5'), 2), ('2', mp.mpf(2), 2),
          ('3', mp.mpf(3), 2), ('10', mp.mpf(10), 2)]
for target, name in ((1, '4s*=1'), (2, '4s*=2')):
    deltas.append((name, mp.findroot(lambda d: 16 * coefA(d, 2) - target, mp.mpf('1.22') if target == 1 else mp.mpf('1.25')), 2))
ns = [100, 300, 1000, 3000, 10000, 30000, 100000]
R.note('discount | p | 4s* | l of Theorem E.1 | best crossing index at n = ' + ', '.join(str(n) for n in ns))
for name, delta, p in deltas:
    l = theorem_index(delta, p)
    row, allenv = [], True
    for n in ns:
        best, V, S, env_ok = analyse(delta, p, n, l + 6)
        allenv &= env_ok
        row.append(best)
    onset = None
    for n, b in zip(ns, row):
        onset = (onset or n) if b == l else None
    R.note('%-8s delta = %s  p = %d  4s* = %s  l = %d : %s' % (name, mp.nstr(delta, 10), p,
           mp.nstr(16 * coefA(delta, 2), 8) if p == 2 else '-', l, ', '.join(str(b) for b in row)))
    R.ok(allenv and row[-1] == l, '%s: every crossing j = 0..l+6 lies on the lower envelope of the one-fast design; the best '
         'index is l = %d at n = 10^5 (from n = %s on in this grid)' % (name, l, onset))

# ---------------------------------------------------------------- delta = 1.5: scaled gap
delta = mp.mpf('1.5')
sst = 4 * coefA(delta, 2)


def gap(n):
    return Fk(n - 20, crossing(20, n, 2, delta, sst), n, 2, delta) - Fk(n - 21, crossing(21, n, 2, delta, sst), n, 2, delta)


vals = {n: gap(n) * mp.mpf(n)**4 for n in (1500, 6000, 24000, 100000, 400000)}
for n, v in vals.items():
    R.note('delta = 1.5, n = %d: (V_20 - V_21) n^4 = %s' % (n, mp.nstr(v, 8)))
R.ok(vals[1500] < 0 and vals[6000] < 0 and vals[24000] > 0, 'delta = 1.5: V_21 > V_20 at n = 1500 and 6000, V_20 > V_21 at n = 24000')
pts = [50000, 100000, 200000]
M = mp.matrix([[1, mp.mpf(1) / n, mp.mpf(1) / n**2] for n in pts])
c = mp.lu_solve(M, mp.matrix([gap(n) * mp.mpf(n)**4 for n in pts]))
pred = sst / 2 * (21 - 4 * sst)
R.ok(abs(c[0] / pred - 1) < 0.005, 'delta = 1.5: fit (V_20 - V_21) n^4 = %s + %s/n + %s/n^2; c4 within 0.5%% of (s*/2)(21 - 4s*) = %s; '
     'first-order onset estimate -c5/c4 = %s' % (mp.nstr(c[0], 8), mp.nstr(c[1], 7), mp.nstr(c[2], 6), mp.nstr(pred, 8),
                                                mp.nstr(-c[1] / c[0], 6)))

# ---------------------------------------------------------------- expansion (38)
for dname, dv in (('2', mp.mpf(2)), ('1.5', mp.mpf('1.5'))):
    A = coefA(dv, 2)
    s = 4 * A
    for j in (0, 3, 20):
        res = []
        for n in (2000, 4000, 8000, 16000):
            eta = mp.mpf(1) / n
            lead = eta**3 * ((2 * A - s / 2) * j + s**2) + eta**4 * ((3 * A - s / 2) * j**2 + (j - 1) * s**2 - mp.mpf(3) / 2 * s**3)
            res.append((Fk(n - j, s, n, 2, dv) - hk(n, dv) - lead) / eta**5)
        R.ok(abs(res[3] - res[2]) * 1.6 <= abs(res[2] - res[1]) + mp.mpf('1e-6')
             and abs(res[2] - res[1]) * 1.6 <= abs(res[1] - res[0]) + mp.mpf('1e-6'),
             '(38) at delta = %s, j = %d: residual x n^5 = %s at n = 2000..16000 settles (changes shrink by >= 1.6)'
             % (dname, j, ', '.join(mp.nstr(r, 8) for r in res)))

R.finish()
