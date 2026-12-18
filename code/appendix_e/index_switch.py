"""Appendix E, Theorem E.1: the size n at which the asymptotic crossing index takes over (one-fast designs).

Same computation as code/appendix_e/crossing_index.py (first-harmonic forward margins of the cycles through the
fast good, mpmath at 50 digits). For three discounts the sign of V_l - V_rival is followed in n and the change
is located by bisection on the integer n; on both sides the best index over all crossings j = 0..l+6 (and
further while needed) is recomputed with the envelope check, and the sign is checked on a grid of about 20
sizes to be a single change. Cases:
  delta = 1.5    (4 s* = 20.958, l = 20, rival 21), searched in [6000, 24000];
  delta = 3      (4 s* = 22.907, l = 22, rival 23), searched in [3000, 10000];
  4 s* = 1       (delta = 1.2002071, l = 0, rival 1), searched in [30000, 100000].
For 4 s* just below an integer d = l + 1 >= 2 the eta^5 margin of the integer branch suggests the onset
n ~ (15 s*^2 - 4 s*)/(d - 4 s*), compared with the bisection; for 4 s* = 1 the scaled margin (V_0 - V_1) n^5
rises toward 1/128.
These switch points are not printed in the text (Theorem E.1 gives no threshold); they show how late the
stated index can be reached. Floating point: numerical evidence, not a proof.

Run from the folder final:  python3 -I -B code/appendix_e/index_switch.py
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


def coefA(delta):
    return mp.pi**2 * (mp.mpf(1) / 12 + 1 / delta**2 - mp.mpf(4) / (3 * delta**3))


def crossing(j, n, delta, sst):
    eta = mp.mpf(1) / n
    s0 = sst + eta * ((j + mp.mpf(1) / 2) * sst + 2 * sst**2)
    g = lambda s: Fk(n - j, s, n, 2, delta) - Fk(n - j - 1, s, n, 2, delta)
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


def analyse(delta, n, jmax):
    sst = 4 * coefA(delta)
    V, S = {}, {}
    j = 0
    while True:
        S[j] = crossing(j, n, delta, sst)
        V[j] = Fk(n - j, S[j], n, 2, delta)
        best = max(V, key=lambda jj: V[jj])
        if (j >= jmax and best <= j - 4) or j >= n - 6:
            break
        j += 1
    J2 = j + 4
    env_ok = True
    for jj in V:
        sj = S[jj]
        vals = [Fk(k, sj, n, 2, delta) for k in range(max(n - J2, 3), n + 1)]
        k = n - J2
        while k > 8:
            k = int(k * 0.7)
            if k >= 3:
                vals.append(Fk(k, sj, n, 2, delta))
        a, u = speeds(sj, n, 2)
        vals.append(Hd(u * (1 - mp.expj(2 * mp.pi / (n - 1))), delta))
        vals.append(Hd(mp.mpc(a + u, -mp.mpf(10)**-40), delta))
        if min(vals) < V[jj] * (1 - mp.mpf(10)**-35):
            env_ok = False
    return max(V, key=lambda jj: V[jj]), env_ok


def gapfun(delta, ja, jb):
    sst = 4 * coefA(delta)
    return lambda n: (Fk(n - ja, crossing(ja, n, delta, sst), n, 2, delta)
                      - Fk(n - jb, crossing(jb, n, delta, sst), n, 2, delta))


d1 = mp.findroot(lambda d: 16 * coefA(d) - 1, mp.mpf('1.2'))
switches = {}
for name, delta, l, rival, lo, hi in (('1.5', mp.mpf('1.5'), 20, 21, 6000, 24000),
                                      ('3', mp.mpf(3), 22, 23, 3000, 10000),
                                      ('4s*=1', d1, 0, 1, 30000, 100000)):
    gap = gapfun(delta, l, rival)
    assert gap(lo) < 0 < gap(hi)
    a, b = lo, hi
    while b - a > 1:
        mid = (a + b) // 2
        if gap(mid) > 0:
            b = mid
        else:
            a = mid
    switches[name] = (a, b)
    sst = 4 * coefA(delta)
    for n in (a, b):
        best, env_ok = analyse(delta, n, l + 6)
        R.ok(best == (rival if n == a else l) and env_ok,
             'delta = %s (4s* = %s): at n = %d the best crossing index is %d (envelope check holds)'
             % (mp.nstr(delta, 8), mp.nstr(4 * sst, 8), n, best))
    step = max((hi - lo) // 20, 1)
    grid = sorted(set(list(range(lo, hi + 1, step)) + [a, b]))
    sg = [(n, gap(n) > 0) for n in grid]
    R.ok(all(not sgn for n, sgn in sg if n <= a) and all(sgn for n, sgn in sg if n >= b),
         'delta = %s: V_%d - V_%d changes sign once on a grid of %d sizes in [%d, %d], between n = %d and %d'
         % (mp.nstr(delta, 8), l, rival, len(grid), lo, hi, a, b))
    if name != '4s*=1':
        est = (15 * sst**2 - 4 * sst) / (l + 1 - 4 * sst)
        R.ok(abs(est / b - 1) < 0.03, 'delta = %s: first-order onset estimate (15s*^2 - 4s*)/(d - 4s*) = %s, within 3%% of %d'
             % (name, mp.nstr(est, 6), b))
    else:
        g4, g2 = gap(400000) * mp.mpf(400000)**5, gap(200000) * mp.mpf(200000)**5
        R.ok(abs(g4 * 128 - 1) < 0.25 and g4 > g2, '4s* = 1: (V_0 - V_1) n^5 = %s at n = 2x10^5 and %s at 4x10^5, rising toward '
             '1/128 = .0078125' % (mp.nstr(g2, 6), mp.nstr(g4, 6)))
R.note('switch points: ' + '; '.join('%s: index %s up to n = %d, index %s from n = %d' % (k, {'1.5': 21, '3': 23, '4s*=1': 1}[k], v[0],
       {'1.5': 20, '3': 22, '4s*=1': 0}[k], v[1]) for k, v in switches.items()))
R.ok(switches == {'1.5': (9274, 9275), '3': (5098, 5099), '4s*=1': (57791, 57792)},
     'switch points of the asymptotic index: 9274/9275 (delta = 1.5), 5098/5099 (delta = 3), 57791/57792 (4s* = 1)')

R.finish()
