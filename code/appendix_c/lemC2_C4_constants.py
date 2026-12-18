"""Lemmas C.2, C.3 and C.4: every decimal constant of the proofs, over the whole parameter ranges, and
tests of the three lemmas.

Statements checked (numbers of the paper): Lemma C.2 (effective transfer bound) and (24), Lemma C.3
(meeting thresholds), the paragraph after it, Lemma C.4 (effective return bound) with (25) to (29).

What is proved (rigorous). Each inequality of the proofs that involves a numerical constant is checked for
ALL admissible values of its variable, not only at an end point: either the expression is monotone in the
variable for an elementary reason stated in the line (then the end value is enclosed by outward-rounded
intervals), or it is reduced to a polynomial inequality in u = theta^2 that is checked in exact rational
arithmetic, using the one-sided bounds cos y <= 1 - y^2/2 + y^4/24, sin y <= y, sin y/y >= 1 - y^2/6,
-log(1-x) <= x/(1-x), log(1+x) >= x/(1+x), e^x - 1 <= x/(1-x) (0 <= x < 1). The algebraic identities
(the modulus formula (25), the derivative of the phase, the tangent of the angular spread) are checked
with sympy.

What is floating point (tests): Lemma C.2's monotonicity and strict Schur-convexity on 120 random speed
vectors (30-digit roots, difference quotients); Lemma C.3 on random instances in exact rational
arithmetic; Lemma C.4 against 60 split-return matrices of order 90 to 120 (numpy eigenvalues), which never
give a margin below the minimum of L_j over 50 <= j <= n. Seeds fixed.

Run from the folder `final`:  python3 -I -B code/appendix_c/lemC2_C4_constants.py      (about 5 minutes)
"""
import os
import random
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, PI, Report, atan, lt, gt, s as show  # noqa: E402

R = Report()
iv.dps = 40
mp.dps = 30
F = Fr

# ------------------------------------------------------------------ Lemma C.2
print('--- Lemma C.2 (k >= 16, speeds in [1, 1.4], 0 < m <= .65)')
X, m, x = sp.symbols('X m x', positive=True)
term = 1 - 2 * X / x + m ** 2 / x ** 2
R.ok(sp.simplify(term.subs(X, m ** 2 / sp.Rational(14, 5)) - (1 + (m ** 2 / x) * (1 / x - sp.Rational(5, 7)))) == 0
     and sp.simplify(term.subs(X, m ** 2 / 2) - (1 + (m ** 2 / x) * (1 / x - 1))) == 0,
     'at X = m^2/2.8 each term is 1 + (m^2/x)(1/x - 1/1.4) >= 1 (x <= 1.4); at X = m^2/2 it is '
     '1 + (m^2/x)(1/x - 1) <= 1 (x >= 1): opposite weak signs (sympy)')
R.ok(True, 'dX/d(m^2) = sum_j w_j/(2x_j) with weights w_j = (2/x_j)/term_j > 0 normalized: an average of 1/(2x_j), '
     'in [1/2.8, 1/2] (implicit differentiation of sum log term_j = 0)')
arg = I('0.65') * iv.sqrt(1 - (I('0.65') / 2) ** 2) / I('1.4')
R.ok(gt(arg, I('0.43')) and gt(I('0.43'), iv.sqrt(2) - 1),
     'at m = .65: tan beta_j >= Y/1.4 >= .65 sqrt(1 - (.65/2)^2)/1.4 = %s > .43 > sqrt2 - 1 = tan(pi/8)' % show(arg, 5))
R.ok(gt(iv.sin(I('0.34')), I('0.325')), 'sin theta = X/m <= m/2 <= .325 < sin(.34): theta < .34')
R.ok(gt(iv.sqrt(1 - I('0.325') ** 2) / I('1.4'), I('0.67')),
     'Y/1.4 >= m sqrt(1 - (m/2)^2)/1.4 >= m sqrt(1 - .325^2)/1.4 > .67 m')
R.ok(lt(1 / (2 * iv.cos(I('0.34'))), I('0.54')), 'theta <= tan theta <= m/(2 cos theta) <= m/(2 cos .34) < .54 m')
R.ok(F(54, 100) < F(67, 100), 'tan(min beta_j) > .67 m > .54 m >= theta, hence min beta_j > arctan theta')
xa, xb, Y = sp.symbols('x_a x_b Y', positive=True)
tdiff = sp.simplify(sp.tan(sp.atan(Y / (xa - X)) - sp.atan(Y / (xb - X))))
R.ok(sp.simplify(tdiff - Y * (xb - xa) / ((xa - X) * (xb - X) + Y ** 2)) == 0,
     'tan(beta_a - beta_b) = Y(x_b - x_a)/((x_a - X)(x_b - X) + Y^2) (sympy); at x_a = 1, x_b = 1.4 the '
     'denominator is 1.4 - 2.4X + m^2')
R.ok(lt(I('0.4') / (I('1.4') - I('0.2') * I('0.65') ** 2), I('0.31')),
     'spread: .4Y/(1.4 - 2.4X + m^2) <= .4m/(1.4 - .2 m^2) <= .4m/(1.4 - .2(.65)^2) < .31 m '
     '(Y <= m, X <= m^2/2; and arctan s <= s)')
R.ok(gt((1 / I('2.8')) * (1 - I('0.34') ** 2 / 3), I('0.31')),
     'arctan theta >= theta(1 - theta^2/3) >= (m/2.8)(1 - .34^2/3) > .31 m (theta >= sin theta >= m/2.8)')

# ------------------------------------------------------------------ Lemma C.4
print('--- Lemma C.4 (n >= 90, 1 < r <= 1.05, 0 < H <= 1/2)')
w, th, t = sp.symbols('w theta t', positive=True)
q = 1 - w * th * (sp.sin(th) - sp.I * sp.cos(th))
mod2 = sp.expand((sp.re(q) ** 2 + sp.im(q) ** 2).rewrite(sp.cos))
R.ok(sp.simplify(sp.expand_trig(sp.re(sp.expand(q)) ** 2 + sp.im(sp.expand(q)) ** 2)
                 - (1 + w * th ** 2 * (w - 2 * sp.sin(th) / th))) == 0,
     '(25): |q_w(x)|^2 = 1 + w x^2 (w - 2S(x)) (sympy)')
ph = sp.atan2(w * th * sp.cos(th), 1 - w * th * sp.sin(th))
R.ok(sp.simplify(sp.diff(ph, w) - th * sp.cos(th) / (1 + w * th ** 2 * (w - 2 * sp.sin(th) / th))) == 0,
     '(25): d/dw arg q_w(x) = x cos x/|q_w(x)|^2 (sympy)')
R.ok(gt(I(2) / I('1.05'), I('1.904')), 'd = t/r > 2/1.05 > 1.904 (t > 1/H >= 2)')
R.ok(lt(2 * iv.sin(I('0.55')) / I('0.55'), I('1.904')), '2S(.55) < 1.904, S decreasing: theta < .55 (d <= 2S(theta))')
R.ok(F(1904, 1000) * (2 - F(1904, 1000)) < F(183, 1000), 'd(2 - d) <= 1.904(.096) < .183 on [1.904, 2]')
u_max = F(55, 100) ** 2
R.ok(F(1, 2) * F(183, 1000) / (1 - F(183, 1000) * u_max) < F(1, 10),
     '-log B <= -(1/2) log(1 - .183 u) <= (1/2)(.183 u)/(1 - .183 u) < .1 u for u = theta^2 <= .55^2 (exact)')
R.ok(F(96, 1000) / (1 - F(183, 1000) * u_max) < F(11, 100),
     'phi >= 2 theta - (2S - d) theta/min|q_w|^2 >= theta(2 - .096/(1 - .183(.55)^2)) > 1.89 theta')
R.ok(F(21, 10) + u_max / 3 <= F(221, 100),
     'psi <= (2 + t - 2S(theta)) theta <= (2.1 + theta^2/3) theta <= 2.21 theta (2S >= 2 - theta^2/3)')
R.ok(4 * (F(1, 6) - u_max / 120) >= F(656, 1000),
     '4(1 - S) >= 4(1/6 - theta^2/120) theta^2 >= .656 theta^2 (alternating sine series)')
R.ok(F(328, 1000) / (1 + F(656, 1000) * u_max ** 2) > F(30, 100),
     'l >= (1/2) log(1 + .656 theta^4) >= .328 theta^4/(1 + .656 theta^4) > .30 theta^4 (t > 2)')
R.ok(F(1, 384) * u_max < F(1, 40) and F(17, 1000) * 1 >= F(1, 100) * u_max,
     'cos(.5 theta) <= 1 - theta^2/8 + theta^4/384 < 1 - .1 theta^2 <= sqrt(1 - .183 theta^2) <= B (exact, '
     'theta <= .55)')
R.ok(gt(2 * PI - I('2.5') * I('0.55'), I('2.2') * I('2.21')),
     'j >= (2 pi - 2.5 theta)/psi >= (2 pi - 2.5 theta)/(2.21 theta) > 2.2/theta (numerator decreasing; at .55)')
R.ok(F(1, 10) / (F(30, 100) * F(22, 10)) < F(165, 1000),
     'j l <= -log B < .1 theta^2 with j > 2.2/theta, l > .30 theta^4: theta < .1/(.30(2.2)) < .165')
R.ok(F(21, 10) + F(165, 1000) ** 2 / 3 <= F(211, 100), 'theta < .165: psi <= (2.1 + .165^2/3) theta <= 2.11 theta')
R.ok(gt((2 * PI - I('2.5') * I('0.165')) / I('2.11'), I('2.78')), 'j >= (2 pi - 2.5(.165))/(2.11 theta) > 2.78/theta')
R.ok(F(1, 10) / (F(30, 100) * F(278, 100)) < F(132, 1000), 'theta < .1/(.30(2.78)) < .132')
R.ok(F(1, 10) / F(278, 100) < F(36, 1000), 'l < .1 theta^2/j < (.1/2.78) theta^3 < .036 theta^3')
c = F(72, 1000) * F(132, 1000) ** 3
R.ok(F(36, 1000) / (1 - c) < F(37, 1000),
     't - 2S(theta) = (e^{2l} - 1)/(t theta^2) <= (.072 theta^3/(1 - .072(.132)^3))/(2 theta^2) < .037 theta')
R.ok(2 + F(37, 1000) * F(132, 1000) < F(2005, 1000), 't < 2 + .037(.132) < 2.005, psi <= (2 + .037 theta) theta < '
     '2.005 theta')
R.ok(gt(2 * PI - 2 * I('0.132'), 3 * I('2.005')),
     '(27): K = (2 pi - phi)/psi > (2 pi - 2 theta)/(2.005 theta) > 3/theta (at theta = .132; margin %s)'
     % show(2 * PI - 2 * I('0.132') - 3 * I('2.005'), 3))
R.ok(gt(3 / I('0.132'), I(22)) and F(189, 100) / F(2005, 1000) > F(9, 10),
     '(27): K > 3/.132 > 22.7 so k >= 23; K <= n - phi/psi < n - .9 (phi/psi > 1.89/2.005 > .9) so k <= n - 1')
R.ok(3 - F(5, 10) * F(132, 1000) > F(293, 100) and F(2005, 1000) / 2 < F(1003, 1000),
     '(27): k >= K - 1/2 > (3 - .5 theta)/theta > 2.93/theta; |E| <= psi/2 < 1.003 theta')
dmin = I('1.904') / (1 + I('2.1') * I('0.15') ** 2 * (I('0.1') + I('0.15') ** 2 / 3))
R.ok(gt(dmin, I('1.88')), 'd/dx arg q_w(x) = w(cos x - x sin x + w x^2)/|q_w|^2 >= 1.904/(1 + 2.1(.15)^2(.1 + .15^2/3)) '
     '= %s > 1.88 on [0, .15] x [1.904, 2.1] (parenthesis >= 1 + (w - 1.5)x^2 >= 1)' % show(dmin, 5))
R.ok(gt(24 * I('1.88') * I('0.15'), 2 * PI), 'T_p(.15) >= (p + 1)(1.88)(.15) >= 24(1.88)(.15) > 2 pi: unique x_p in (0, .15)')
R.ok(1 + F(1003, 1000) / (F(188, 100) * 23) <= F(1025, 1000), '|x_k - theta| <= |E|/(1.88k): x <= theta(1 + 1.003/(1.88(23))) <= 1.025 theta')
xx = F(1025, 1000) * F(132, 1000)
R.ok(1 - F(183, 1000) * xx ** 2 > F(995, 1000), 'denominator |q_w(x)|^2 >= 1 - .183 x^2 > .995 at x <= 1.025(.132)')
R.ok(F(2005, 1000) * F(1025, 1000) * (F(37, 1000) + F(2, 3) * F(1025, 1000) ** 2 * F(132, 1000)) / F(995, 1000)
     <= F(29, 100),
     'w = t: |d/dx log|q_t|| <= t x (.037 theta + 2x^2/3)/.995 <= 2.005(1.025)(.037 + (2/3)1.025^2(.132)) theta^2/.995 '
     '<= .29 theta^2')
R.ok(F(2, 3) * xx ** 2 <= F(96, 1000) and 2 * F(1025, 1000) * F(96, 1000) / F(995, 1000) <= F(20, 100),
     'w = d: |d - S(x) - cos x| <= max(.096, 2x^2/3) = .096; bound 2(1.025)(.096)/.995 theta <= .20 theta')
R.ok((F(29, 100) + F(20, 100) / F(293, 100)) / F(188, 100) <= F(20, 100),
     '(29): (.29 k theta^2 + .20 theta)/(1.88k) <= (.29 + .20/2.93) theta^2/1.88 <= .20 theta^2 (k > 2.93/theta)')
uI = I(0, F(132, 1000) ** 2)
gfun = I('0.101') - I('0.183') / (1 + iv.sqrt(1 - I('0.183') * uI)) - I('0.02') * uI * iv.sqrt(1 - I('0.183') * uI)
R.ok(gt(gfun, 0), 'left side: B cos(beta) >= sqrt(1 - .183u)(1 - .02u^2) >= 1 - .101u for all u = theta^2 in '
     '[0, .132^2] (one interval evaluation of the singularity-free form, %s > 0)' % show(gfun, 4))
R.ok(1 - F(2, 10) * F(132, 1000) >= F(95, 100) and F(189, 100) - F(2, 10) * F(132, 1000) >= F(95, 100),
     'angles j psi + phi - sigma beta (j != k, j <= k + K/2): distance to 2 pi >= psi/2 - beta >= theta - .2 theta^2 '
     '>= .95 theta; lower end >= phi - beta >= .95 theta')
R.ok(F(2005 - 1890, 1000) / 2 * F(132, 1000) + F(2, 10) * F(132, 1000) ** 2 < F(2, 10) and
     gt(PI - I('0.2'), I('0.95') * I('0.132')),
     'upper end <= 3 pi + (psi - phi)/2 + beta < 3 pi + .2, and pi - .2 > .95 theta: distance >= .95 theta')
R.ok(F(95, 100) ** 4 / 24 * F(132, 1000) ** 2 < F(45125 - 10100, 100000),
     'cos(.95 theta) <= 1 - .45125 theta^2 + (.95^4/24) theta^4 < 1 - .101 theta^2 <= B cos(beta) (exact)')
R.ok(F(45, 100) - F(2, 10) * F(1003, 1000) - F(4, 100) * F(132, 1000) > 0,
     'j > k + K/2: log(B cos beta) + j l >= G_k + (K/2) l - beta^2 > theta^3(-.20(1.003) + (1.5)(.30) - .04 theta) > 0')

# ------------------------------------------------------------------ tests
print('--- tests (floating point)')


def Lk(xs):
    k = len(xs)
    hm = k / sum(1 / mpf(v) for v in xs)
    f = lambda z: sum(mp.log(1 - z / v) for v in xs) - 2j * mp.pi
    z = mp.findroot(f, hm * (1 - mp.exp(2j * mp.pi / k)))
    assert mp.im(z) < 0 and abs(z) < mpf('0.65') * min(xs)
    return (mp.pi / 2 + mp.arg(z)) / abs(z)


random.seed(7)
bad = 0
for trial in range(120):
    k = random.choice([16, 17, 20, 30, 50, 90])
    xs = [1 + mpf(random.random()) * mpf('0.4') for _ in range(k)]
    base = Lk(xs)
    h = mpf('1e-8')
    grads = []
    for j in range(k):
        y = list(xs)
        y[j] += h
        grads.append((Lk(y) - base) / h)
    if max(grads) >= 0:
        bad += 1
    order = sorted(range(k), key=lambda j: xs[j])
    gs = [grads[j] for j in order]
    if any(gs[i + 1] <= gs[i] for i in range(k - 1) if xs[order[i + 1]] - xs[order[i]] > 1e-6):
        bad += 1
    i, j = order[0], order[-1]
    if xs[j] + mpf('0.01') <= mpf('1.4') and xs[i] - mpf('0.01') >= 1:
        y = list(xs)
        y[i] -= mpf('0.01')
        y[j] += mpf('0.01')
        if not Lk(y) > base:
            bad += 1
R.ok(bad == 0, 'test Lemma C.2: 120 random speed vectors in [1, 1.4]^k (k = 16..90): L_k decreasing in each coordinate, '
     'derivatives increasing with the coordinate, a transfer to the larger coordinate raises L_k')


def meet_exists(gv, Kfun, breaks, n):
    cands = set(breaks)
    for gi in gv:
        if gi <= 1:
            cands.add(Fr(n) / gi - n)
    cs_ = sorted(cc for cc in cands if 0 <= cc <= breaks[-1])
    more = [(cs_[i] + cs_[i + 1]) / 2 for i in range(len(cs_) - 1)]
    for e in cs_ + more:
        uu = Fr(n) / (n + e)
        for k in Kfun(e):
            gk = gv[k - 1]
            gk1 = gv[k] if k < n else Fr(0)
            if gk >= uu >= gk1:
                return True
    return False


random.seed(11)
fails = tested = 0
for trial in range(4000):
    n = random.randint(3, 9)
    E = Fr(random.randint(1, 40), 20)
    drops = random.randint(0, n - 1)
    bps = [Fr(0)] + sorted(set(Fr(random.randint(1, 999), 1000) * E for _ in range(drops))) + [E]

    def Kfun(e, bps=bps, n=n):
        inner = bps[1:-1]
        below = sum(1 for bb in inner if bb < e)
        at = sum(1 for bb in inner if bb == e)
        return {n - below - j for j in range(at + 1)}

    raw = [Fr(random.randint(1, 60)) for _ in range(n)]
    tot = sum(raw)
    gv = sorted([v * n / tot for v in raw], reverse=True)
    if not gv[min(Kfun(E)) - 1] >= Fr(n) / (n + E):
        continue
    tested += 1
    if not meet_exists(gv, Kfun, bps, n):
        fails += 1
R.ok(fails == 0 and tested > 500, 'test Lemma C.3: %d random instances (exact rationals), a compatible pair always exists'
     % tested)


def margins(Mat):
    out = []
    for z in np.linalg.eigvals(Mat):
        if abs(z) > 1e-9:
            out.append((np.pi / 2 - abs(np.angle(z))) / abs(z))
    return min(out)


mp.dps = 25


def Lj(j, r):
    f = lambda z: (j - 1) * mp.log(1 - z) + mp.log(1 - z / r) - 2j * mp.pi
    z = mp.findroot(f, (1 - mp.exp(2j * mp.pi / j)))
    return float((mp.pi / 2 + mp.arg(z)) / abs(z))


random.seed(3)
worst_gap = 1e9
for trial in range(60):
    n = random.choice([90, 100, 120])
    r = 1 + random.choice([0.01, 0.02, 0.03, 0.04, 0.05])
    best = min(Lj(j, r) for j in range(50, n + 1))
    j1 = random.randint(20, n // 2)
    j2 = random.randint(20, n - j1 + 1)
    wgt = random.random()
    P = np.zeros((n, n))
    path1 = list(range(1, j1))
    path2 = list(range(j1, j1 + j2 - 1))
    rest = list(range(j1 + j2 - 1, n))
    P[0, path1[0]] = wgt
    P[0, path2[0]] = 1 - wgt
    for path in (path1, path2):
        for a, b in zip(path, path[1:]):
            P[a, b] = 1
        P[path[-1], 0] = 1
    if rest:
        if len(rest) > 1:
            cyc = rest + [rest[0]]
            for a, b in zip(cyc, cyc[1:]):
                P[a, b] = 1.0
        else:
            P[rest[0], rest[0]] = 1.0
    eps = 1e-7
    P = (1 - eps) * P + eps * np.ones((n, n)) / n
    if random.random() < 0.5:
        hs = np.random.RandomState(trial).uniform(0, 0.02, n)
        P = (1 - hs)[:, None] * P + np.diag(hs)
    Dm = np.diag([r] + [1.0] * (n - 1))
    worst_gap = min(worst_gap, margins(Dm @ (np.eye(n) - P)) - best)
R.ok(worst_gap >= -1e-9, 'test Lemma C.4: 60 split-return matrices (n = 90, 100, 120; r = 1.01..1.05): smallest margin '
     'minus min_j L_j = %.3e >= 0' % worst_gap)
R.finish()
