"""Proposition C.6 for every cycle length k >= 300: one enclosure of B_k valid for all such k, the last row
of the bands (33), and the crossing index (32) for every n >= 90.

Statement checked (numbers of the paper): Proposition C.6, equations (32) and (33), and the certificate for
the unbounded range described after (33).

Method (the text's, rederived): put y = 1/(k+1) in [0, Y], Y = 1/301, and q = t y. Both ties q_k and
q_{k+1} solve L(rho y, q) = L(y, q) with rho = 1/(1-y) or 1/(1+y); dividing by (rho - 1) y^2 and using
g_0 = 1/2, g_1 = -q(1-q)/2 gives
    t = 2/(1-q) * sum_{j>=2} g_j(q) y^(j-2) (1 + rho + ... + rho^(j-1)).
With F = L(y, q) = 1/2 + yP, P = sum_{j>=1} g_j y^(j-1), D_1 = -sum_{j>=2} g_j'(q) y^(j-2),
D = -F_q/y = (1-2q)/2 + y D_1 and A = q/(1-q), integration of (AF)_q and -F_q between the two ties gives
    B_k = 1 + (int N dq)/(int D dq),  N = t(2-q)/(2(1-q)^2) + t + P/(1-q)^2 - D_1 - A D,
so B_k lies between the least and the largest value of N/D on any box that contains all
(y, q, t, rho) that occur, provided D > 0 there.

What is proved (rigorous; outward-rounded intervals, Taylor coefficients g_0..g_21 of
code/lib/cycle_series.py): the truncation bounds of the text with M = 22,
    t-sum: 5 M u^(M-2)/(R^2 (1-Y)(1 - u(M+1)/M)),  P: 5 v^(M-1)/(R(1-v)),  D_1: 5 v^(M-2)/((R-Q) R^2 (1-v)),
with R = 1/8, Q = 1/21, v = Y/R, u = v/(1-Y) (from |g_j| <= 5 R^-j, |g_j'| <= 5 R^-j/(R-Q) and
1 + ... + rho^(j-1) <= j/(1-Y)^(j-1)); the fixed-point enclosure of t (start q in [0, Q], then
q = y t, repeated until the interval stops shrinking); then N/D over the box. The range y in [0, Y] is cut
into pieces; on each piece the enclosure of t and of N/D is recomputed (a finite union of boxes still
covers every k >= 300). The program prints its band for B_k (k >= 300) and checks that it lies inside the
printed band (14.04709, 14.79030) and inside (14, 15), which is what the index argument needs.
Then (32): with the integer thresholds floor(B_k) (16 for k = 72..90, 15 for 91..187, 14 for k >= 188;
the first three from propC6_ties.py, which proves the bands of those rows), the switch values (1+a_k/n)C_k
increase in k while n - k > floor(B_k) and decrease once n - k <= floor(B_k); the program derives the
maximizing index for every n from 90 to 5000 from these thresholds and compares with (32); for n > 5000
the same comparison holds in general (printed in the output).
Test (floating point, 40 digits): B_k computed directly from the ties for several k >= 300 lies in the
band.

Run from the folder `final`:  python3 -I -B code/appendix_c/propC6_long.py      (about 10 seconds)
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, Report, lt, gt, hull, s as show  # noqa: E402
import cycle_series as cs  # noqa: E402

Rep = Report()
mp.dps = 40
iv.dps = 60
M = 22
g = cs.coefficients(M)
iv.dps = 40
dg = [cs.poly_deriv(p) for p in g]

R = I(Fr(1, 8))
Q = I(Fr(1, 21))
Y = I(Fr(1, 301))
v = Y / R
u = v / (1 - Y)
tr_t = 5 * M * u ** (M - 2) / (R ** 2 * (1 - Y) * (1 - u * (M + 1) / M))
tr_P = 5 * v ** (M - 1) / (R * (1 - v))
tr_D1 = 5 * v ** (M - 2) / ((R - Q) * R ** 2 * (1 - v))
print('     truncation bounds: t-sum %s, P %s, D_1 %s' % (show(tr_t, 3), show(tr_P, 3), show(tr_D1, 3)))
Rep.ok(lt(u * (M + 1) / M, 1), 'geometric ratio u(M+1)/M < 1')


def pm(x):
    x = iv.mpf(x)
    return iv.mpf([-x.b, x.b])


def tmap(yI, qI, rhoI):
    acc = I(0)
    for j in range(M - 1, 1, -1):
        geo = sum((rhoI ** i for i in range(j)), I(0))
        acc = acc + cs.poly_eval(g[j], qI) * yI ** (j - 2) * geo
    return 2 / (1 - qI) * (acc + pm(tr_t))


def t_enclosure(y0, y1):
    yI = I(y0, y1)
    rhoI = hull(1 / (1 + I(y1)), 1 / (1 - I(y1)))
    if y0 == 0:
        rhoI = hull(rhoI, I(1))
    qI = I(0, Fr(1, 21))
    T = None
    for it in range(30):
        Tn = tmap(yI, qI, rhoI)
        if T is not None:
            Tn = iv.mpf([max(mpf(Tn.a), mpf(T.a)), min(mpf(Tn.b), mpf(T.b))])
        if T is not None and mpf(Tn.b) - mpf(Tn.a) >= (mpf(T.b) - mpf(T.a)) * (1 - mpf('1e-6')):
            T = Tn
            break
        T = Tn
        qI = iv.mpf([max(mpf(0), mpf((I(y0) * T).a)), mpf((I(y1) * T).b)])
    qI = iv.mpf([max(mpf(0), mpf((I(y0) * T).a)), mpf((I(y1) * T).b)])
    return T, qI, yI, it + 1


def ND(T, qI, yI):
    P = I(0)
    for j in range(M - 1, 0, -1):
        P = P * yI + cs.poly_eval(g[j], qI)
    P = P + pm(tr_P)
    D1 = I(0)
    for j in range(M - 1, 1, -1):
        D1 = D1 * yI + cs.poly_eval(dg[j], qI)
    D1 = -D1 + pm(tr_D1)
    D = (1 - 2 * qI) / 2 + yI * D1
    A = qI / (1 - qI)
    N = T * (2 - qI) / (2 * (1 - qI) ** 2) + T + P / (1 - qI) ** 2 - D1 - A * D
    return N, D, P, D1


T0, q0, y0I, its = t_enclosure(Fr(0), Fr(1, 301))
print('     single box y in [0, 1/301]: t in %s after %d updates; q in %s' % (show(T0, 7), its, show(q0, 6)))
Rep.ok(gt(T0, I('3.28397')) and lt(T0, I('3.33233')),
       'single box (the text\'s certificate): 3.28397 < t < 3.33233')
N0, D0, P0, D10 = ND(T0, q0, y0I)
print('     single box: P in %s, D_1 in %s (text: -.00554 < P < .00274, -.00001 < D_1 < .01435), D in %s'
      % (show(P0, 5), show(D10, 5), show(D0, 5)))
B0 = 1 + N0 / D0
Rep.ok(gt(B0, I('14.04709')) and lt(B0, I('14.79030')), 'single box (the text\'s certificate): B_k in %s for every k >= 300, inside the printed band (14.04709, 14.79030)' % show(B0, 10))

# pieces in y (y = 1/(k+1) <= 1/301); pieces in the variable k = 1/y - 1
edges = [Fr(0)] + [Fr(1, kk + 1) for kk in (100000, 30000, 10000, 5000, 3000, 2000, 1500, 1200, 1000, 900, 800,
                                             700, 600, 550, 500, 460, 430, 400, 380, 360, 345, 330, 320, 310, 305,
                                             302, 300)]
edges = sorted(set(edges))
lo_all, hi_all = mpf(100), mpf(-100)
Tlo, Thi = mpf(100), mpf(-100)
ok_D = True
for a, b in zip(edges[:-1], edges[1:]):
    T, qI, yI, _ = t_enclosure(a, b)
    N, D, P, D1 = ND(T, qI, yI)
    ok_D = ok_D and gt(D, 0)
    B = 1 + N / D
    lo_all = min(lo_all, mpf(B.a))
    hi_all = max(hi_all, mpf(B.b))
    Tlo = min(Tlo, mpf(T.a))
    Thi = max(Thi, mpf(T.b))
Rep.ok(ok_D, 'D > 0 on every box (the ratio of integrals is a weighted average of N/D)')
Bband = iv.mpf([lo_all, hi_all])
print('     t over all pieces in [%s, %s]' % (mp.nstr(Tlo, 7), mp.nstr(Thi, 7)))
Rep.ok(gt(Bband, I('14.04709')) and lt(Bband, I('14.79030')),
       'every k >= 300: B_k in %s, inside the printed band (14.04709, 14.79030)' % show(Bband, 7))
Rep.ok(gt(Bband, 14) and lt(Bband, 15), 'every k >= 300: 14 < B_k < 15, so the integer threshold is 14')

# test: direct computation of B_k at some k >= 300 (40-digit floating point from the series)
gm = [[(mpf(c.a) + mpf(c.b)) / 2 for c in p] for p in g]


def Lf(x, q):
    acc = mpf(0)
    for p in reversed(gm):
        vv = mpf(0)
        for c in reversed(p):
            vv = vv * q + c
        acc = acc * x + vv
    return acc


def tie(k):
    f = lambda q: Lf(mpf(1) / k, q) - Lf(mpf(1) / (k + 1), q)
    return mp.findroot(f, (mpf('3.3') / (k + 1), mpf('3.31') / (k + 1)), solver='secant')


vals = []
for k in (300, 301, 400, 700, 1500, 5000, 10000, 20000, 100000):
    qa, qb = tie(k), tie(k + 1)
    Ca, Cb = Lf(mpf(1) / (k + 1), qa), Lf(mpf(1) / (k + 2), qb)
    aa, ab = qa / (1 - qa), qb / (1 - qb)
    Bv = (aa * Ca - ab * Cb) / (Cb - Ca) - k
    vals.append((k, Bv))
Rep.ok(all(lo_all < b < hi_all for _, b in vals),
       'test: B_k from the ties at k = 300, 301, 400, 700, 1500, 5000, 10^4, 2x10^4, 10^5 = %s lies in the band (1 + 4 pi^2/3 = %s)'
       % (', '.join(mp.nstr(b, 8) for _, b in vals), mp.nstr(1 + 4 * mp.pi ** 2 / 3, 8)))

# the index (32)
def thr(k):
    if 72 <= k <= 90:
        return 16
    if 91 <= k <= 187:
        return 15
    return 14


def best_index(n):
    # switch values increase from k to k+1 while n - k > thr(k), decrease once n - k <= thr(k)
    ks = list(range(72, n))
    up = [n - k > thr(k) for k in ks]  # V_k < V_{k+1}
    first_down = next(i for i, x in enumerate(up) if not x) if not all(up) else len(ks) - 1
    unimodal = all(up[:first_down]) and not any(up[first_down:])
    return ks[first_down], unimodal


def formula(n):
    return n - 16 if n <= 106 else (n - 15 if n <= 202 else n - 14)


allok = True
for n in range(90, 5001):
    k, uni = best_index(n)
    allok = allok and uni and k == formula(n)
Rep.ok(allok, '(32): for every n = 90..5000 the switch values are unimodal in k with the maximum at k = n - 16 '
       '(90..106), n - 15 (107..202), n - 14 (from 203); for every n >= 203 the same follows in general: '
       'n - k >= 17 > floor(B_k) for k <= n - 17, n - (n-16) = 16 > 15 >= floor(B_{n-16}) and '
       'n - (n-15) = 15 > 14 = floor(B_{n-15}) (n - 15 >= 188), n - k <= 14 <= floor(B_k) for k >= n - 14')
Rep.finish()
