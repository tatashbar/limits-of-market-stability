"""Proposition C.6 for the cycle lengths 72 <= k <= 299: every tie q_k, its value C_k and the number
B_k, enclosed in intervals; the first three rows of the bands (33).

Statement checked (numbers of the paper): Proposition C.6, equation (33), rows 72-90, 91-187, 188-299, and
the values of the table of Theorem 7.1 at n = 90 and n = 203 that come from the ties.

Definitions (text): for k >= 72, q_k solves L(1/k, q) = L(1/(k+1), q) = C_k in (0, 1/21),
a_k = q_k/(1 - q_k), B_k = (a_k C_k - a_{k+1} C_{k+1})/(C_{k+1} - C_k) - k. The switch at a_k beats the
switch at a_{k+1} exactly when n - k < B_k.

What is proved (rigorous): L(x, q) is evaluated from the Taylor coefficients g_0..g_21 of
code/lib/cycle_series.py (outward-rounded intervals) plus the bound 5 (x/R)^22/(1 - x/R), R = 1/8, for the
omitted terms (Lemma C.1). For each k = 72..300 a floating-point secant iteration only PROPOSES the tie;
the program then proves L(1/k, q) - L(1/(k+1), q) > 0 at the left end and < 0 at the right end of an
interval of width between 2e-22 and 2e-15 (the remainder bound decides; 2e-15 at k = 72). The difference is strictly decreasing in
q (its q-derivative is the integral of L_xq < -.452 over [1/(k+1), 1/k], Lemma C.1, proved in
lemC1_shape.py), so the tie is unique and lies in that interval. C_k is the interval value of
L(1/(k+1), q) over it; a_k likewise; C_{k+1} > C_k is checked; B_k is an interval evaluation. Each B_k is
shown to lie strictly inside the printed band of its row, and the program prints the hull of its own
enclosures per row (these are the bands that the text can print). The comparisons n - k < B_k need only the
integer part of B_k, which every enclosure determines.

Also printed (computed values, rigorous enclosures): the tie a_k and the optimal guarantee
(1 + a_k/n) C_k with the speeds u(1 + a_k, 1, ..., 1), u = n/(n + a_k), for n = 90 (k = 74) and n = 203
(k = 189), compared with the table of Section 7.1 (fast speed 1.047878, 1.017896; each other speed
.999462, .999911; optimal lag .50012119, .50002140).

Run from the folder `final`:  python3 -I -B code/appendix_c/propC6_ties.py      (about 20 seconds)
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, Report, lt, gt, s as show  # noqa: E402
import cycle_series as cs  # noqa: E402

R = Report()
mp.dps = 40
iv.dps = 60
M = 22
g = cs.coefficients(M)
iv.dps = 40
gm = [[(mpf(c.a) + mpf(c.b)) / 2 for c in p] for p in g]  # midpoints: proposals only


def Lval(x, q):
    x = I(x)
    q = I(q)
    acc = I(0)
    for p in reversed(g):
        acc = acc * x + cs.poly_eval(p, q)
    t = cs.tail_value(iv.mpf(x.b), M)
    return acc + iv.mpf([-t.b, t.b])


def Lfloat(x, q):
    acc = mpf(0)
    for p in reversed(gm):
        v = mpf(0)
        for c in reversed(p):
            v = v * q + c
        acc = acc * x + v
    return acc


def tie(k):
    xa, xb = mpf(1) / k, mpf(1) / (k + 1)
    f = lambda q: Lfloat(xa, q) - Lfloat(xb, q)
    qc = mp.findroot(f, (mpf('3.3') / (k + 1), mpf('3.31') / (k + 1)), solver='secant')
    for rad in ('1e-22', '1e-20', '1e-18', '1e-16', '1e-15', '1e-14'):
        ql = Fr(mp.nstr(qc - mpf(rad), 45))
        qh = Fr(mp.nstr(qc + mpf(rad), 45))
        dl = Lval(Fr(1, k), ql) - Lval(Fr(1, k + 1), ql)
        dh = Lval(Fr(1, k), qh) - Lval(Fr(1, k + 1), qh)
        if gt(dl, 0) and lt(dh, 0):
            return I(ql, qh)
    raise RuntimeError('tie not enclosed for k = %d' % k)


KMAX = 300
Q = {}
Cv = {}
A = {}
for k in range(72, KMAX + 1):
    q = tie(k)
    Q[k] = q
    Cv[k] = Lval(Fr(1, k + 1), q)
    A[k] = q / (1 - q)
R.ok(all(gt(Q[k], 0) and lt(Q[k], I(Fr(1, 21))) for k in Q) and all(lt(Q[k + 1], Q[k]) for k in range(72, KMAX)),
     'ties q_k enclosed for k = 72..%d, all in (0, 1/21), strictly decreasing in k' % KMAX)
R.ok(all(gt(Cv[k + 1], Cv[k]) for k in range(72, KMAX)), 'C_{k+1} > C_k for k = 72..%d' % (KMAX - 1))
print('     q_72 = %s, a_72 = %s, C_72 = %s' % (show(Q[72], 20), show(A[72], 20), show(Cv[72], 20)))
Bk = {}
for k in range(72, KMAX):
    Bk[k] = (A[k] * Cv[k] - A[k + 1] * Cv[k + 1]) / (Cv[k + 1] - Cv[k]) - k
wmax = max(mpf(Bk[k].b) - mpf(Bk[k].a) for k in Bk)
print('     largest width of a B_k enclosure: %s' % mp.nstr(wmax, 3))
rows = [(72, 90, '16.01426', '16.54885'), (91, 187, '15.00046', '15.99159'), (188, 299, '14.67501', '14.99576')]
for k0, k1, plo, phi in rows:
    inside = all(gt(Bk[k], I(plo)) and lt(Bk[k], I(phi)) for k in range(k0, k1 + 1))
    lo_ = min(mpf(Bk[k].a) for k in range(k0, k1 + 1))
    hi_ = max(mpf(Bk[k].b) for k in range(k0, k1 + 1))
    kl = min(range(k0, k1 + 1), key=lambda k: mpf(Bk[k].a))
    kh = max(range(k0, k1 + 1), key=lambda k: mpf(Bk[k].b))
    R.ok(inside, 'k = %d..%d: every B_k lies strictly inside the printed band (%s, %s); hull of the enclosures '
         '[%s, %s] (smallest at k = %d, largest at k = %d)' % (k0, k1, plo, phi, mp.nstr(lo_, 9), mp.nstr(hi_, 9),
                                                             kl, kh))
for k in (90, 187):
    print('     B_%d = %s' % (k, show(Bk[k], 12)))
R.ok(gt(Bk[90], 16) and gt(Bk[187], 15),
     'the two closest comparisons: B_90 > 16 (decides n = 106/107) and B_187 > 15 (decides n = 202/203)')
thr_ok = all(int(mp.floor(mpf(Bk[k].a))) == int(mp.floor(mpf(Bk[k].b))) for k in Bk)
R.ok(thr_ok, 'no enclosure contains an integer, so the integer threshold floor(B_k) is determined for every k')

# table rows of Section 7.1 at n = 90 and n = 203 (binding lengths k, k+1)
for n, k, pf, ps, pl in [(90, 74, '1.047878', '0.999462', '0.50012119'),
                         (203, 189, '1.017896', '0.999911', '0.50002140')]:
    a = A[k]
    u = n / (n + a)
    fast = u * (1 + a)
    lag = (1 + a / n) * Cv[k]
    good = (lt(abs(fast - I(pf)), I('5e-7')) and lt(abs(u - I(ps)), I('5e-7')) and lt(abs(lag - I(pl)), I('5e-9')))
    R.ok(good, 'n = %d (lengths %d, %d): a_k = %s, fast speed %s, other speeds %s, optimal lag %s; printed %s, %s, %s'
         % (n, k, k + 1, show(a, 12), show(fast, 9), show(u, 9), show(lag, 12), pf, ps, pl))
R.finish()
