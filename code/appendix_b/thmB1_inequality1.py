"""Theorem B.1, first inequality: G_j < 1 for 3 <= j <= 24 on whole angle intervals, except j = k at t_k.

Statement checked (numbers of the paper): Theorem B.1, item 1 of its proof ("For j >= 3, G_j < 1 except
at j = k and a single angle t_k where G_k = 1"), on the ranges of the certificate: t in [.314, 1.571]
for k = 9 (ten goods; the sector bound gives t >= pi/10 > .314) and t in [.1, 1.571] for k = 10 (the
range (0, .1] and all j >= 25 are covered by the analytic tail bounds, checked in thmB1_constants.py).
The interval [.314 or .1, 1.571] contains [., pi/2].

G_j(t, h) = Re[(1 + i tan t) z^(-j)], z = 1 - (t/h)(sin t + i cos t), computed as A_j - sin(t) B_j with
the recursion of the text (no division by cos t). The value of h is the certified h-box of H_k (width
about 8e-31, module split_constants), so each inequality holds for every h in the box, in particular
at h = H_k.

What is proved (rigorous, interval arithmetic): the interval [start, 1.571] is bisected; a cell is
accepted when, for every 3 <= j <= 24, one of the following holds over the whole cell and h-box:
  (a) the interval value of G_j is < 1;
  (b) the mean-value bound G_j(mid) + G_j'(cell) (t - mid) is < 1 (G_j' by forward differentiation);
  (c) j = k, the cell lies in the switch box [c - .0005, c + .0005] (c = .3221 or .29217) and
      d2G_k/dt2 < 0 on the cell.
Separately: d2G_k/dt2 < 0 on the whole switch box (bisected), and the certified t-box of t_k lies in the
switch box. With the tangency certificate of split_constants (G_k' > 0 at the left end of the t-box,
< 0 at the right end, maximum over the t-box equal to one exactly at h = H_k), G_k(., H_k) < 1 on the
switch box except at t_k. The number of accepted cells depends on the subdivision; the text prints the
counts of this program (516 and 1009), and the program checks that its counts equal them.

Rounding: mpmath `iv` at 50 digits (outward rounding) via code/lib/intervals.py; sin and cos of
intervals are mpmath's outward-rounded interval functions; derivatives by forward-mode jets with
interval components (code/lib/split_constants.py).

Run from the folder `final`:  python3 -I -B code/appendix_b/thmB1_inequality1.py      (about 2 minutes)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, PI, Report, lt  # noqa: E402
from split_constants import Jet, geometry, enclose_split  # noqa: E402

R = Report()
iv.dps = 50
mp.dps = 50
JMAX = 24


def cell_ok(lo, hi, h, k, switch):
    """Acceptance test of one cell for all 3 <= j <= JMAX (stops at the first unresolved j)."""
    T = iv.mpf([lo, hi])
    mid = iv.mpf((lo + hi) / 2)
    disp = T - mid
    sJ, dJ, mJ, qJ, UJ = geometry(Jet.var(T), h)
    s0, d0, m0, q0, U0 = geometry(mid, h)
    d2J, d20 = dJ * dJ, d0 * d0
    inside = switch[0] <= lo and hi <= switch[1]
    A, B = 1, 0
    A0, B0 = 1, 0
    for j in range(1, JMAX + 1):
        A, B = (qJ * A - mJ * d2J * B) / UJ, (mJ * A + qJ * B) / UJ
        A0, B0 = (q0 * A0 - m0 * d20 * B0) / U0, (m0 * A0 + q0 * B0) / U0
        if j < 3:
            continue
        G = A - B * sJ if isinstance(B, Jet) else A - sJ * B
        if G.v.b < 1:
            continue
        if (A0 - s0 * B0 + G.d * disp).b < 1:
            continue
        if j == k and inside and G.e.b < 0:
            continue
        return False
    return True


def cover(lo, hi, h, k, switch, depth=0):
    if cell_ok(lo, hi, h, k, switch):
        return 1
    if depth > 40:
        raise ArithmeticError('unresolved cell [%s, %s]' % (lo, hi))
    m = (lo + hi) / 2
    return cover(lo, m, h, k, switch, depth + 1) + cover(m, hi, h, k, switch, depth + 1)


def concave(lo, hi, h, k, depth=0):
    """d2G_k/dt2 < 0 on [lo, hi] x h-box; returns the number of cells."""
    sJ, dJ, mJ, qJ, UJ = geometry(Jet.var(iv.mpf([lo, hi])), h)
    d2J = dJ * dJ
    A, B = 1, 0
    for _ in range(k):
        A, B = (qJ * A - mJ * d2J * B) / UJ, (mJ * A + qJ * B) / UJ
    G = A - B * sJ
    if G.e.b < 0:
        return 1
    if depth > 30:
        raise ArithmeticError('concavity unresolved')
    m = (lo + hi) / 2
    return concave(lo, m, h, k, depth + 1) + concave(m, hi, h, k, depth + 1)


printed = {9: 516, 10: 1009}
for k, start, centre in ((9, '0.314', '0.3221'), (10, '0.1', '0.29217')):
    K = enclose_split(k)
    h, tbox = K['H'], K['t']
    sw = (mpf(centre) - mpf('0.0005'), mpf(centre) + mpf('0.0005'))
    print('k = %d: h-box %s .. %s' % (k, mp.nstr(mpf(h.a), 35), mp.nstr(mpf(h.b), 35)))
    R.ok(sw[0] < mpf(tbox.a) and mpf(tbox.b) < sw[1], 'k = %d: the t-box of t_k lies in the switch box [%s -+ .0005]' % (k, centre))
    nconc = concave(sw[0], sw[1], h, k)
    R.ok(nconc == 1, 'k = %d: d2G_k/dt2 < 0 on the switch box for every h in the h-box (%d cell(s); printed 1)' % (k, nconc))
    hi_end = mpf('1.571')
    R.ok(lt(PI / 2, I('1.571')), '1.571 > pi/2: the range contains [%s, pi/2)' % start)
    n = cover(mpf(start), hi_end, h, k, sw)
    R.ok(n == printed[k], 'k = %d: G_j < 1 for 3 <= j <= 24 on [%s, 1.571] except G_k on the switch box '
         '(%d accepted cells; printed %d)' % (k, start, n, printed[k]))
    R.note('with the tangency certificate: G_k(., H_k) < 1 on the switch box except at t_k, so item 1 holds for k = %d' % k)

R.finish()
