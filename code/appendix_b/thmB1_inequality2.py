"""Theorem B.1, second inequality (the case Z <= 0) on whole angle intervals.

Statement checked (numbers of the paper): Theorem B.1, item 2 of its proof: if Z = m^2 - 4ms + 3 <= 0 then
1.10 <= t <= 1.47; with L(w) = Re w + Im w, L(S_j) > -1/R_k for all j != 2 and L(S_2) >= -1/R_k with
equality only at the first zero u_k of Z. Here m = t/h, s = sin t, d = cos t, q = 1 - ms,
U = |z|^2, S_j = sum_{l=1..j} z^(-l).

What is proved (rigorous):
  1. Exact identities (sympy, symbolic): U + 2q = Z; L(S_1) = (q + md)/U; Re S_2 = -1/U + qZ/U^2 and
     Im S_2 = md Z/U^2, so S_2 = -1/U where Z = 0 and R_k = U = (m^2 - 1)/2 there.
  2. On [.1, 1.571] (contains [pi/n, pi/2) for n = 10 with k = 9, and [.1, pi/2) for k = 10; (0, .1] is
     covered in thmB1_constants.py) bisected cells, accepted when, over the cell and the certified
     h-box: Z > 0; or the cell lies in [1.10, 1.47] and L(S_1) > -1/R_k, the tail bound
     (d - s - sqrt2 U^(-3/2))/m > -1/R_k (valid for all j >= 3: S_j lies in the disk of radius
     U^(-j/2)/m around -1/lambda, and L(-1/lambda) = (d - s)/m), and either the cell lies in
     [1.10, 1.14] or L(S_2) > -1/R_k. Here -1/R_k is the interval from the certified R_k.
  3. On [1.10, 1.14] (bisected): dZ/dt < 0 and dL(S_2)/dt > 0 for every h in the h-box. With
     u_k in (1.10, 1.14) (certified in split_constants), Z <= 0 on [1.10, 1.14] only for t >= u_k, where
     L(S_2) >= L(S_2)(u_k) = -1/R_k with equality only at u_k.
The text prints the counts of this program (92 and 91 cells, 8 derivative cells for each row); the counts
depend on the subdivision, and the program checks that its counts equal the printed ones.

Rounding: mpmath `iv` at 50 digits via code/lib/intervals.py (outward); sqrt2 enters as an interval.

Run from the folder `final`:  python3 -I -B code/appendix_b/thmB1_inequality2.py      (about 5 seconds)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import sympy as sp  # noqa: E402
from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, Report, s as show  # noqa: E402
from split_constants import Jet, geometry, enclose_split  # noqa: E402

R = Report()
iv.dps = 50
mp.dps = 50

# ------------------------------------------------------------------ 1. identities
print('1. Exact identities')
t_, m_ = sp.symbols('t m', positive=True)
s_, d_ = sp.sin(t_), sp.cos(t_)
q_ = 1 - m_ * s_
U_ = q_ ** 2 + m_ ** 2 * d_ ** 2
Z_ = m_ ** 2 - 4 * m_ * s_ + 3
w_ = (q_ + sp.I * m_ * d_) / U_          # 1/z with z = q - i m d
S2 = sp.expand_complex(w_ + w_ ** 2)
R.ok(sp.simplify(sp.trigsimp(U_ + 2 * q_ - Z_)) == 0, 'U + 2q = Z (exact)')
R.ok(sp.simplify(sp.re(sp.expand_complex(w_)) + sp.im(sp.expand_complex(w_)) - (q_ + m_ * d_) / U_) == 0,
     'L(S_1) = (q + md)/U (exact)')
R.ok(sp.simplify(sp.trigsimp(sp.re(S2) - (-1 / U_ + q_ * Z_ / U_ ** 2))) == 0 and
     sp.simplify(sp.trigsimp(sp.im(S2) - m_ * d_ * Z_ / U_ ** 2)) == 0,
     'Re S_2 = -1/U + qZ/U^2 and Im S_2 = md Z/U^2 (exact): S_2 = -1/U where Z = 0')
R.ok(sp.simplify(sp.trigsimp((U_ - (m_ ** 2 - 1) / 2) - Z_ / 2)) == 0,
     'U - (m^2 - 1)/2 = Z/2 (exact): R_k = U(u_k, H_k) = ((u_k/H_k)^2 - 1)/2')
R.ok(sp.simplify(sp.trigsimp(sp.expand_complex(-1 / (m_ * (s_ + sp.I * d_))) - (-s_ + sp.I * d_) / m_)) == 0,
     '-1/lambda = (-s + i d)/m, so L(-1/lambda) = (d - s)/m (exact)')

SQ2 = iv.sqrt(2)
A_RANGE = (mpf('1.10'), mpf('1.47'))
D_RANGE = (mpf('1.10'), mpf('1.14'))


def parts(T, h):
    s, d, m, q, U = geometry(T, h)
    Z = m * m - 4 * m * s + 3
    re1, im1 = q / U, m * d / U
    LS1 = re1 + im1
    LS2 = re1 + im1 + (re1 * re1 - im1 * im1) + 2 * re1 * im1
    return s, d, m, q, U, Z, LS1, LS2


def work(lo, hi, h, negR):
    T = iv.mpf([lo, hi])
    s, d, m, q, U, Z, LS1, LS2 = parts(T, h)
    if not U.a > 0:
        return False
    if Z.a > 0:
        return True
    if not (A_RANGE[0] <= lo and hi <= A_RANGE[1]):
        return False
    if not (LS1 - negR).a > 0:
        return False
    tail = (d - s - SQ2 / (U * iv.sqrt(U))) / m
    if not (tail - negR).a > 0:
        return False
    if D_RANGE[0] <= lo and hi <= D_RANGE[1]:
        return True
    return (LS2 - negR).a > 0


def deriv(lo, hi, h):
    s, d, m, q, U, Z, LS1, LS2 = parts(Jet.var(iv.mpf([lo, hi])), h)
    return Z.d.b < 0 and LS2.d.a > 0


def subdivide(test, lo, hi, depth=0):
    if test(lo, hi):
        return 1
    if depth > 40:
        raise ArithmeticError('unresolved cell [%s, %s]' % (lo, hi))
    m = (lo + hi) / 2
    return subdivide(test, lo, m, depth + 1) + subdivide(test, m, hi, depth + 1)


print('2-3. Cells')
for k in (9, 10):
    K = enclose_split(k)
    h, Rk, u = K['H'], K['R'], K['u']
    negR = -1 / Rk
    R.ok(mpf(u.a) > D_RANGE[0] and mpf(u.b) < D_RANGE[1], 'k = %d: u_k in %s, inside (1.10, 1.14)' % (k, show(u, 20)))
    ncells = subdivide(lambda a, b: work(a, b, h, negR), mpf('0.1'), mpf('1.571'))
    R.ok(ncells == {9: 92, 10: 91}[k], 'k = %d: on [.1, 1.571] Z > 0 outside [1.10, 1.47]; where Z <= 0 is possible: L(S_1) > -1/R_k, '
         '(d - s - sqrt2 U^(-3/2))/m > -1/R_k, and L(S_2) > -1/R_k outside [1.10, 1.14] '
         '(%d cells; printed %d)' % (k, ncells, {9: 92, 10: 91}[k]))
    nd = subdivide(lambda a, b: deriv(a, b, h), D_RANGE[0], D_RANGE[1])
    R.ok(nd == 8, 'k = %d: dZ/dt < 0 and dL(S_2)/dt > 0 on [1.10, 1.14] (%d cells; printed 8)' % (k, nd))
    # the equality value at u_k, by intervals (cross-check of the identity)
    s, d, m, q, U, Z, LS1, LS2 = parts(u, h)
    R.ok(0 in (LS2 - negR) and 0 in Z, 'k = %d: at (u_k, H_k): Z and L(S_2) + 1/R_k contain 0 (equality case)' % k)

R.finish()
