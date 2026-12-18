"""Section 7 (Theorem 7.1, the table of Section 7.1, Sections 1 and 7.1 numbers), part 1: up to 89 goods.

What is computed. The printed constants are recomputed from the witness economies that the text names
(this does not prove that the witnesses are the worst economies; that is the content of the appendices,
checked by other programs). Witness family: a directed cycle of length j through the fast market whose
household keeps a home share, which turns the fast speed r into an effective speed a <= r; slow speed one.
Its nonzero modes solve (1 - x)^(j-1)(a - x) = a; the myopic lag of a mode x is (pi/2 - |arg x|)/|x|.
f_j(a) is the smallest lag over all nonzero modes (all harmonics; mpmath polyroots, 40 digits).

Rigorous (outward-rounded interval arithmetic, code/lib/intervals.py):
 - c ~ 2.24809737 (tie of the pair lag pi/(2(1+c)) and the three-cycle lag) is enclosed by a sign change;
   the rows n = 3 and n = 9 of the table of Section 7.1 (10 entries) are enclosed and every printed digit is
   shown to be a correct rounding; c is the ratio of Theorem 6.1: (1 + 2v)/(1 - v) with v = (c - 1)/(c + 2).
Floating point at 40 digits (a computation, not a proof):
 - H_k = min_a f_(k+1)(a), the minimizer a_k and the ratio R_k with f_3(R_k) = H_k, k = 2..15 (golden
   section and bisection); printed H_9, a_9, R_9, H_10, a_10, R_10 (Theorem B.1, used in Theorem 7.1) and
   the values R_9 ~ 2.00973806, R_10 ~ 2.01073707 of Theorem 7.1; H_k is smallest at k = 10;
 - the rows n = 10, 11, 50, 89 of the table of Section 7.1 (20 entries, every printed digit compared, with
   the distance to the nearest rounding boundary printed); ratio 2.011 at 89 goods (Section 1);
 - the home share 1 - a_9/R_9 ~ .475% (Section 7.1);
 - the ratio 2.007 (Section 7.1 and Theorem B.1): at r = 2.007 the split witness is strictly below every
   full-spending subset cycle (n = 10 and n = 11);
 - a grid search over the witness family for n = 3..12 finds the ratios c (n <= 9), R_9 (n = 10), R_10
   (n = 11, 12) (a test);
 - n = 2: the nonzero mode g1 P12 + g2 P21 <= 2 (random test) and R_2* = pi/4.

Run from the folder final:  python3 -I -B code/all_goods/optimal_allocation.py
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, PI, Report, asin, gt, iv, lo, lt, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

mp.mp.dps = 40
iv.dps = 60
PI = iv.pi
R = Report()


def in_cell(x, text):
    """Interval x strictly inside the rounding cell of the decimal text (rigorous)."""
    dec = len(text.split('.')[1]) if '.' in text else 0
    half = Fr(5, 10**(dec + 1))
    p = Fr(text)
    return gt(x, I(p - half)) and lt(x, I(p + half))


def cell_margin(x, text):
    """For a floating value x: True if it rounds to text, and its distance to the nearest cell boundary."""
    dec = len(text.split('.')[1]) if '.' in text else 0
    half = mp.mpf(5) / mp.mpf(10)**(dec + 1)
    p = mp.mpf(text)
    margin = half - abs(x - p)
    return margin > 0, margin


def lag(x):
    x = mp.mpc(x)
    return (mp.pi / 2 - abs(mp.arg(x))) / abs(x)


_cache = {}


def f_all(j, a):
    """Smallest lag over all nonzero modes of the j-cycle with effective fast speed a.

    All j roots of (1 - x)^(j-1)(a - x) - a: floating-point starting values (numpy.roots), each
    polished by Newton's method on the polynomial at 40 digits; the roots are checked to be distinct
    and to leave a residual below 1e-30.
    """
    a = mp.mpf(a)
    key = (j, a)
    if key in _cache:
        return _cache[key]
    asc = [mp.binomial(j - 1, i) * (-1)**i for i in range(j)]     # (1-x)^(j-1), ascending powers
    prod = [mp.mpf(0)] * (j + 1)
    for i, cf in enumerate(asc):
        prod[i] += a * cf
        prod[i + 1] -= cf
    prod[0] -= a
    desc = list(reversed(prod))
    dder = [cf * (j - i) for i, cf in enumerate(desc[:-1])]
    starts = np.roots([float(cf) for cf in desc])
    roots = []
    for x0 in starts:
        x = mp.mpc(complex(x0))
        for _ in range(8):
            x = x - mp.polyval(desc, x) / mp.polyval(dder, x)
        if abs(mp.polyval(desc, x)) > mp.mpf(10)**-30:
            raise ArithmeticError('root not converged')
        roots.append(x)
    if min(abs(roots[i] - roots[k]) for i in range(j) for k in range(i)) < mp.mpf(10)**-10:
        raise ArithmeticError('roots not distinct')
    val = min(lag(r) for r in roots if abs(r) > mp.mpf(10)**-20)
    _cache[key] = val
    return val


def bisect(fun, lo_, hi_, it=130):
    flo = fun(lo_)
    for _ in range(it):
        md = (lo_ + hi_) / 2
        fm = fun(md)
        if (fm > 0) == (flo > 0):
            lo_, flo = md, fm
        else:
            hi_ = md
    return (lo_ + hi_) / 2


def golden_min(fun, lo_, hi_, it=90):
    gr = (mp.sqrt(5) - 1) / 2
    x1, x2 = hi_ - gr * (hi_ - lo_), lo_ + gr * (hi_ - lo_)
    f1, f2 = fun(x1), fun(x2)
    for _ in range(it):
        if f1 < f2:
            hi_, x2, f2 = x2, x1, f1
            x1 = hi_ - gr * (hi_ - lo_)
            f1 = fun(x1)
        else:
            lo_, x1, f1 = x1, x2, f2
            x2 = lo_ + gr * (hi_ - lo_)
            f2 = fun(x2)
    return (x1 + x2) / 2, min(f1, f2)


# ---------------------------------------------------------------- n = 2
rng = np.random.default_rng(72)
bad = 0
for _ in range(2000):
    g1 = rng.uniform(0, 2)
    P = rng.random((2, 2))
    P /= P.sum(axis=1, keepdims=True)
    ev = sorted(np.linalg.eigvals(np.diag([g1, 2 - g1]) @ (np.eye(2) - P)), key=abs)
    if abs(ev[0]) > 1e-12 or abs(ev[1] - (g1 * P[0, 1] + (2 - g1) * P[1, 0])) > 1e-12 or ev[1].real > 2 + 1e-12:
        bad += 1
R.ok(bad == 0, 'Theorem 7.1, n = 2: the nonzero mode of D(I - P) is g1 P12 + g2 P21 <= g1 + g2 = 2 (2000 random '
     'allocations and P), equality at the swap, so R_2* = pi/4 for every allocation')


# ---------------------------------------------------------------- c, interval enclosure
def tie_c_iv(x):
    return asin((x + 2) / (2 * iv.sqrt(1 + 2 * x))) - PI * iv.sqrt(1 + 2 * x) / (2 * (1 + x))


def tie_c(x):
    return mp.asin((x + 2) / (2 * mp.sqrt(1 + 2 * x))) - mp.pi * mp.sqrt(1 + 2 * x) / (2 * (1 + x))


cF = bisect(tie_c, mp.mpf('2.2'), mp.mpf('2.3'))
clo, chi = I(cF - mp.mpf('1e-32')), I(cF + mp.mpf('1e-32'))
sgn = (lt(tie_c_iv(clo), 0) and gt(tie_c_iv(chi), 0)) or (gt(tie_c_iv(clo), 0) and lt(tie_c_iv(chi), 0))
C = iv.mpf([clo.a, chi.b])
Hc = PI / (2 * (1 + C))
R.ok(sgn and in_cell(C, '2.24809737') and abs(f_all(3, cF) - mp.pi / (2 * (1 + cF))) < mp.mpf(10)**-30,
     'Theorem 7.1: c = %s (printed 2.24809737), pair lag = three-cycle lag = %s (interval; three-cycle '
     'root check 40 digits)' % (istr(C, 14), istr(Hc, 14)))
vM = (C - 1) / (C + 2)
R.ok(in_cell(vM, '.29380') and in_cell(1 + 2 * vM, '1.587603'),
     'c equals (1 + 2v)/(1 - v) at the three-good myopic optimum v = %s of Theorem 6.1 (interval)' % istr(vM, 10))


def h_iv(n):
    return PI / (2 * n * iv.sin(PI / n))


printed = {3: ('1.587603', '.706199', '.60459979', '.68480046', '13.265085'),
           9: ('1.974306', '.878212', '.51030013', '.55067019', '7.911042'),
           10: ('1.825419', '.908287', '.50832037', '.54454865', '7.127057'),
           11: ('1.841528', '.915847', '.50686249', '.53999489', '6.536762'),
           50: ('1.970896', '.980186', '.50032914', '.50455006', '.843630'),
           89: ('1.988158', '.988771', '.50010385', '.50016924', '.013076')}
R.note('table of Section 7.1, rows n = 3 and 9 (ratio c, H = pi/(2(1+c))), enclosures:')
for n in (3, 9):
    u = n / (n - 1 + C)
    vals = (u * C, u, h_iv(n), Hc / u, 100 * (Hc / u / h_iv(n) - 1))
    R.note('  n = %d: fast %s slow %s equal %s optimal %s gain %s' % (n, *[mp.nstr(lo(x), 12) for x in vals]))
    R.ok(all(in_cell(x, p) for x, p in zip(vals, printed[n])),
         'table of Section 7.1, row n = %d: all five printed entries %s are correct roundings (interval)'
         % (n, ' '.join(printed[n])))

# ---------------------------------------------------------------- H_k, a_k, R_k
consts = {}
R.note('split constants (40 digits): H_k = min_a f_(k+1)(a), a_k the minimizer, f_3(R_k) = H_k')
for k in range(2, 16):
    ak, Hk = golden_min(lambda a: f_all(k + 1, a), mp.mpf('1.2'), mp.mpf('4'))
    Rk = bisect(lambda r: f_all(3, r) - Hk, mp.mpf('1.5'), mp.mpf('3'))
    consts[k] = (Hk, ak, Rk)
    R.note('  k = %2d: H_k = %s  a_k = %s  R_k = %s' % (k, mp.nstr(Hk, 20), mp.nstr(ak, 12), mp.nstr(Rk, 13)))
H9, a9, R9 = consts[9]
H10, a10, R10 = consts[10]
R.ok(abs(H9 - mp.mpf('.49460636401255504')) < 2e-16 and abs(a9 - mp.mpf('2.00020051')) < 1e-7
     and abs(R9 - mp.mpf('2.009738056')) < 1e-9,
     'Theorem B.1 constants for k = 9: .49460636401255504, 2.00020051, 2.009738056 within the stated errors')
R.ok(abs(H10 - mp.mpf('.49455280777273484')) < 2e-16 and abs(a10 - mp.mpf('2.00276703')) < 1e-7
     and abs(R10 - mp.mpf('2.010737075')) < 1e-9,
     'Theorem B.1 constants for k = 10: .49455280777273484, 2.00276703, 2.010737075 within the stated errors')
R.ok(cell_margin(R9, '2.00973806')[0] and cell_margin(R10, '2.01073707')[0],
     'Theorem 7.1 table: R_9 ~ 2.00973806 and R_10 ~ 2.01073707')
R.ok(consts[2][1] > mp.mpf('3.09') and consts[3][1] > mp.mpf('3.99'),
     'k = 2, 3: the minimum over a in [1.2, 4] sits at the right end (no interior split optimum)')
R.ok(min(range(4, 16), key=lambda k: consts[k][0]) == 10, 'H_k is smallest at k = 10 among k = 4..15')
R.ok(all(gt(I(consts[k][0]), Hc) for k in range(4, 9)) and gt(I(f_all(4, cF)), Hc),
     'at ratio c the split cycles k = 4..8 and the full four-cycle do not bind (H_k > pi/(2(1+c)))')

# ---------------------------------------------------------------- rows 10, 11, 50, 89
R.note('table of Section 7.1, rows n = 10, 11, 50, 89 (40 digits; smallest distance to a rounding boundary shown):')
for n in (10, 11, 50, 89):
    r, Hn = (R9, H9) if n == 10 else (R10, H10)
    u = mp.mpf(n) / (n - 1 + r)
    eq = mp.pi / (2 * n * mp.sin(mp.pi / n))
    vals = (u * r, u, eq, Hn / u, 100 * (Hn / u / eq - 1))
    res = [cell_margin(x, p) for x, p in zip(vals, printed[n])]
    R.note('  n = %d: fast %s slow %s equal %s optimal %s gain %s' % (n, *[mp.nstr(x, 12) for x in vals]))
    R.ok(all(x[0] for x in res), 'table of Section 7.1, row n = %d: printed %s agree (smallest margin %s)'
         % (n, ' '.join(printed[n]), mp.nstr(min(x[1] for x in res), 3)))
R.ok(mp.nstr(R10, 4) == '2.011', 'Section 1: the optimal ratio is 2.011 at 89 goods (R_10 = %s)' % mp.nstr(R10, 10))
share = 100 * (1 - a9 / R9)
R.ok(cell_margin(share, '.475')[0], 'Section 7.1: home share 1 - a_9/R_9 = %s %% (printed about .475%%)' % mp.nstr(share, 6))

# ---------------------------------------------------------------- ratio 2.007
r7 = mp.mpf('2.007')
for n, k in ((10, 9), (11, 10)):
    Hk, ak, Rk = consts[k]
    full = min([mp.pi / (2 * (1 + r7))] + [f_all(j, r7) for j in range(3, n + 1)])
    slow_only = mp.pi / (2 * (n - 1) * mp.sin(mp.pi / (n - 1)))
    R.ok(ak <= r7 <= Rk and Hk < full and Hk < slow_only,
         'ratio 2.007, n = %d: split witness lag H_%d = %s < %s = min over full-spending cycles through the fast '
         'good (and < %s for slow-only cycles)' % (n, k, mp.nstr(Hk, 10), mp.nstr(full, 10), mp.nstr(slow_only, 6)))


# ---------------------------------------------------------------- witness grid, n = 3..12
def witness_value(n, r):
    vals = [mp.pi / (2 * (1 + r))] + [f_all(j, r) for j in range(3, n + 1)]
    vals += [consts[k][0] for k in range(4, min(n - 1, 15) + 1) if consts[k][1] <= r]
    return min(vals) * (n - 1 + r) / n


grid = [mp.mpf('1.95') + mp.mpf('0.35') * i / 140 for i in range(141)]
for n in range(3, 13):
    best = max(grid, key=lambda r: witness_value(n, r))
    expect = cF if n <= 9 else (R9 if n == 10 else R10)
    R.ok(abs(best - expect) <= mp.mpf('0.35') / 140,
         'n = %d: best ratio over the witness family on a grid of step .0025 is %s (expected %s; test)'
         % (n, mp.nstr(best, 5), mp.nstr(expect, 6)))

R.finish()
