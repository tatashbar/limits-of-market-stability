"""The table of Section 7.1 (8 rows x 5 columns) and the related numbers of Section 1, the abstract and
Section 7.1, all enclosed by outward-rounded interval arithmetic.

Statements checked (numbers of the paper): Theorem 7.1 (the values of the table it determines), the table
of Section 7.1 ("Goods, Fast speed, Each other speed, Equal lag, Optimal lag, Gain (%)"), the home share
".475%" and the guarantee ".500107" of the earlier design at ninety goods (Section 7.1), and the ratios
"2.011 at 89 goods" and "1.048 at 90" of the abstract.

What is computed (rigorous enclosures; whether these designs are optimal is the content of Theorem 7.1
and its appendices, checked by the programs of code/appendix_a, appendix_b, appendix_c):
  - rows n = 3..89: speeds n(r, 1, ..., 1)/(n - 1 + r) and optimal lag (n - 1 + r) H/n with (r, H) =
    (c, pi/(2(1 + c))) for n <= 9, (R_9, H_9) for n = 10, (R_10, H_10) for 11 <= n <= 89; the constants are
    the certified enclosures of code/lib/split_constants.py;
  - rows n = 90 and 203: the tie a_k of the lengths k, k + 1 (k = 74 and 189) enclosed as in
    code/appendix_c/propC6_ties.py (series of Lemma C.1 plus remainder, sign change of the difference of
    the two lags), speeds n(1 + a_k, 1, ..., 1)/(n + a_k), optimal lag (1 + a_k/n) C_k;
  - equal lag h_n = pi/(2n sin(pi/n)) and gain 100 (optimal/equal - 1);
  - each printed entry is shown to be the correct rounding: the enclosure lies inside the interval of
    numbers that round to the printed digits.
Also: 1 - a_9/R_9 = .4746...% (".475%"), (89 + R_10) H_10/90 (".500107"), R_10 (2.011), 1 + a_74 (1.048).

Run from the folder `final`:  python3 -I -B code/all_goods/section71_table.py      (about 5 seconds)
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, PI, Report, lt, gt, s as show  # noqa: E402
import cycle_series as cs  # noqa: E402
from split_constants import enclose_c, enclose_split  # noqa: E402

R = Report()
mp.dps = 50
iv.dps = 50
Cc = enclose_c()
K9 = enclose_split(9)
K10 = enclose_split(10)
iv.dps = 50
c = Cc['c']
H0 = Cc['H']


def rounds_to(x, text):
    """x (interval) lies strictly inside the set of reals that round to the decimal text."""
    d = len(text.split('.')[1]) if '.' in text else 0
    half = I(Fr(1, 2 * 10 ** d))
    return gt(x, I(text) - half) and lt(x, I(text) + half)


iv.dps = 60
g = cs.coefficients(22)
iv.dps = 50


def Lval(x, q):
    x = I(x)
    q = I(q)
    acc = I(0)
    for p in reversed(g):
        acc = acc * x + cs.poly_eval(p, q)
    t = cs.tail_value(iv.mpf(x.b), 22)
    return acc + iv.mpf([-t.b, t.b])


def tie(k):
    gm = [[(mpf(cc.a) + mpf(cc.b)) / 2 for cc in p] for p in g]

    def Lf(x, q):
        acc = mpf(0)
        for p in reversed(gm):
            v = mpf(0)
            for cc in reversed(p):
                v = v * q + cc
            acc = acc * x + v
        return acc
    qc = mp.findroot(lambda q: Lf(mpf(1) / k, q) - Lf(mpf(1) / (k + 1), q),
                     (mpf('3.3') / (k + 1), mpf('3.31') / (k + 1)), solver='secant')
    for rad in ('1e-30', '1e-25', '1e-20', '1e-16', '1e-14'):
        ql = Fr(mp.nstr(qc - mpf(rad), 50))
        qh = Fr(mp.nstr(qc + mpf(rad), 50))
        if gt(Lval(Fr(1, k), ql) - Lval(Fr(1, k + 1), ql), 0) and lt(Lval(Fr(1, k), qh) - Lval(Fr(1, k + 1), qh), 0):
            return I(ql, qh)
    raise RuntimeError('tie not enclosed')


def equal_lag(n):
    return PI / (2 * n * iv.sin(PI / n))


rows = []
for n in (3, 9, 10, 11, 50, 89):
    if n <= 9:
        r, H = c, H0
    elif n == 10:
        r, H = K9['R'], K9['H']
    else:
        r, H = K10['R'], K10['H']
    u = I(n) / (n - 1 + r)
    rows.append((n, u * r, u, equal_lag(n), (n - 1 + r) * H / n))
ties = {}
for n, k in ((90, 74), (203, 189)):
    q = tie(k)
    a = q / (1 - q)
    ties[n] = a
    u = I(n) / (n + a)
    Ck = Lval(Fr(1, k + 1), q)
    rows.append((n, u * (1 + a), u, equal_lag(n), (1 + a / n) * Ck))

printed = {3: ('1.587603', '.706199', '.60459979', '.68480046', '13.265085'),
           9: ('1.974306', '.878212', '.51030013', '.55067019', '7.911042'),
           10: ('1.825419', '.908287', '.50832037', '.54454865', '7.127057'),
           11: ('1.841528', '.915847', '.50686249', '.53999489', '6.536762'),
           50: ('1.970896', '.980186', '.50032914', '.50455006', '.843630'),
           89: ('1.988158', '.988771', '.50010385', '.50016924', '.013076'),
           90: ('1.047878', '.999462', '.50010155', '.50012119', '.003927'),
           203: ('1.017896', '.999911', '.50001996', '.50002140', '.000289')}
for n, fast, other, eq, opt in rows:
    gain = 100 * (opt / eq - 1)
    vals = (fast, other, eq, opt, gain)
    pr = printed[n]
    good = all(rounds_to(v, '0' + p if p.startswith('.') else p) for v, p in zip(vals, pr))
    R.ok(good, 'n = %3d: %s | printed %s' % (n, '  '.join(show(v, 10) for v in vals), '  '.join(pr)))
share = 100 * (1 - K9['a'] / K9['R'])
R.ok(rounds_to(share, '0.475'), 'home share at ten goods 1 - a_9/R_9 = %s %% (printed .475%%)' % show(share, 6))
old = (89 + K10['R']) * K10['H'] / 90
R.ok(rounds_to(old, '0.500107'), 'earlier design at ninety goods: (89 + R_10) H_10/90 = %s (printed .500107)'
     % show(old, 9))
R.ok(rounds_to(K10['R'], '2.011') and rounds_to(1 + ties[90], '1.048'),
     'abstract: ratio R_10 = %s (2.011 at 89 goods), 1 + a_74 = %s (1.048 at 90)'
     % (show(K10['R'], 8), show(1 + ties[90], 8)))
R.finish()
