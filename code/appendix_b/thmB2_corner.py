"""Theorem B.2: the induction cutoffs, the corner (17), the root continuation constants, and the inputs of
the certificates.

Statement checked (numbers of the paper): Theorem B.2, equations (17), with the constants of Theorems A.1
and B.1 taken from their certified enclosures (code/lib/split_constants.py).

What is proved (rigorous):
  1. Cutoffs: 9 + R_9 - (8 + c) H_0/H_9 > .98958 and 10 + R_10 - (9 + R_9) H_9/H_10 > .99980.
  2. The corner |x_1 - r| <= 1e-4, x_2 <= 1.00015: slow caps in [.9985, 1.00015] (exact); on interval
     boxes covering a in [R_k - 1e-4, R_k + 1e-4], .9985 <= d <= b <= 1.00015 (this contains the whole
     segment from (r, 1, 1) to (x_1, x_2, x_3)): 4.006 < T < 4.012, 5.008 < P < 5.025, 1.996 < s < 2.001,
     1.10 < theta < 1.12, .61 < K < .63, .218 < U_1 < .261, .83 < U_2, U_3 < .90; then the coefficient of w,
     U_1 - (U_2 + U_3)/(n - 1), lies in (0, .261), U_2 e_2 + U_3 e_3 >= .71 e_2, and the increment totals
     11.2v, 10.2v (exact rationals).
  3. Root continuation (k = 9, 10) on the rectangle .15 <= Re l <= .23, .54 <= Im l <= .65 with slow rates
     g in [.9985, 1.00015] and g_1 = a_k (intervals): .76 < |g_j - l| < 1.08, |g_1 - l| > 1.77,
     |g_j - g_l| <= .00165 < .0017, |l| < .70, .22 < theta < .41, |g_i + g_j - l| bound; then (exact
     rationals) |Y_j^(-1) - 1| < .073, |Y_j - 1| < .08, root movement .70(1.08)(21.4v)/9 < .0002 (v <= 1e-4),
     B_j > .12, |Y_i - Y_j| < .0066, |B_i - B_j| < .008, .12 - .008(10.2) > 0; the initial roots lie within
     .0001 of (.20616, .61774), (.17016, .56574) and .0003 inside the rectangle. Exact identities (sympy):
     the formula for 1/Y_j, the formula for Y_i - Y_j, and dl/dg_j = l Y_j/k on the cycle equation.
  4. Inputs: C = 4946063640 < 1e10 H_9, C = 4945528077 < 1e10 H_10; |1e10 R_9 - 20097380560| < 10 and
     |1e10 R_10 - 20107370750| < 10; a_k < R_k - 1e-4 (the attenuated rate is below x_1); a_10 < 2.003;
     E = 1.010737 < R_10 - 1; L = .4945528 < H_10; 1.855 L < 1.
What is floating point (tests): the derivative formula of the root by central differences.

Rounding: mpmath `iv` at 50 digits via code/lib/intervals.py (outward; outward atan); exact rationals.

Run from the folder `final`:  python3 -I -B code/appendix_b/thmB2_corner.py      (about 20 seconds)
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, Report, atan, lt, gt, s as show  # noqa: E402
from split_constants import enclose_c, enclose_split  # noqa: E402

R = Report()
iv.dps = 50
mp.dps = 50

Cn = enclose_c()
c0, H0 = Cn['c'], Cn['H']
K = {9: enclose_split(9), 10: enclose_split(10)}
H9, H10, R9, R10 = K[9]['H'], K[10]['H'], K[9]['R'], K[10]['R']

# ------------------------------------------------------------------ 1. cutoffs
print('1. Induction cutoffs')
cut10 = 9 + R9 - (8 + c0) * H0 / H9
cut11 = 10 + R10 - (9 + R9) * H9 / H10
R.ok(gt(cut10, I('0.98958')), 'n = 10: 9 + R_9 - (8 + c) H_0/H_9 in %s > .98958' % show(cut10, 10))
R.ok(gt(cut11, I('0.99980')), 'n = 11: 10 + R_10 - (9 + R_9) H_9/H_10 in %s > .99980' % show(cut11, 10))

# ------------------------------------------------------------------ 2. the corner
print('2. The corner (17)')
for n in (10, 11):
    low = 1 - Fr(1, 10 ** 4) - (n - 2) * Fr(15, 10 ** 5)
    R.ok(low >= Fr(9985, 10 ** 4), 'n = %d: x_n >= (n - 1 - 1e-4) - (n - 2)(1.00015) = %s >= .9985' % (n, float(low)))
bounds = dict(T=('4.006', '4.012'), P=('5.008', '5.025'), s=('1.996', '2.001'), th=('1.10', '1.12'),
              K=('0.61', '0.63'), U1=('0.218', '0.261'), Uj=('0.83', '0.90'))
NA, NB = 4, 24
for k, n in ((9, 10), (10, 11)):
    r = K[k]['R']
    ext = {key: [None, None] for key in bounds}
    nbox = 0
    for i in range(NA):
        A = I(r.a - mpf('1e-4') + mpf('2e-4') * i / NA - mpf('1e-45'), r.b - mpf('1e-4') + mpf('2e-4') * (i + 1) / NA + mpf('1e-45'))
        for jb in range(NB):
            for jd in range(jb + 1):          # d <= b
                lo, w = Fr(9985, 10 ** 4), Fr(165, 10 ** 5) / NB
                Bb = I(lo + w * jb, lo + w * (jb + 1))
                Dd = I(lo + w * jd, lo + w * (jd + 1))
                T = A + Bb + Dd
                P = A * Bb + A * Dd + Bb * Dd
                s = iv.sqrt(4 * Bb * Dd - (A - Bb - Dd) ** 2)
                th = atan(T / s)
                KK = (T + th * s) / (2 * P)
                vals = dict(T=[T], P=[P], s=[s], th=[th], K=[KK], U1=[KK * (Bb + Dd) - 1],
                            Uj=[KK * (A + Dd) - 1, KK * (A + Bb) - 1])
                for key, vs in vals.items():
                    for v in vs:
                        a_, b_ = mpf(v.a), mpf(v.b)
                        ext[key][0] = a_ if ext[key][0] is None else min(ext[key][0], a_)
                        ext[key][1] = b_ if ext[key][1] is None else max(ext[key][1], b_)
                nbox += 1
    for key, (lo_s, hi_s) in bounds.items():
        R.ok(ext[key][0] > mpf(lo_s) and ext[key][1] < mpf(hi_s),
             'n = %d: %s in [%s, %s], inside (%s, %s)' % (n, key, mp.nstr(ext[key][0], 6), mp.nstr(ext[key][1], 6), lo_s, hi_s))
    R.note('n = %d: %d boxes cover the corner' % (n, nbox))
    coef_lo = Fr(218, 1000) - 2 * Fr(90, 100) / (n - 1)
    R.ok(coef_lo > 0, 'n = %d: coefficient of w, U_1 - (U_2 + U_3)/(n - 1), lies in (%s, .261) inside (0, .261)' % (n, float(coef_lo)))
    R.ok(Fr(83, 100) - Fr(90, 100) / (n - 2) >= Fr(71, 100),
         'n = %d: U_2 e_2 + U_3 e_3 >= (.83 - .90/(n - 2)) e_2 >= .71 e_2 (using e_3 >= -e_2/(n - 2))' % n)
    R.ok(n <= Fr(112, 10) and n - 1 <= Fr(102, 10),
         'n = %d: Delta_j <= (1 + 1/(n - 1))v, positive increments <= n v <= 11.2v, negative <= (n - 1)v <= 10.2v' % n)
R.ok(Fr(218, 1000) > 0 and Fr(261, 1000) * 1 < Fr(71, 100),
     'w >= 0 or e_2 >= -w: total >= coef w + .71 e_2 > 0 unless all deviations vanish (coef < .261 < .71)')

# ------------------------------------------------------------------ 3. root continuation
print('3. Root continuation on the rectangle')
LR, LI = I('0.15', '0.23'), I('0.54', '0.65')
G = I('0.9985', '1.00015')
dist = iv.sqrt((G - LR) ** 2 + LI ** 2)
R.ok(gt(dist, I('0.76')) and lt(dist, I('1.08')), '.76 < |g_j - l| < 1.08 for slow rates: %s' % show(dist, 6))
lam_abs = iv.sqrt(LR ** 2 + LI ** 2)
R.ok(lt(lam_abs, I('0.70')), '|l| < .70: %s' % show(lam_abs, 6))
th = atan(LR / LI)
R.ok(gt(th, I('0.22')) and lt(th, I('0.41')), '.22 < theta = atan(Re l/Im l) < .41: %s' % show(th, 6))
R.ok(Fr(100015, 10 ** 5) - Fr(9985, 10 ** 4) <= Fr(165, 10 ** 5) < Fr(17, 10 ** 4), '|g_j - g_l| <= .00165 < .0017')
gsum = iv.sqrt((2 * G - LR) ** 2 + LI ** 2)
for k in (9, 10):
    g1 = K[k]['a']
    d1 = iv.sqrt((g1 - LR) ** 2 + LI ** 2)
    R.ok(gt(d1, I('1.77')), 'k = %d: |g_1 - l| > 1.77 with g_1 = a_k: %s' % (k, show(d1, 6)))
    eps = Fr(15, 10 ** 4) + Fr(100015, 10 ** 5) * (Fr(108, 100) / (k * Fr(177, 100)) + Fr(17, 10 ** 4) / Fr(76, 100))
    R.ok(eps < Fr(73, 1000), 'k = %d: |1/Y_j - 1| <= |g_j - 1| + g_j[1.08/(k 1.77) + .0017/.76] = %.6f < .073' % (k, float(eps)))
R.ok(Fr(73, 1000) / (1 - Fr(73, 1000)) < Fr(8, 100), '|Y_j - 1| <= .073/(1 - .073) < .08, so |Y_j| < 1.08')
move = Fr(70, 100) * Fr(108, 100) * Fr(214, 10) * Fr(1, 10 ** 4) / 9
R.ok(move < Fr(2, 10 ** 4), 'root movement <= |l| |Y_j|/k * (total variation 21.4 v) <= .70(1.08)(21.4e-4)/9 = %.3e < .0002' % float(move))
ok_in = True
for k, (pr, pi_) in ((9, ('0.20616', '0.61774')), (10, ('0.17016', '0.56574'))):
    lr, li = K[k]['lam_re'], K[k]['lam_im']
    close = lt(abs(lr - I(pr)), I('0.0001')) and lt(abs(li - I(pi_)), I('0.0001'))
    margin = (gt(I(pr) - I('0.0003'), LR.a) and lt(I(pr) + I('0.0003'), LR.b)
              and gt(I(pi_) - I('0.0003'), LI.a) and lt(I(pi_) + I('0.0003'), LI.b))
    R.ok(close and margin, 'k = %d: the root l_k is within .0001 of (%s, %s), and that point is .0003 inside the rectangle' % (k, pr, pi_))
R.ok(-Fr(8, 100) + Fr(22, 100) * (1 - Fr(8, 100)) > Fr(12, 100), 'B_j = Im Y_j + theta Re Y_j > -.08 + .22(.92) > .12')
dY = I('1.08') * I('0.00165') * gsum / (G * dist)
R.ok(lt(dY, I('0.0066')), '|Y_i - Y_j| = |Y_j| |g_i - g_j| |g_i + g_j - l| / (g_i |g_i - l|) < .0066: %s' % show(dY, 6))
R.ok(lt(I('0.0066') * iv.sqrt(1 + I('0.41') ** 2), I('0.008')), '|B_i - B_j| <= sqrt(1 + theta^2) |Y_i - Y_j| < .0066 sqrt(1 + .41^2) < .008')
R.ok(Fr(12, 100) - Fr(8, 1000) * Fr(102, 10) > 0, 'sum B_j Delta_j >= B_min v - .008 (negative total) >= (.12 - .008(10.2)) v > 0')
# exact identities on a cycle with fast rate g1 and k = 4 slow rates
gg = sp.symbols('g1:6', positive=True)
lam = sp.symbols('lam')
k_ = 4
Ssum = sum(1 / (g - lam) for g in gg)
ok_id = True
for j in range(1, 5):
    gj = gg[j]
    Yinv = gj * (gj - lam) * Ssum / k_
    form = gj * (1 + (gj - lam) / (k_ * (gg[0] - lam)) + sum((gj - gl) / (gl - lam) for gl in gg[1:]) / k_)
    ok_id &= sp.simplify(Yinv - form) == 0
    for i in range(1, 5):
        if i == j:
            continue
        gi = gg[i]
        Yi, Yj = k_ / (gi * (gi - lam) * Ssum), k_ / (gj * (gj - lam) * Ssum)
        ok_id &= sp.simplify((Yi - Yj) - Yj * (gj - gi) * (gi + gj - lam) / (gi * (gi - lam))) == 0
R.ok(ok_id, '1/Y_j = g_j[1 + (g_j - l)/(k(g_1 - l)) + (1/k) sum_{l>=2} (g_j - g_l)/(g_l - l)] and '
     'Y_i - Y_j = Y_j (g_j - g_i)(g_i + g_j - l)/(g_i (g_i - l)) (exact, sympy, k = 4)')
Pl = sp.prod([g - lam for g in gg])
Pg = sp.prod(gg)
Fcyc = Pl - Pg
ok_dl = sp.simplify(sp.diff(Fcyc, lam) + Pl * Ssum) == 0
for j in range(1, 5):
    ok_dl &= sp.simplify(sp.diff(Fcyc, gg[j]) - (Pl / (gg[j] - lam) - Pg / gg[j])) == 0
    # on the cycle equation Pl = Pg: -F_gj/F_l = (1/(g_j - l) - 1/g_j)/S
    ok_dl &= sp.simplify((1 / (gg[j] - lam) - 1 / gg[j]) / Ssum - lam / (gg[j] * (gg[j] - lam) * Ssum)) == 0
R.ok(ok_dl, 'F = prod(g - l) - prod g: F_l = -prod(g - l) S, F_gj = prod(g - l)/(g_j - l) - prod g/g_j, so on F = 0 '
     'dl/dg_j = -F_gj/F_l = l/(g_j (g_j - l) S) = l Y_j/k (exact, sympy)')
rng = np.random.default_rng(3)
err = 0.0
for rep in range(50):
    kk = 10
    g = np.concatenate([[2.0027], 1 + (rng.random(kk) - .5) * .003])
    def root(gv):
        M = np.diag(gv) @ (np.eye(kk + 1) - np.roll(np.eye(kk + 1), 1, axis=1))
        return [l for l in np.linalg.eigvals(M) if l.imag > 0 and .15 < l.real < .23 and .54 < l.imag < .65][0]
    l0 = root(g)
    S = np.sum(1 / (g - l0))
    for j in (1, 4):
        e = np.zeros(kk + 1); e[j] = 1e-7
        Y = kk / (g[j] * (g[j] - l0) * S)
        err = max(err, abs((root(g + e) - root(g - e)) / 2e-7 - l0 * Y / kk))
R.ok(err < 1e-6, 'test (floating point): dl/dg_j = l Y_j/k by central differences (max error %.1e)' % err)

# ------------------------------------------------------------------ 4. inputs of the certificates
print('4. Inputs of the certificates')
D = 10 ** 10
for k, C, rr in ((9, 4946063640, 20097380560), (10, 4945528077, 20107370750)):
    R.ok(lt(I(Fr(C, D)), K[k]['H']), 'k = %d: C/D = 0.%d < H_k (margin %s)' % (k, C, mp.nstr(mpf(K[k]['H'].a) - mpf(C) / D, 3)))
    R.ok(lt(abs(K[k]['R'] * D - rr), I(10)), 'k = %d: |1e10 R_k - %d| = %s < 10' % (k, rr, show(abs(K[k]['R'] * D - rr), 6)))
    R.ok(lt(K[k]['a'], K[k]['R'] - I('1e-4')), 'k = %d: a_k < R_k - 1e-4 <= x_1 in the corner' % k)
R.ok(lt(K[10]['a'], I('2.003')), 'a_10 < 2.003: %s' % show(K[10]['a'], 12))
R.ok(lt(I('1.010737'), R10 - 1), 'E = 1.010737 < R_10 - 1 = %s' % show(R10 - 1, 12))
R.ok(lt(I('0.4945528'), H10), 'L = .4945528 < H_10 = %s' % show(H10, 12))
R.ok(Fr('1.855') * Fr('0.4945528') < 1, '1.855 L < 1')

R.finish()
