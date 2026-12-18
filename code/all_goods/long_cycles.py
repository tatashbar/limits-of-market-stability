"""Section 7 (Theorem 7.1 and Corollary 7.2), part 2: ninety goods and more.

What is computed. L_j(r) is the lag (14) of the first rotational mode of a directed j-cycle through the
fast market, slow speed one: (j - 1) log(1 - x) + log(1 - x/r) = 2 pi i, L_j(r) = (pi/2 + arg x)/|x|,
x in the lower half-plane (Newton's method). For a tie L_k(r) = L_(k+1)(r) the normalized value is
(n - 1 + r)/n L_k(r). Among the ties near the end of the length range the best one that lies on the
lower envelope of all lengths 3..n (and of the pair mode pi/(2(1 + r))) gives the near-symmetric design.
As in part 1, this recomputes the printed numbers from the named witnesses; that no other economy is
worse is the content of the appendices.

Floating point (a computation, not a proof):
 - binding lengths for every n = 90..215: (n-16, n-15) for 90..106, (n-15, n-14) for 107..202,
   (n-14, n-13) from 203 (Theorem 7.1 table; abstract "omitting thirteen and fourteen goods"); double
   precision suffices here (adjacent lags differ by about 1.7/n^4 > 1e-9); the tie is also compared with
   a grid of 300 ratios in (1, 1.05] at seven sizes (a test);
 - the split design H_10 (n - 1 + R_10)/n against the near-symmetric design at n = 88..91 (the change
   at 90 goods), the value .500107 at 90 goods and the ratio 1.048 at 90 goods (Sections 1 and 7.1);
 - rows n = 90 and 203 of the table of Section 7.1 (10 entries, every printed digit compared), with the
   lags computed at 40 digits;
 - at 90 goods a smaller effective fast speed (home share) does not lower the binding lags (a test);
 - Corollary 7.2: at n = 400, 800, 1600, 3200, 6400 the best tie is (n - 14, n - 13), all lags at
   40 digits for every length 3..n (adjacent lags differ by about 1.7/n^4, below double precision from
   about n = 1600 on; ties located by bisection at 40 digits); s_n against s_0 + (54 A_0 +
   2 s_0^2)/n and n^3 (R_n* - h_n) against pi^4/9; the errors fall like n^-2 and n^-1; the expansion of
   L(x, q) at spot values and L(x, 0) = pi x/(2 sin(pi x)); the identity 16 A_0^2 = pi^4/9 (exact).

Run from the folder final:  python3 -I -B code/all_goods/long_cycles.py
"""
import cmath
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import Report  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

mp.mp.dps = 40
R = Report()


def cell_margin(x, text):
    dec = len(text.split('.')[1]) if '.' in text else 0
    half = mp.mpf(5) / mp.mpf(10)**(dec + 1)
    margin = half - abs(x - mp.mpf(text))
    return margin > 0, margin


# ---------------------------------------------------------------- first rotational mode
def root_d(j, r):
    """Double precision root of (j-1) log(1-x) + log(1-x/r) = 2 pi i."""
    x = -2j * math.pi / (j - 1 + 1 / r)
    for _ in range(80):
        F = (j - 1) * cmath.log(1 - x) + cmath.log(1 - x / r) - 2j * math.pi
        dF = -(j - 1) / (1 - x) - (1 / r) / (1 - x / r)
        step = F / dF
        x -= step
        if abs(step) < 1e-16 * abs(x):
            break
    return x


def L_d(j, r):
    x = root_d(j, r)
    return (math.pi / 2 - abs(cmath.phase(x))) / abs(x)


def root_mp(j, r):
    r = mp.mpf(r)
    x = mp.mpc(root_d(j, float(r)))
    for _ in range(60):
        F = (j - 1) * mp.log(1 - x) + mp.log(1 - x / r) - 2j * mp.pi
        dF = -(j - 1) / (1 - x) - (1 / r) / (1 - x / r)
        step = F / dF
        x -= step
        if abs(step) < abs(x) * mp.mpf(10)**(-mp.mp.dps + 3):
            break
    return x


def L_mp(j, r):
    x = root_mp(j, r)
    return (mp.pi / 2 - abs(mp.arg(x))) / abs(x)


def tie_d(k):
    """Double precision r in (1, 1.05] with L_k(r) = L_(k+1)(r), or None."""
    lo, hi = 1 + 1e-12, 1.05
    flo = L_d(k, lo) - L_d(k + 1, lo)
    fhi = L_d(k, hi) - L_d(k + 1, hi)
    if (flo > 0) == (fhi > 0):
        return None
    for _ in range(70):
        md = (lo + hi) / 2
        fm = L_d(k, md) - L_d(k + 1, md)
        if (fm > 0) == (flo > 0):
            lo, flo = md, fm
        else:
            hi = md
    return (lo + hi) / 2


def tie_mp(k, r0=None):
    """r in (1, 1.05] with L_k(r) = L_(k+1)(r) at 40 digits: bisection on a sign change, then secant.

    With r0 given, the bracket is searched near r0; otherwise the whole interval is bisected. None if
    there is no sign change."""
    fun = lambda r: L_mp(k, r) - L_mp(k + 1, r)
    if r0 is not None:
        lo, hi = mp.mpf(r0) - mp.mpf('1e-6'), mp.mpf(r0) + mp.mpf('1e-6')
    else:
        lo, hi = 1 + mp.mpf('1e-12'), mp.mpf('1.05')
    flo, fhi = fun(lo), fun(hi)
    if (flo > 0) == (fhi > 0):
        return None
    for _ in range(40 if r0 is not None else 75):
        md = (lo + hi) / 2
        fm = fun(md)
        if (fm > 0) == (flo > 0):
            lo, flo = md, fm
        else:
            hi, fhi = md, fm
    for _ in range(30):                     # secant (regula falsi step) inside the bracket
        md = hi - fhi * (hi - lo) / (fhi - flo)
        fm = fun(md)
        if fm == 0 or abs(hi - lo) < mp.mpf(10)**-36:
            return md
        if (fm > 0) == (flo > 0):
            lo, flo = md, fm
        else:
            hi, fhi = md, fm
    return (lo + hi) / 2


def best_tie_d(n, window=(20, 10)):
    """Best tie (k, k+1) on the lower envelope; returns (value, r, (k, k+1))."""
    cands = []
    for k in range(n - window[0], n - window[1] + 1):
        r = tie_d(k)
        if r is None:
            continue
        Lk = L_d(k, r)
        env = min([math.pi / (2 * (1 + r))] + [L_d(j, r) for j in range(3, n + 1) if j not in (k, k + 1)])
        if env >= Lk * (1 - 1e-13):
            cands.append(((n - 1 + r) / n * Lk, r, (k, k + 1)))
    return max(cands)


# ---------------------------------------------------------------- binding lengths, n = 90..215
def expected_pair(n):
    if n <= 106:
        return (n - 16, n - 15)
    if n <= 202:
        return (n - 15, n - 14)
    return (n - 14, n - 13)


mismatch = []
near = {}
for n in range(88, 216):
    val, r, pair = best_tie_d(n)
    near[n] = (val, r, pair)
    if n >= 90 and pair != expected_pair(n):
        mismatch.append((n, pair))
for n in (90, 106, 107, 202, 203, 215):
    R.note('n = %d: binding lengths %s at r = %.10f, normalized lag %.12f' % (n, near[n][2], near[n][1], near[n][0]))
R.ok(not mismatch, 'Theorem 7.1 table: binding lengths are (n-16, n-15) for 90..106, (n-15, n-14) for 107..202 and '
     '(n-14, n-13) for 203..215, at every n (mismatches: %s)' % mismatch)
R.ok(all(1 < near[n][1] < 1.05 for n in range(90, 216)), 'the tie ratios lie in (1, 1.05) for n = 90..215')

# grid comparison: the maximum over r of (n-1+r)/n min_j L_j(r) is at the tie (test)
bad = 0
for n in (90, 106, 107, 150, 202, 203, 215):
    val = near[n][0]
    for i in range(1, 301):
        r = 1 + 0.05 * i / 300
        env = min([math.pi / (2 * (1 + r))] + [L_d(j, r) for j in range(max(3, n - 40), n + 1)])
        if (n - 1 + r) / n * env > val * (1 + 1e-13):
            bad += 1
R.ok(bad == 0, 'the normalized envelope on a grid of 300 ratios never exceeds the tie value (n = 90, 106, 107, 150, '
     '202, 203, 215; test)')


# ---------------------------------------------------------------- split design constants H_10, R_10
def f_all(j, a):
    """Smallest lag over all nonzero modes of the j-cycle, effective fast speed a (40 digits)."""
    a = mp.mpf(a)
    asc = [mp.binomial(j - 1, i) * (-1)**i for i in range(j)]
    prod = [mp.mpf(0)] * (j + 1)
    for i, cf in enumerate(asc):
        prod[i] += a * cf
        prod[i + 1] -= cf
    prod[0] -= a
    desc = list(reversed(prod))
    dder = [cf * (j - i) for i, cf in enumerate(desc[:-1])]
    best = mp.inf
    for x0 in np.roots([float(cf) for cf in desc]):
        x = mp.mpc(complex(x0))
        for _ in range(8):
            x = x - mp.polyval(desc, x) / mp.polyval(dder, x)
        if abs(x) > mp.mpf(10)**-20:
            best = min(best, (mp.pi / 2 - abs(mp.arg(x))) / abs(x))
    return best


gr = (mp.sqrt(5) - 1) / 2
lo_, hi_ = mp.mpf('1.9'), mp.mpf('2.1')
x1, x2 = hi_ - gr * (hi_ - lo_), lo_ + gr * (hi_ - lo_)
f1, f2 = f_all(11, x1), f_all(11, x2)
for _ in range(90):
    if f1 < f2:
        hi_, x2, f2 = x2, x1, f1
        x1 = hi_ - gr * (hi_ - lo_)
        f1 = f_all(11, x1)
    else:
        lo_, x1, f1 = x1, x2, f2
        x2 = lo_ + gr * (hi_ - lo_)
        f2 = f_all(11, x2)
H10 = min(f1, f2)
lo_, hi_ = mp.mpf('1.9'), mp.mpf('2.2')
for _ in range(130):
    md = (lo_ + hi_) / 2
    if f_all(3, md) > H10:
        lo_ = md
    else:
        hi_ = md
R10 = (lo_ + hi_) / 2
R.note('H_10 = %s, R_10 = %s (recomputed as in part 1)' % (mp.nstr(H10, 20), mp.nstr(R10, 12)))

for n in (88, 89, 90, 91):
    sd = H10 * (n - 1 + R10) / n
    ns = near[n][0]
    R.note('n = %d: split design %s, near-symmetric design %.12f' % (n, mp.nstr(sd, 12), ns))
    R.ok((sd > ns) == (n <= 89), 'n = %d: the better design is the %s one' % (n, 'split' if n <= 89 else 'near-symmetric'))
sd90 = H10 * (89 + R10) / 90
R.ok(cell_margin(sd90, '.500107')[0], 'Section 7.1: the earlier design would give %s at ninety goods (printed about .500107)'
     % mp.nstr(sd90, 10))

# ---------------------------------------------------------------- rows n = 90 and 203 at 40 digits
printed = {90: ('1.047878', '.999462', '.50010155', '.50012119', '.003927'),
           203: ('1.017896', '.999911', '.50001996', '.50002140', '.000289')}
for n in (90, 203):
    k = near[n][2][0]
    r = tie_mp(k, near[n][1])
    Hn = L_mp(k, r)
    u = mp.mpf(n) / (n - 1 + r)
    eq = mp.pi / (2 * n * mp.sin(mp.pi / n))
    vals = (u * r, u, eq, Hn / u, 100 * (Hn / u / eq - 1))
    res = [cell_margin(x, p) for x, p in zip(vals, printed[n])]
    R.note('n = %d: tie (%d, %d) at r = %s; fast %s slow %s equal %s optimal %s gain %s'
           % (n, k, k + 1, mp.nstr(r, 15), *[mp.nstr(x, 12) for x in vals]))
    R.ok(all(x[0] for x in res), 'table of Section 7.1, row n = %d: printed %s agree (smallest margin %s)'
         % (n, ' '.join(printed[n]), mp.nstr(min(x[1] for x in res), 3)))
    if n == 90:
        r90 = r
        R.ok(mp.nstr(r, 4) == '1.048' and cell_margin(Hn / u, '.50012119')[0],
             'Sections 1 and 7.1: ratio %s ~ 1.048 and guarantee .50012119 at ninety goods' % mp.nstr(r, 8))
        R.ok(abs(root_mp(k, r)) < mp.mpf('0.65') and abs(root_mp(k + 1, r)) < mp.mpf('0.65'),
             'the binding roots satisfy 0 < |lambda| < .65, as required in (14)')

bad = 0
k90 = near[90][2]
for j in k90:
    for a in [1 + (float(r90) - 1) * x / 10 for x in range(0, 10)] + [0.9, 0.5]:
        if L_d(j, a) < float(L_mp(j, r90)) - 1e-14:
            bad += 1
R.ok(bad == 0, 'n = 90: a smaller effective fast speed never lowers the binding lags (test)')

# ---------------------------------------------------------------- Corollary 7.2
A0 = mp.pi**2 / 12
s0 = 4 * A0
c1 = 54 * A0 + 2 * s0**2
R.ok(sp.simplify(16 * (sp.pi**2 / 12)**2 - sp.pi**4 / 9) == 0 and sp.simplify(4 * sp.pi**2 / 12 - sp.pi**2 / 3) == 0,
     'Corollary 7.2: 16 A_0^2 = pi^4/9 and s_0 = pi^2/3 (exact)')
R.note('s_0 = %s, coefficient 54 A_0 + 2 s_0^2 = %s, pi^4/9 = %s' % (mp.nstr(s0, 12), mp.nstr(c1, 12), mp.nstr(mp.pi**4 / 9, 12)))
res = []
for n in (400, 800, 1600, 3200, 6400):
    cands = []
    for k in range(n - 17, n - 10):
        r = tie_mp(k)
        if r is None:
            continue
        Lk = L_mp(k, r)
        near_env = min(L_mp(j, r) for j in range(n - 30, n + 1) if j not in (k, k + 1))
        if near_env >= Lk:
            cands.append(((n - 1 + r) / n * Lk, r, k, near_env - Lk))
    val, r, k, gap = max(cands)
    Hn = L_mp(k, r)
    far = min(L_mp(j, r) for j in range(3, n - 30))
    on_env = far > Hn and mp.pi / (2 * (1 + r)) > Hn
    u = mp.mpf(n) / (n - 1 + r)
    Rn = Hn / u
    hn = mp.pi / (2 * n * mp.sin(mp.pi / n))
    sn = n**2 * (1 - u)
    res.append((n, sn, s0 + c1 / n, n**3 * (Rn - hn)))
    R.ok((k, k + 1) == (n - 14, n - 13) and on_env,
         'n = %d: best tie on the envelope is (n-14, n-13); nearest other length in n-30..n is higher by %s x n^-4; '
         's_n = %s (two-term %s), n^3(R_n* - h_n) = %s'
         % (n, mp.nstr(gap * n**4, 5), mp.nstr(sn, 10), mp.nstr(s0 + c1 / n, 10), mp.nstr(n**3 * (Rn - hn), 10)))
e_s = [abs(x[1] - x[2]) for x in res]
e_R = [abs(x[3] - mp.pi**4 / 9) for x in res]
R.ok(all(e_s[i + 1] < e_s[i] / 3 for i in range(len(res) - 1)),
     'Corollary 7.2: s_n - s_0 - (54 A_0 + 2 s_0^2)/n falls about 4x per doubling of n (O(n^-2)): %s'
     % ', '.join(mp.nstr(x, 3) for x in e_s))
R.ok(all(e_R[i + 1] < e_R[i] / 1.7 for i in range(len(res) - 1)),
     'Corollary 7.2: n^3 (R_n* - h_n) - pi^4/9 falls about 2x per doubling of n (O(1/n)): %s'
     % ', '.join(mp.nstr(x, 3) for x in e_R))
bad = 0
for j in (500, 1000, 2000):
    for q in (mp.mpf('0.002'), mp.mpf('0.005'), mp.mpf('-0.004')):
        x = mp.mpf(1) / j
        approx = mp.mpf(1) / 2 - x * q * (1 - q) / 2 + A0 * x**2
        if abs(L_mp(j, 1 / (1 - q)) - approx) > 5 * (abs(x) + abs(q))**4:
            bad += 1
R.ok(bad == 0, 'Corollary 7.2 proof: L(x, q) = 1/2 - x q(1-q)/2 + A_0 x^2 + O((|x|+|q|)^4) at nine spot values (test)')
R.ok(abs(L_mp(37, 1) - mp.pi / 37 / (2 * mp.sin(mp.pi / 37))) < mp.mpf(10)**-35,
     'Corollary 7.2 proof: L(x, 0) = pi x/(2 sin(pi x)) (j = 37, 40 digits)')

R.finish()
