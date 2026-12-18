"""Section 10: the time-domain ratios, the four thresholds, the contour counts and the spillover counts.

The cycle economy with unit speeds under (M) and a fixed lag tau: x' = (A - I) x(t - tau) for the deviation
x from (1/3, 1/3, 1/3), with the constant history x0 = (.002, -.001, -.001) on [-tau, 0]. Since A is the
cyclic shift and x0 has zero sum, x(t) = 2 Re(c y(t) v) with v_j = omega^j (omega = e^{2 pi i/3}), where y
solves the scalar equation y' = mu y(t - tau), y = 1 on [-tau, 0], mu = omega - 1 = sqrt3 e^{5 pi i/6}, and
v^T v = 0 gives |x(t)|/|x0| = |y(t)| exactly. The method of steps in closed form gives
    y(t) = sum_{k >= 0, t - (k-1) tau >= 0} mu^k (t - (k-1) tau)^k / k!.
Rigorous (outward-rounded interval arithmetic, code/lib/intervals.py; mu^k from the exact values of
cos and sin at multiples of pi/6):
 - the terminal-to-initial distance ratios |y(35)| at tau = .9, 1, 1.1 times the critical lag
   pi/(3 sqrt3), printed .02173, .69062, 10.06932 (every printed digit);
 - all prices stay positive on [0, 35] (not only on a sample): |y| is enclosed at the 1401 times
   t = .025 j, and with |y'| <= sqrt3 max|y| this bounds max|y| on [0, 35]; then |x_i(t)| <= |x0| max|y| < 1/3;
 - the thresholds .604600, .654580 (myopic) and 1.663345, 1.731346 (forward, discount one) for the
   cycle C and for .9C + .1J (mode 1 - .9 omega on the zero-sum plane).
Check at 60 digits: the scalar closed form solves the delay equation (central differences at four times) and
agrees with the 3 x 3 matrix closed form.
Floating point (argument principle on a half disk; a diagnostic, as in the text): for each threshold the
open right half-plane count per complex mode changes from 0 to 1 under (M) and from 1 to 2 under (F) between
.98 and 1.02 times the critical lag; at the common mean .957796175240 of the spillover example of
Section 8.4 the pure lag gives one forward unstable root and the mixed law two.

Run from the folder final:  python3 -I -B code/time_domain/time_domain_checks.py
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, PI, Report, atan, gt, hi, iv, lt, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402

iv.dps = 60
PI = iv.pi
S3 = iv.sqrt(3)
R = Report()


def in_cell(x, text):
    dec = len(text.split('.')[1]) if '.' in text else 0
    half = Fr(5, 10**(dec + 1))
    p = Fr(text)
    return gt(x, I(p - half)) and lt(x, I(p + half))


# cos and sin of m pi/6, m = 0..11 (exact values)
COS6 = [1, S3 / 2, I(1) / 2, 0, -I(1) / 2, -S3 / 2, -1, -S3 / 2, -I(1) / 2, 0, I(1) / 2, S3 / 2]
SIN6 = [COS6[(m - 3) % 12] for m in range(12)]


def y_iv(t, tau):
    """Interval enclosure of the real and imaginary parts of y(t)."""
    re, im = I(0), I(0)
    k = 0
    fact = I(1)
    while True:
        base = t - (k - 1) * tau
        if lt(base, 0):
            break
        # if base contains 0 the term (whose interval then contains 0) is kept: the enclosure holds either way
        mag = iv.sqrt(3)**k * base**k / fact
        m = (5 * k) % 12
        re += mag * COS6[m]
        im += mag * SIN6[m]
        k += 1
        fact *= k
    return re, im


tau_c = PI / (3 * S3)
R.ok(in_cell(tau_c, '.604600'), 'critical lag of the cycle at equal speeds pi/(3 sqrt3) = %s' % istr(tau_c, 12))

# ---------------------------------------------------------------- closed form against the matrix form
mp.mp.dps = 60
om = mp.exp(2j * mp.pi / 3)
mu = om - 1


def y_mp(t, tau):
    tot, k = mp.mpc(0), 0
    while t - (k - 1) * tau >= 0:
        tot += mu**k * (t - (k - 1) * tau)**k / mp.factorial(k)
        k += 1
    return tot


A = mp.matrix(3, 3)
for j in range(3):
    A[(j + 1) % 3, j] = 1
B = A - mp.eye(3)
x0 = mp.matrix([mp.mpf('0.002'), mp.mpf('-0.001'), mp.mpf('-0.001')])


def x_matrix(t, tau):
    x, Bk, k = mp.matrix(3, 1), mp.eye(3), 0
    while t - (k - 1) * tau >= 0:
        x += Bk * x0 * ((t - (k - 1) * tau)**k / mp.factorial(k))
        Bk = Bk * B
        k += 1
    return x


bad = 0
tau = mp.pi / (3 * mp.sqrt(3))
for t in (mp.mpf('0.3'), mp.mpf('5.1'), mp.mpf('20.7'), mp.mpf(35)):
    if abs(mp.norm(x_matrix(t, tau)) / mp.norm(x0) - abs(y_mp(t, tau))) > mp.mpf(10)**-40:
        bad += 1
    h = mp.mpf(10)**-20
    der = (y_mp(t + h, tau) - y_mp(t - h, tau)) / (2 * h)
    if abs(der - mu * (y_mp(t - tau, tau) if t >= tau else 1)) > mp.mpf(10)**-18:
        bad += 1
R.ok(bad == 0, 'the scalar closed form solves y\' = mu y(t - tau) and |x(t)|/|x0| = |y(t)| equals the 3 x 3 matrix '
     'closed form (4 times, 60 digits)')

# ---------------------------------------------------------------- ratios and positivity
norm_x0 = iv.sqrt(I('0.002')**2 + 2 * I('0.001')**2)
printed = {'0.9': '.02173', '1': '.69062', '1.1': '10.06932'}
for fac in ('0.9', '1', '1.1'):
    tau_i = I(fac) * tau_c
    re, im = y_iv(I(35), tau_i)
    ratio = iv.sqrt(re**2 + im**2)
    gmax = I(0)
    for j in range(1401):
        re_j, im_j = y_iv(I(j) / 40, tau_i)
        gmax = iv.mpf([0, max(hi(gmax), hi(iv.sqrt(re_j**2 + im_j**2)))])
    hstep = I(1) / 80                       # every t in [0, 35] is within .0125 of a grid time
    Mbound = gmax / (1 - hstep * S3)        # M <= G + h sqrt3 M
    worst = norm_x0 * Mbound
    R.ok(in_cell(ratio, printed[fac]) and lt(worst, I(1) / 3),
         'factor %s: |x(35)|/|x0| = %s (printed %s); max|y| on [0, 35] <= %s, so every price stays above '
         '1/3 - %s > 0 (interval)' % (fac, istr(ratio, 10), printed[fac], mp.nstr(hi(Mbound), 6), mp.nstr(hi(worst), 4)))


# ---------------------------------------------------------------- thresholds
def H_iv(lam_re, lam_im, d):
    m = iv.sqrt(lam_re**2 + lam_im**2)
    th = atan(lam_re / abs(lam_im))          # theta = pi/2 - |arg lambda|, lambda in the right half-plane
    if d is None:
        return th / m
    w = iv.sqrt(d**2 * (iv.sqrt(1 + 4 * m**2 / d**2) - 1) / 2)
    return (th + atan(w / d)) / w


cyc = (I(3) / 2, -S3 / 2)                                  # 1 - omega
mix = (1 + I('0.9') / 2, -I('0.9') * S3 / 2)               # 1 - .9 omega
th_vals = (H_iv(*cyc, None), H_iv(*mix, None), H_iv(*cyc, I(1)), H_iv(*mix, I(1)))
R.ok(all(in_cell(v, p) for v, p in zip(th_vals, ('.604600', '.654580', '1.663345', '1.731346'))),
     'thresholds %s (printed .604600, .654580, 1.663345, 1.731346; interval)' % ', '.join(istr(v, 9) for v in th_vals))

# ---------------------------------------------------------------- contour counts (floating diagnostic)
mp.mp.dps = 20


def H_mp(lam, d):
    lam = mp.mpc(lam)
    m = abs(lam)
    th = mp.pi / 2 - abs(mp.arg(lam))
    if d == mp.inf:
        return th / m
    w = mp.sqrt(d**2 * (mp.sqrt(1 + 4 * m**2 / d**2) - 1) / 2)
    return (th + mp.atan(w / d)) / w


def count_rhp(fac, Rr=6, N=4000):
    """Zeros of fac(s) in Re s > 0, |s| < Rr: winding number along the imaginary segment and the half circle."""
    pts = [1j * Rr - 2j * Rr * t / N for t in range(N + 1)]
    pts += [Rr * mp.exp(1j * (-mp.pi / 2 + mp.pi * t / N)) for t in range(1, N + 1)]
    tot, prev = 0, None
    for sv in pts:
        val = fac(sv)
        if prev is not None:
            tot += mp.arg(val / prev)
        prev = val
    return int(mp.nint(tot / (2 * mp.pi)))


lam_cyc = 1 - mp.exp(2j * mp.pi / 3)
lam_mix = 1 - mp.mpf('0.9') * mp.exp(2j * mp.pi / 3)
bad = 0
for lamv, d in ((lam_cyc, mp.inf), (lam_mix, mp.inf), (lam_cyc, mp.mpf(1)), (lam_mix, mp.mpf(1))):
    for lamm in (lamv, mp.conj(lamv)):
        crit = H_mp(lamm, d)
        counts = []
        for f in ('0.98', '1.02'):
            tl = mp.mpf(f) * crit
            if d == mp.inf:
                fac = lambda sv, lamm=lamm, tl=tl: sv + lamm * mp.exp(-sv * tl)
            else:
                fac = lambda sv, lamm=lamm, tl=tl, d=d: sv * (sv - d) - d * lamm * mp.exp(-sv * tl)
            counts.append(count_rhp(fac))
        if tuple(counts) != ((0, 1) if d == mp.inf else (1, 2)):
            bad += 1
        R.note('mode %s, %s: right half-plane count %d at .98 and %d at 1.02 times %s'
               % (mp.nstr(lamm, 6), 'myopic' if d == mp.inf else 'forward, delta = 1', counts[0], counts[1], mp.nstr(crit, 7)))
R.ok(bad == 0, 'Section 10: the count per complex mode changes 0 -> 1 under (M) and 1 -> 2 under (F) across each threshold '
     '(floating diagnostic)')

# spillover example of Section 8.4 at the common mean
mp.mp.dps = 30
lamf = mp.mpf('0.01') - 1j * 33 * mp.sqrt(3) / 100
mf = abs(lamf)
thf = mp.atan(mp.mpf('0.01') / abs(mp.im(lamf)))
wf = mp.sqrt((mp.sqrt(1 + 4 * mf**2) - 1) / 2)
omf = mp.mpf('0.98') * wf
zf = (omf / mf) * mp.exp(1j * thf) * (1 + 1j * omf)
af = abs(1 - zf)**2 / (2 * (1 - mp.re(zf)))
bf = 2 * mp.atan2(1 - mp.re(zf), mp.im(zf))
common = mp.mpf('0.957796175240')
mp.mp.dps = 20
pure = count_rhp(lambda sv: sv * (sv - 1) - lamf * mp.exp(-sv * common), Rr=4, N=6000)
scale = common / (af * bf / omf)          # stretch the chord law of Section 8.4 to the common mean
mixed = count_rhp(lambda sv: sv * (sv - 1) - lamf * ((1 - af) + af * mp.exp(-sv * scale * bf / omf)), Rr=4, N=6000)
R.ok(pure == 1 and mixed == 2, 'Section 10: at the common mean .957796175240 the pure lag has %d forward unstable root '
     'and the mixed law %d (floating diagnostic)' % (pure, mixed))

R.finish()
