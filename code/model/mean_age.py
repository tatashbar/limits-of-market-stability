"""Section 4: the mean-age radius (Theorem 4.1, equations (7)-(9)) and the remark after it.

Checks
 1. Support inequality (7): x >= A_g(1 - cos x) + B_g sin x for x >= 0, with equality at x = g
    (grid of 120 angles g in (0, 2 pi) and 1500 points x in [0, 30]; mpmath, 30 digits; a test).
 2. Chord law: z = 1 - a + a e^{i beta} with 0 <= a <= 1, 0 < beta < pi for the first target, and the
    second target never gives a smaller a beta (2000 random modes; a test).
 3. Rule (M): min over omega of the chord mean equals theta/m (40 random modes; a test).
 4. Sign test (9) on a 200 x 400 grid of theta in [pi/3, pi/2], eta_0 in (0, pi/2) (a test); the two
    identities of the proof, A_g - B_g tan(g/2) = (2 tan(g/2) - g)/(1 - cos g) and
    sin(g/2)(1 - sin th sin eta) - cos(g/2) cos th sin eta = cos eta sin((th - eta)/2) (2000 random
    points, 30 digits); A increasing and B decreasing on (0, pi) (grid).
 5. The third case of the proof, by outward-rounded interval arithmetic (rigorous):
    B_{2pi/3}/A_{2pi/3} < 1/6 < tan(pi/16) and B_{3pi/4} < 0, first with the true pi and then with
    pi and sqrt 3 replaced by the intervals [3.14159, 3.14160] and [1.73205, 1.73206] printed in
    the text ("These comparisons follow by substitution").
 6. Rule (F): for theta >= pi/3 the exact modal mean radius (8) (minimum of a beta/omega over a grid
    of 1500 frequencies) equals H_delta (25 random modes; a test); a mode with small angle (the data
    of Section 8.5) has a smaller mean radius than H_delta.
 7. Remark after Theorem 4.1: with mass b/L at L and the rest at 0, the root near
    s = (z - log(L/b) + i pi)/L is stable and tends to the imaginary axis (L = 10^2 .. 10^5, both rules).

Run from the folder final:  python3 -I -B code/model/mean_age.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, PI, Report, iv, lt, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402

mp.mp.dps = 30
R = Report()


def Ag(g):
    return (mp.sin(g) - g * mp.cos(g)) / (1 - mp.cos(g))


def Bg(g):
    return g * mp.cot(g / 2) - 1


# ---------------------------------------------------------------- 1. support inequality (7)
bad = 0
for g in mp.linspace(mp.mpf('0.01'), 2 * mp.pi - mp.mpf('0.01'), 120):
    A, B = Ag(g), Bg(g)
    if abs(A * (1 - mp.cos(g)) + B * mp.sin(g) - g) > mp.mpf(10)**-25:
        bad += 1
    for x in mp.linspace(0, 30, 1500):
        if x - (A * (1 - mp.cos(x)) + B * mp.sin(x)) < -mp.mpf(10)**-20:
            bad += 1
R.ok(bad == 0, 'inequality (7) on the grid, with equality at x = gamma (test)')


def wfun(m, dl):
    if dl == mp.inf:
        return mp.mpf(m)
    return mp.sqrt(dl**2 * (mp.sqrt(1 + 4 * m**2 / dl**2) - 1) / 2)


def H(m, th, dl):
    ww = wfun(m, dl)
    return th / ww if dl == mp.inf else (th + mp.atan(ww / dl)) / ww


def chord(zv):
    beta = 2 * mp.atan2(1 - mp.re(zv), mp.im(zv))
    a = abs(1 - zv)**2 / (2 * (1 - mp.re(zv)))
    return a, beta


def target(om, m, th, dl, second=False):
    eta = 0 if dl == mp.inf else mp.atan(om / dl)
    ang = (mp.pi - th + eta) if second else (th + eta)
    mod = om / m if dl == mp.inf else om * mp.sqrt(1 + (om / dl)**2) / m
    return mod * mp.exp(1j * ang)


# ---------------------------------------------------------------- 2. chord law
random.seed(2)
bad = 0
for trial in range(2000):
    m = mp.mpf(random.uniform(0.05, 4))
    th = mp.mpf(random.uniform(0.01, float(mp.pi / 2)))
    dl = random.choice([mp.inf, mp.mpf(random.uniform(0.05, 20))])
    om = wfun(m, dl) * mp.mpf(random.uniform(0.001, 1))
    z1 = target(om, m, th, dl)
    a1, b1 = chord(z1)
    a2, b2 = chord(target(om, m, th, dl, True))
    if abs((1 - a1) + a1 * mp.exp(1j * b1) - z1) > mp.mpf(10)**-20:
        bad += 1
    if not (0 <= a1 <= 1 + mp.mpf(10)**-25) or not (0 < b1 < mp.pi):
        bad += 1
    if a2 * b2 < a1 * b1 - mp.mpf(10)**-20:
        bad += 1
R.ok(bad == 0, 'chord law: 0 <= a <= 1, 0 < beta < pi, second target never better (test, 2000 random modes)')


def modal_mean(m, th, dl, N):
    ww = wfun(m, dl)
    best = mp.inf
    for kk in range(1, N + 1):
        om = ww * kk / N
        a, b = chord(target(om, m, th, dl))
        best = min(best, a * b / om)
    return best


# ---------------------------------------------------------------- 3. rule (M)
bad = 0
for trial in range(40):
    m = mp.mpf(random.uniform(0.05, 4))
    th = mp.mpf(random.uniform(0.01, float(mp.pi / 2)))
    if abs(modal_mean(m, th, mp.inf, 800) - th / m) > mp.mpf(10)**-12:
        bad += 1
R.ok(bad == 0, 'Theorem 4.1 (M): min over omega of the chord mean equals theta/m (test, 40 random modes)')

# ---------------------------------------------------------------- 4. sign test (9) and identities
bad = 0
for th in mp.linspace(mp.pi / 3, mp.pi / 2, 200):
    for eta in mp.linspace(mp.mpf('1e-6'), mp.pi / 2 - mp.mpf('1e-6'), 400):
        g = th + eta
        if Ag(g) * (1 - mp.sin(th) * mp.sin(eta)) < Bg(g) * mp.cos(th) * mp.sin(eta):
            bad += 1
R.ok(bad == 0, '(9) holds on the grid theta in [pi/3, pi/2] x eta_0 in (0, pi/2) (test)')
bad = 0
for trial in range(2000):
    g = mp.mpf(random.uniform(0.01, 3.1))
    if abs(Ag(g) - Bg(g) * mp.tan(g / 2) - (2 * mp.tan(g / 2) - g) / (1 - mp.cos(g))) > mp.mpf(10)**-20:
        bad += 1
    th = mp.mpf(random.uniform(0, 1.57))
    eta = mp.mpf(random.uniform(0, 1.57))
    gg = th + eta
    lhs = mp.sin(gg / 2) * (1 - mp.sin(th) * mp.sin(eta)) - mp.cos(gg / 2) * mp.cos(th) * mp.sin(eta)
    if abs(lhs - mp.cos(eta) * mp.sin((th - eta) / 2)) > mp.mpf(10)**-20:
        bad += 1
R.ok(bad == 0, 'proof of Theorem 4.1: the two identities of the second case (2000 random points)')
bad = 0
prevA = prevB = None
for g in mp.linspace(mp.mpf('0.001'), mp.pi - mp.mpf('0.001'), 3000):
    a_, b_ = Ag(g), Bg(g)
    if prevA is not None and (a_ <= prevA or b_ >= prevB):
        bad += 1
    prevA, prevB = a_, b_
R.ok(bad == 0, 'A_gamma increasing and B_gamma decreasing on (0, pi) (grid)')


# ---------------------------------------------------------------- 5. third case, intervals
def third_case(P, S3):
    """B/A at 2pi/3, tan(pi/16), B at 3pi/4 from enclosures P of pi and S3 of sqrt 3."""
    g = 2 * P / 3          # sin g = sqrt3/2, cos g = -1/2, cot(g/2) = 1/sqrt3
    A23 = (S3 / 2 + g / 2) / (I(3) / 2)
    B23 = g / S3 - 1
    t16 = iv.sqrt(4 + 2 * iv.sqrt(2)) - iv.sqrt(2) - 1      # tan(pi/16), algebraic
    B34 = (3 * P / 4) * (iv.sqrt(2) - 1) - 1                 # cot(3pi/8) = sqrt2 - 1
    return B23 / A23, t16, B34


rat, t16, B34 = third_case(PI, iv.sqrt(3))
t16_direct = iv.tan(PI / 16)
R.ok(lt(rat, I(1) / 6) and lt(I(1) / 6, t16) and lt(B34, 0) and lt(abs(t16 - t16_direct), I('1e-40')),
     'B_{2pi/3}/A_{2pi/3} = %s < 1/6 < tan(pi/16) = %s, B_{3pi/4} = %s < 0 (interval)'
     % (istr(rat, 8), istr(t16, 8), istr(B34, 6)))
rat2, t162, B342 = third_case(I('3.14159', '3.14160'), I('1.73205', '1.73206'))
R.ok(lt(rat2, I(1) / 6) and lt(I(1) / 6, t162) and lt(B342, 0)
     and lt(I('3.14159'), PI) and lt(PI, I('3.14160')) and lt(I('1.73205'), iv.sqrt(3)) and lt(iv.sqrt(3), I('1.73206')),
     'the same with pi in [3.14159, 3.14160] and sqrt3 in [1.73205, 1.73206], as printed (interval)')
# (1 - sin th)/cos th = tan(pi/4 - th/2) is decreasing and equals tan(pi/16) at th = 3pi/8
th38 = 3 * PI / 8
R.ok(lt(abs((1 - iv.sin(th38)) / iv.cos(th38) - iv.tan(PI / 16)), I('1e-40')),
     '(1 - sin theta)/cos theta = tan(pi/16) at theta = 3pi/8 (interval)')

# ---------------------------------------------------------------- 6. rule (F), brute force
bad = 0
for trial in range(25):
    m = mp.mpf(random.uniform(0.1, 4))
    th = mp.mpf(random.uniform(float(mp.pi / 3), float(mp.pi / 2)))
    dl = mp.mpf(random.choice([0.05, 0.3, 1, 3, 10]))
    if abs(modal_mean(m, th, dl, 1500) - H(m, th, dl)) > mp.mpf(10)**-12:
        bad += 1
R.ok(bad == 0, 'Theorem 4.1 (F), theta >= pi/3: exact modal mean radius (8) equals H_delta (test, 25 random modes)')
m, th, dl = mp.mpf('0.25'), mp.pi / 20, mp.mpf('0.25') / mp.sqrt(2)
mm = modal_mean(m, th, dl, 4000)
R.ok(mm < H(m, th, dl), 'a small-angle mode (Section 8.5 data) has mean radius %s < H_delta = %s'
     % (mp.nstr(mm, 10), mp.nstr(H(m, th, dl), 10)))

# ---------------------------------------------------------------- 7. remark after Theorem 4.1
bad = 0
lamv = mp.mpf('0.8') - 0.3j
bb = mp.mpf('0.2')
for L in [mp.mpf(10)**e for e in (2, 3, 4, 5)]:
    for dl in (mp.inf, mp.mpf(1)):
        def Dz(zz, L=L, dl=dl):
            sv = (zz - mp.log(L / bb) + 1j * mp.pi) / L
            kv = (1 - bb / L) + (bb / L) * mp.exp(-sv * L)
            return (sv + lamv * kv) if dl == mp.inf else (sv * (sv - dl) - dl * lamv * kv)
        z0 = mp.findroot(Dz, mp.mpf('0.01'))
        sv = (z0 - mp.log(L / bb) + 1j * mp.pi) / L
        if not (mp.re(sv) < 0 and abs(z0) < 0.1):
            bad += 1
        if dl == mp.inf:
            R.note('L = %s: stable root s = %s' % (mp.nstr(L, 3), mp.nstr(sv, 8)))
R.ok(bad == 0, 'remark after Theorem 4.1: a stable root tends to the imaginary axis as L grows (both rules)')

R.finish()
