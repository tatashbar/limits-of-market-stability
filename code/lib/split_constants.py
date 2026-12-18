"""Certified enclosures of the constants of Theorem A.1 (c) and Theorem B.1 (H_k, t_k, u_k, a_k, R_k).

Every call computes the enclosures afresh and verifies the property that defines each constant by
outward-rounded interval arithmetic; if a verification fails, ArithmeticError is raised. Floating
point (mpmath `mp`, 70 digits) is used only to PROPOSE the centres of the boxes; it decides nothing.

Rounding. All verifications use the interval context `iv` of mpmath through the shared module
`intervals.py` (lower endpoints rounded towards minus infinity, upper endpoints towards plus infinity at
`iv.prec` bits; 50 decimal digits here, set on entry and restored on exit). Arctangent and arcsine are
the outward-rounded `atan`, `asin` of `intervals.py`; pi is mpmath's interval constant at the working
precision. Box endpoints are exact binary numbers (no decimal rounding enters a box). Derivatives are
obtained by forward-mode differentiation (class `Jet`) whose components are themselves intervals, so an
evaluation over a box encloses the value and the first and second derivatives over the whole box.

Definitions verified here (numbers of the paper):

  c (Theorem A.1): the zero in (1, 4) of
      f(c) = asin((c+2) / (2 sqrt(1+2c))) - pi sqrt(1+2c) / (2(1+c)).
    The arcsine argument increases (derivative (c-1)/(2(1+2c)^(3/2)) > 0) and the second term
    decreases in c, so the zero is unique; it is ENCLOSED by f(c_lo) < 0 < f(c_hi) (interval signs).
    Also returned: H = pi/(2(1+c)) (= H_0 of Proposition A.2, r_0 = c) and theta_* = H sqrt(1+2c).

  H_k, t_k (Theorem B.1, k = 9, 10), with G_k(t, h) = Re[(1 + i tan t) z^(-k)],
    z = 1 - (t/h)(sin t + i cos t), evaluated without tan as A_k - sin(t) B_k (recursion of the text).
    On a t-box T = [t_lo, t_hi] and an h-box [h_lo, h_hi] the following are proved:
      (i)   dG_k/dh > 0 on T x [h_lo, h_hi];
      (ii)  d2G_k/dt2 < 0 on T x [h_lo, h_hi];
      (iii) dG_k/dt > 0 at t_lo and < 0 at t_hi, for every h in [h_lo, h_hi];
      (iv)  G_k(t, h_lo) < 1 on T: value at the centre t_c plus (interval derivative on T) x (t - t_c);
      (v)   G_k(t_c, h_hi) > 1.
    Hence M(h) = max_T G_k(., h) is continuous and strictly increasing, M(h_lo) < 1 < M(h_hi), and
    H_k is the unique h in (h_lo, h_hi) with M(h) = 1; by (ii)-(iii) the maximum is attained at a
    unique interior angle t_k of T.

  u_k: the zero of Z(t, h) = (t/h)^2 - 4 (t/h) sin t + 3 in [1.10, 1.14] at h = H_k. Proved:
    dZ/dt < 0 on [1.10, 1.14] x h-box (bisection into cells), Z(u_lo, h) > 0 > Z(u_hi, h) for all h in
    the h-box; so for every h in the h-box the zero in [1.10, 1.14] is unique and lies in [u_lo, u_hi].

  a_k = -1 / Re S_k(t_k, H_k), S_k = sum_{l=1..k} z^(-l): interval evaluation over T x h-box.
  R_k = ((u_k/H_k)^2 - 1) / 2: interval evaluation over u-box x h-box (equal to -1/Re S_2(u_k, H_k),
    which is evaluated too as a cross-check).
  lambda_k = (t_k/H_k)(sin t_k + i cos t_k): interval evaluation (real and imaginary parts).

Usage (programs run from the folder `final` with `python3 -I -B`):
    sys.path.insert(0, <folder code/lib>)
    from split_constants import enclose_c, enclose_split, r_star
    c = enclose_c()            # dict of intervals: c, H, a, theta
    K = enclose_split(10)      # dict of intervals: H, t, u, a, R, R_check, lam_re, lam_im
    r_star(89)                 # interval enclosing (88 + R_10) H_10 / 89 (Proposition C.5)
Run time: about one second per call.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mpmath import mp, iv, mpf  # noqa: E402

from intervals import I, atan, asin, lt, gt  # noqa: E402

_IVT = type(iv.mpf(0))
_DIGITS = 50          # interval precision of all verifications (decimal digits)
H_HALF = mpf(2) ** -101   # half-width of the h-box  (about 3.9e-31, width about 7.9e-31)
T_HALF = mpf(2) ** -57    # half-width of the t-box  (about 6.9e-18, width about 1.4e-17)
U_HALF = mpf(2) ** -94    # half-width of the u-box  (about 5.0e-29)
C_HALF = mpf(2) ** -140   # half-width of the c-box  (about 7.2e-43)


class _Prec:
    """Sets the interval and float precisions for the duration of a computation."""

    def __enter__(self):
        self.old = (iv.prec, mp.prec)
        iv.dps = _DIGITS
        mp.dps = 70
        return self

    def __exit__(self, *a):
        iv.prec, mp.prec = self.old


# --------------------------------------------------------------------------- jets

def _is_iv(x):
    return isinstance(x, _IVT)


def _sin(x):
    return iv.sin(x) if _is_iv(x) else mp.sin(x)


def _cos(x):
    return iv.cos(x) if _is_iv(x) else mp.cos(x)


class Jet:
    """Second-order Taylor jet (value, first derivative, second derivative) in one variable.

    Components are intervals (iv) or floats (mp). Arithmetic follows the exact rules of
    differentiation, so with interval components the jet of an expression evaluated on a box encloses
    the value and both derivatives of that expression at every point of the box."""
    __slots__ = ('v', 'd', 'e')

    def __init__(self, v, d=0, e=0):
        self.v, self.d, self.e = v, d, e

    @staticmethod
    def var(x):
        return Jet(x, 1, 0)

    def __add__(s, o):
        if isinstance(o, Jet):
            return Jet(s.v + o.v, s.d + o.d, s.e + o.e)
        return Jet(s.v + o, s.d, s.e)
    __radd__ = __add__

    def __neg__(s):
        return Jet(-s.v, -s.d, -s.e)

    def __sub__(s, o):
        return s + (-o)

    def __rsub__(s, o):
        return (-s) + o

    def __mul__(s, o):
        if isinstance(o, Jet):
            return Jet(s.v * o.v, s.v * o.d + s.d * o.v, s.v * o.e + 2 * s.d * o.d + s.e * o.v)
        return Jet(s.v * o, s.d * o, s.e * o)
    __rmul__ = __mul__

    def inv(s):
        r = 1 / s.v
        r2 = r * r
        return Jet(r, -s.d * r2, (2 * s.d * s.d * r - s.e) * r2)

    def __truediv__(s, o):
        if isinstance(o, Jet):
            return s * o.inv()
        return Jet(s.v / o, s.d / o, s.e / o)

    def __rtruediv__(s, o):
        return s.inv() * o


def jsin(x):
    if isinstance(x, Jet):
        sv, cv = _sin(x.v), _cos(x.v)
        return Jet(sv, cv * x.d, cv * x.e - sv * x.d * x.d)
    return _sin(x)


def jcos(x):
    if isinstance(x, Jet):
        sv, cv = _sin(x.v), _cos(x.v)
        return Jet(cv, -sv * x.d, -sv * x.e - cv * x.d * x.d)
    return _cos(x)


def _lift(t, h):
    """t as a jet when h is a jet (interval operators do not accept jets on the right)."""
    return Jet(t) if isinstance(h, Jet) and not isinstance(t, Jet) else t


def val(x):
    return x.v if isinstance(x, Jet) else x


# --------------------------------------------------------------------------- the split functions

def geometry(t, h):
    """s = sin t, d = cos t, m = t/h, q = 1 - m s, U = |z|^2 = q^2 + m^2 d^2 (z = q - i m d)."""
    s, d = jsin(t), jcos(t)
    m = _lift(t, h) / h
    q = 1 - m * s
    U = q * q + m * m * d * d
    return s, d, m, q, U


def G_list(t, h, jmax):
    """[None, G_1, ..., G_jmax] and the lists A_j, B_j of z^(-j) = A_j + i d B_j (text recursion)."""
    s, d, m, q, U = geometry(t, h)
    A, B = 1, 0
    Gs, As, Bs = [None], [1], [0]
    d2 = d * d
    for _ in range(jmax):
        A, B = (q * A - m * d2 * B) / U, (m * A + q * B) / U
        Gs.append(A - B * s if isinstance(B, Jet) else A - s * B)
        As.append(A)
        Bs.append(B)
    return Gs, As, Bs


def G_k(t, h, k):
    return G_list(t, h, k)[0][k]


def re_S(t, h, k):
    """Re S_k = sum_{l=1..k} A_l."""
    _, As, _ = G_list(t, h, k)
    tot = As[1]
    for l in range(2, k + 1):
        tot = tot + As[l]
    return tot


def Zfun(t, h):
    m = _lift(t, h) / h
    return m * m - 4 * m * jsin(t) + 3


# --------------------------------------------------------------------------- c (Theorem A.1)

def f_c(C):
    """The defining function of c; increasing in c on (1, 4)."""
    arg = (C + 2) / (2 * iv.sqrt(1 + 2 * C))
    return asin(arg) - iv.pi * iv.sqrt(1 + 2 * C) / (2 * (1 + C))


def _need(cond, what):
    if not cond:
        raise ArithmeticError('verification failed: ' + what)


def enclose_c():
    """Returns dict(c, H, a, theta) of intervals; c is enclosed by a verified sign change of f_c."""
    with _Prec():
        g = lambda x: mp.asin((x + 2) / (2 * mp.sqrt(1 + 2 * x))) - mp.pi * mp.sqrt(1 + 2 * x) / (2 * (1 + x))
        c0 = mp.findroot(g, mpf('2.248097374913'))
        lo, hi = c0 - C_HALF, c0 + C_HALF
        _need(f_c(iv.mpf(lo)).b < 0, 'f(c_lo) < 0')
        _need(f_c(iv.mpf(hi)).a > 0, 'f(c_hi) > 0')
        C = iv.mpf([lo, hi])
        H = iv.pi / (2 * (1 + C))
        a = 2 * (1 + C) / iv.pi
        th = H * iv.sqrt(1 + 2 * C)
        return dict(c=C, H=H, a=a, theta=th)


# --------------------------------------------------------------------------- H_k, t_k, u_k, a_k, R_k

_START = {9: ('0.32210471155015699', '0.49460636401255504', '1.10812536476317707'),
          10: ('0.29217253643925790', '0.49455280777273484', '1.10822587914183828')}


def _propose(k):
    """Floating-point proposal (70 digits) of (t_k, H_k, u_k): only centres of the boxes."""
    t0, h0, u0 = (mpf(x) for x in _START[k])
    t, h = t0, h0
    for _ in range(60):
        for _ in range(6):  # maximize G_k(., h): Newton on dG/dt
            J = G_k(Jet.var(t), h, k)
            t = t - J.d / J.e
        Jh = G_k(t, Jet.var(h), k)
        dh = (Jh.v - 1) / Jh.d
        h = h - dh
        if abs(dh) < mpf(10) ** -66:
            break
    for _ in range(6):
        J = G_k(Jet.var(t), h, k)
        t = t - J.d / J.e
    u = u0
    for _ in range(40):
        J = Zfun(Jet.var(u), h)
        u = u - J.v / J.d
    return t, h, u


def _Zt_negative(hbox, lo, hi, depth=0):
    """dZ/dt < 0 on [lo, hi] x hbox by bisection; returns the number of cells."""
    J = Zfun(Jet.var(iv.mpf([lo, hi])), hbox)
    if J.d.b < 0:
        return 1
    _need(depth < 30, 'dZ/dt < 0 on [1.10, 1.14]')
    m = (lo + hi) / 2
    return _Zt_negative(hbox, lo, m, depth + 1) + _Zt_negative(hbox, m, hi, depth + 1)


def enclose_split(k):
    """Certified boxes for k in {9, 10}. Returns a dict of intervals:
    H (h-box), t (t-box), u (u-box), a, R, R_check (= -1/Re S_2 over the boxes), lam_re, lam_im,
    and the numbers of cells used for dZ/dt < 0 (Zt_cells)."""
    _need(k in (9, 10), 'k in {9, 10}')
    with _Prec():
        tc, hc, uc = _propose(k)
        h_lo, h_hi = hc - H_HALF, hc + H_HALF
        t_lo, t_hi = tc - T_HALF, tc + T_HALF
        hbox = iv.mpf([h_lo, h_hi])
        tbox = iv.mpf([t_lo, t_hi])
        # (i) dG/dh > 0 and (ii) d2G/dt2 < 0 on the box
        _need(G_k(tbox, Jet.var(hbox), k).d.a > 0, 'dG_k/dh > 0 on the box (k=%d)' % k)
        _need(G_k(Jet.var(tbox), hbox, k).e.b < 0, 'd2G_k/dt2 < 0 on the box (k=%d)' % k)
        # (iii) gradient bracket, uniformly in h
        _need(G_k(Jet.var(iv.mpf(t_lo)), hbox, k).d.a > 0, 'dG_k/dt > 0 at t_lo (k=%d)' % k)
        _need(G_k(Jet.var(iv.mpf(t_hi)), hbox, k).d.b < 0, 'dG_k/dt < 0 at t_hi (k=%d)' % k)
        # (iv) max over the t-box at h_lo below one: centre value + derivative bound x displacement
        tcI = iv.mpf(tc)
        upper = G_k(tcI, iv.mpf(h_lo), k) + G_k(Jet.var(tbox), iv.mpf(h_lo), k).d * (tbox - tcI)
        _need(upper.b < 1, 'max_T G_k(., h_lo) < 1 (k=%d)' % k)
        # (v) at h_hi the centre value exceeds one
        _need(G_k(tcI, iv.mpf(h_hi), k).a > 1, 'G_k(t_c, h_hi) > 1 (k=%d)' % k)
        # u_k: Z decreasing on [1.10, 1.14] and sign change across the u-box, for all h in the h-box
        zc = _Zt_negative(hbox, mpf('1.10'), mpf('1.14'))
        _need(Zfun(I('1.10'), hbox).a > 0 and Zfun(I('1.14'), hbox).b < 0, 'Z(1.10) > 0 > Z(1.14)')
        u_lo, u_hi = uc - U_HALF, uc + U_HALF
        _need(Zfun(iv.mpf(u_lo), hbox).a > 0, 'Z(u_lo, h) > 0 (k=%d)' % k)
        _need(Zfun(iv.mpf(u_hi), hbox).b < 0, 'Z(u_hi, h) < 0 (k=%d)' % k)
        _need(gt(iv.mpf(u_lo), I('1.10')) and lt(iv.mpf(u_hi), I('1.14')), 'u-box inside (1.10, 1.14)')
        ubox = iv.mpf([u_lo, u_hi])
        a = -1 / re_S(tbox, hbox, k)
        R = ((ubox / hbox) ** 2 - 1) / 2
        R_check = -1 / re_S(ubox, hbox, 2)
        _need(R.a <= R_check.b and R_check.a <= R.b, 'R_k = -1/Re S_2(u_k, H_k) (overlap)')
        m = tbox / hbox
        lam_re, lam_im = m * iv.sin(tbox), m * iv.cos(tbox)
        return dict(H=hbox, t=tbox, u=ubox, a=a, R=R, R_check=R_check, lam_re=lam_re, lam_im=lam_im,
                    Zt_cells=zc)


def r_star(N=89):
    """Interval enclosing R*_N = (N - 1 + R_10) H_10 / N (the normalized radius of Theorem B.2)."""
    K = enclose_split(10)
    with _Prec():
        return (N - 1 + K['R']) * K['H'] / N


if __name__ == '__main__':
    # Self-test: prints the certified enclosures (python3 -I -B code/lib/split_constants.py from `final`).
    def _show(x, n=40):
        mp.dps = n + 10
        out = '[%s, %s]' % (mp.nstr(mpf(x.a), n), mp.nstr(mpf(x.b), n))
        mp.dps = 15
        return out
    C = enclose_c()
    for key in ('c', 'H', 'a', 'theta'):
        print('A.1 %-7s %s' % (key, _show(C[key], 45)))
    for k in (9, 10):
        K = enclose_split(k)
        for key in ('H', 't', 'u', 'a', 'R', 'R_check', 'lam_re', 'lam_im'):
            print('k=%-2d %-7s %s' % (k, key, _show(K[key], 40)))
    rs = r_star(89)
    print('R*_89 = (88 + R_10) H_10 / 89 in %s; below .50016925: %s' % (_show(rs, 20), lt(rs, I('0.50016925'))))
    print('RESULT: PASS' if lt(rs, I('0.50016925')) else 'RESULT: FAIL')
