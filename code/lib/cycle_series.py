"""Taylor coefficients of the cycle-margin interpolation L(x, q) of Lemma C.1, with outward rounding.

Lemma C.1 (equation (23) of the text): with C = 2 pi, u solves u = iC - log(1 - q(1 - e^{-xu})),
W = (e^{xu} - 1)/(iCx), J = log W, J# its coefficientwise conjugate, U0 = (J + J#)/2,
V0 = (J - J#)/(2i), and L(x, q) = e^{-U0} V0/(Cx). At x = 1/k and real q = a/(1+a), L is the myopic
margin of the first harmonic of the directed k-cycle containing the market of speed 1 + a (slow
markets at speed one).

Coefficients of W. Lagrange inversion in x (the text's formula, rederived in the program
lemC1_shape.py) gives for b >= 0 and 0 <= j <= b

  [x^b q^j] W = A(b, j)/((b+1)! j!) * sum_{v=0}^{j} binom(b+1, v) (iC)^{b-v} v! s(j, v),
  A(b, j) = sum_{l=0}^{j} (-1)^l binom(j, l) (1 - l)^b,

with s(j, v) the unsigned Stirling numbers of the first kind, and [x^b q^j] W = 0 for j > b. The
rational factors are computed exactly (fractions); the powers of C = 2 pi are outward-rounded
intervals. Every coefficient of W, J, U0, V0 and L is a polynomial in q whose coefficients are
(complex) intervals of mpmath's `iv` context, so each computed coefficient interval contains the
true coefficient. The series operations are the formal identities W' = W J' (logarithm) and
E' = -U0' E for E = e^{-U0} (exponential), in x, truncated at degree M.

`coefficients(M)` returns g[0..M-1], where g[j] is the list of real intervals of the coefficients of
q^0, q^1, ... in g_j(q) = [x^j] L(x, q).

Remainder. For complex |x| <= R = 1/8, |q| <= R the function L is analytic with |L| < 5 (Lemma C.1;
the constants are verified in lemC1_shape.py). By Cauchy's inequalities |g_j(q)| <= 5 R^-j for
|q| <= R, and |g_j^(b)(q)| <= 5 b! R^-j/(R - Q)^b for |q| <= Q < R. The functions `tail_*` give the
resulting bounds for the omitted terms j >= M.
"""
from fractions import Fraction
from math import comb, factorial

from mpmath import iv

R = Fraction(1, 8)


def _stirling1_unsigned(n):
    """Table s[j][v] of unsigned Stirling numbers of the first kind, 0 <= v <= j <= n."""
    s = [[0] * (n + 1) for _ in range(n + 1)]
    s[0][0] = 1
    for j in range(1, n + 1):
        for v in range(1, j + 1):
            s[j][v] = s[j - 1][v - 1] + (j - 1) * s[j - 1][v]
    return s


def w_rational(M):
    """Exact data of W: r[b][j] = {p: rational} meaning [x^b q^j] W = sum_p r * (iC)^p."""
    st = _stirling1_unsigned(M)
    out = []
    for b in range(M + 1):
        row = []
        for j in range(b + 1):
            A = sum((-1) ** l * comb(j, l) * (1 - l) ** b for l in range(j + 1))
            terms = {}
            if A != 0:
                pref = Fraction(A, factorial(b + 1) * factorial(j))
                for v in range(j + 1):
                    if st[j][v]:
                        p = b - v
                        terms[p] = terms.get(p, 0) + pref * comb(b + 1, v) * factorial(v) * st[j][v]
            row.append(terms)
        out.append(row)
    return out


def _I(fr):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


# complex interval = (re, im); polynomial in q = list of complex intervals
def _cadd(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _cscale(a, r):
    return (a[0] * r, a[1] * r)


def _padd(p, r):
    n = max(len(p), len(r))
    z = (iv.mpf(0), iv.mpf(0))
    return [_cadd(p[i] if i < len(p) else z, r[i] if i < len(r) else z) for i in range(n)]


def _pmul(p, r):
    z = (iv.mpf(0), iv.mpf(0))
    out = [z] * (len(p) + len(r) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(r):
            out[i + j] = _cadd(out[i + j], _cmul(a, b))
    return out


def _pscale(p, r):
    return [_cscale(a, r) for a in p]


def coefficients(M, return_parts=False):
    """g[j] for j = 0..M-1 as lists of real intervals (coefficients of q^0, q^1, ...)."""
    C = 2 * iv.pi
    rat = w_rational(M)
    # powers of iC: (iC)^p = i^p C^p
    Cp = [iv.mpf(1)]
    for _ in range(M + 1):
        Cp.append(Cp[-1] * C)

    def ic_pow(p, r):
        v = Cp[p] * r
        k = p % 4
        return [(v, iv.mpf(0)), (iv.mpf(0), v), (-v, iv.mpf(0)), (iv.mpf(0), -v)][k]

    W = []
    for b in range(M + 1):
        poly = []
        for j in range(b + 1):
            acc = (iv.mpf(0), iv.mpf(0))
            for p, r in rat[b][j].items():
                acc = _cadd(acc, ic_pow(p, _I(r)))
            poly.append(acc)
        W.append(poly)
    # J = log W, W[0] = 1: J_b = W_b - (1/b) sum_{m=1}^{b-1} m J_m W_{b-m}
    J = [[(iv.mpf(0), iv.mpf(0))]]
    for b in range(1, M + 1):
        acc = W[b]
        for m in range(1, b):
            acc = _padd(acc, _pscale(_pmul(J[m], W[b - m]), iv.mpf(-m) / b))
        J.append(acc)
    U0 = [[(c[0], iv.mpf(0)) for c in poly] for poly in J]
    V0 = [[c[1] for c in poly] for poly in J]
    # E = exp(-U0): E_0 = 1, E_b = -(1/b) sum_{m=1}^{b} m U0_m E_{b-m}
    E = [[(iv.mpf(1), iv.mpf(0))]]
    for b in range(1, M + 1):
        acc = [(iv.mpf(0), iv.mpf(0))]
        for m in range(1, b + 1):
            acc = _padd(acc, _pscale(_pmul(U0[m], E[b - m]), iv.mpf(-m) / b))
        E.append(acc)
    Er = [[c[0] for c in poly] for poly in E]
    # L_j = (1/C) sum_{m=0}^{j} E_m V0_{j+1-m}
    g = []
    for j in range(M):
        acc = [iv.mpf(0)]
        for m in range(j + 1):
            a, bb = Er[m], V0[j + 1 - m]
            prod = [iv.mpf(0)] * (len(a) + len(bb) - 1)
            for i1, x1 in enumerate(a):
                for i2, x2 in enumerate(bb):
                    prod[i1 + i2] += x1 * x2
            n = max(len(acc), len(prod))
            acc = [(acc[i] if i < len(acc) else 0) + (prod[i] if i < len(prod) else 0) for i in range(n)]
        g.append([c / C for c in acc])
    # trailing zero intervals are harmless; strip exact zeros at the top degree
    if return_parts:
        return g, W, J
    return g


def poly_eval(p, q):
    """Horner evaluation of a real interval polynomial at an interval q."""
    acc = iv.mpf(0)
    for c in reversed(p):
        acc = acc * q + c
    return acc


def poly_deriv(p):
    return [p[i] * i for i in range(1, len(p))] or [iv.mpf(0)]


def tail_value(x, M):
    """Bound for |sum_{j>=M} g_j(q) x^j|, 0 <= x < R, |q| <= R: 5 (x/R)^M/(1 - x/R)."""
    x = iv.mpf(x)
    rr = x / _I(R)
    return 5 * rr ** M / (1 - rr)


def tail_deriv(x, M, d, b, Q):
    """Bound for the (d, b)-th derivative (d in x, b in q) of the omitted terms j >= M,
    for 0 <= x <= X0 with X0 (M+1)/(M+1-d) < R... evaluated at the interval x (upper end used),
    |q| <= Q: sum_{j>=M} j!/(j-d)! x^(j-d) 5 b! R^-j/(R-Q)^b (geometric majorant)."""
    x = iv.mpf(x)
    Rr = _I(R)
    Qr = iv.mpf(Q)
    xm = iv.mpf(x.b)
    rr = xm / Rr
    first = 5 * iv.mpf(factorial(b)) / (Rr - Qr) ** b / Rr ** d * iv.mpf(factorial(M) // factorial(M - d)) * rr ** (M - d)
    ratio = rr * iv.mpf(M + 1) / iv.mpf(M + 1 - d)
    assert ratio.b < 1
    return first / (1 - ratio)
