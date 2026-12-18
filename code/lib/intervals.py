"""Shared helpers for the programs: outward-rounded interval arithmetic and the report lines.

Interval arithmetic is the interval context `iv` of mpmath (version 1.3). Every interval is a pair of
binary floating-point endpoints; each operation (+, -, *, /, integer powers, sqrt, exp, log, sin, cos,
tan) computes the lower endpoint rounded towards minus infinity and the upper endpoint rounded towards
plus infinity at the working precision `iv.prec` bits, so the true value of every expression lies in
the computed interval. The arctangent below is mpmath's interval arctangent (`libmpi.mpi_atan`, also
rounded outwards); the arcsine is derived from it. Decimal and rational inputs are entered as intervals
that contain them (`I`), never as rounded floats. A program that uses these helpers proves an
inequality only when the whole interval lies on the required side (`lt`, `gt`).

Usage: programs add the folder `code/lib` to `sys.path` (they are run with `python3 -I -B`, which does
not add the script folder) and import this module.
"""
import sys
from fractions import Fraction

from mpmath import iv, mpf
from mpmath.libmp import libmpi

iv.dps = 50


def set_digits(d):
    """Working precision of the interval context, in decimal digits."""
    iv.dps = d


def I(a, b=None):
    """Interval containing a (or the hull of a and b). a, b: int, str (decimal), Fraction, mpf or interval."""
    lo = _conv(a)
    if b is None:
        return lo
    hi = _conv(b)
    return iv.mpf([lo.a, hi.b])


def _conv(a):
    if isinstance(a, Fraction):
        return iv.mpf(a.numerator) / iv.mpf(a.denominator)
    if isinstance(a, str):
        if '/' in a:
            return _conv(Fraction(a))
        return iv.mpf(a)  # mpmath encloses a decimal string by outward rounding
    return iv.mpf(a)


def hull(*xs):
    """Smallest interval containing all the given intervals."""
    lo = min(mpf(x.a) for x in xs)
    hi = max(mpf(x.b) for x in xs)
    return iv.mpf([lo, hi])


def atan(x):
    """Outward-rounded arctangent of an interval."""
    x = iv.mpf(x)
    return iv.make_mpf(libmpi.mpi_atan(x._mpi_, iv.prec))


def asin(x):
    """Arcsine of an interval inside (-1, 1), as atan(x / sqrt(1 - x^2))."""
    x = iv.mpf(x)
    return atan(x / iv.sqrt(1 - x * x))


def lt(x, y):
    """Proves x < y for all values in the intervals."""
    return iv.mpf(x).b < iv.mpf(y).a


def gt(x, y):
    return lt(y, x)


def le(x, y):
    return iv.mpf(x).b <= iv.mpf(y).a


def lo(x):
    """Lower endpoint, exactly (as an mpf at the interval precision)."""
    from mpmath import mp
    with mp.workprec(max(mp.prec, iv.prec)):
        return +mpf(iv.mpf(x).a)


def hi(x):
    """Upper endpoint, exactly (as an mpf at the interval precision)."""
    from mpmath import mp
    with mp.workprec(max(mp.prec, iv.prec)):
        return +mpf(iv.mpf(x).b)


def mid(x):
    """Approximate midpoint (used only to propose subdivisions)."""
    x = iv.mpf(x)
    return (lo(x) + hi(x)) / 2


def width(x):
    x = iv.mpf(x)
    return hi(x) - lo(x)


def s(x, n=12):
    """Short decimal text of an interval: [lo, hi]."""
    from mpmath import mp, nstr
    x = iv.mpf(x)
    with mp.workdps(max(mp.dps, iv.dps, n + 5)):
        return '[%s, %s]' % (nstr(mpf(x.a), n), nstr(mpf(x.b), n))


PI = iv.pi


class Report:
    """PASS/FAIL lines and the final RESULT line."""

    def __init__(self):
        self.failed = []

    def ok(self, cond, msg):
        print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
        if not cond:
            self.failed.append(msg)
        return cond

    def note(self, msg):
        print('     ' + msg, flush=True)

    def finish(self):
        if self.failed:
            print('%d check(s) failed' % len(self.failed))
            print('RESULT: FAIL')
            sys.exit(1)
        print('RESULT: PASS')
        sys.exit(0)
