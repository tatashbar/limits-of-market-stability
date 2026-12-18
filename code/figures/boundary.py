"""Figure 1: the two myopic constraints for three goods (left) and the time paths in the cycle economy (right).

Left: for speeds (1 + 2v, 1 - v, 1 - v) the guarantee of the three-good cycle, Theta(v)/sqrt(3(1 - v^2)) with
Theta(v) = pi/2 - arctan sqrt((1 - 4v^2)/3), and the two-good limit (the pair constraint) pi/(2(2 + v)),
both from Theorem 6.1 under (M). The optimum is where they meet, v = .29380, guarantee .6848 (Table 1).
Right: distance to the clearing vector divided by the initial distance, on a log scale, for the cycle economy
with equal speeds under (M), lags .9, 1 and 1.1 times the critical lag pi/(3 sqrt3), initial history constant
at (1/3 + .002, 1/3 - .001, 1/3 - .001). The ratio equals |y(t)| exactly, where y' = mu y(t - tau), y = 1 on
[-tau, 0], mu = e^{2 pi i/3} - 1, and y(t) = sum_k mu^k (t - (k - 1) tau)^k / k! over t - (k - 1) tau >= 0
(Section 10; computed at 40 digits at 1401 times t = .025 j); no stored data are used.
Checks (interval arithmetic, code/lib/intervals.py): the meeting point v is enclosed by a sign change and the
marked values v = .29380 and .6848 are correct roundings; the left curves start at .6046 and pi/4 at v = 0.
Black and grey lines with different dashes, no colour.

Run from the folder final:  python3 -I -B code/figures/boundary.py
Writes paper/boundary.pdf (the file included by the paper).
"""
import logging
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from intervals import I, PI, Report, atan, gt, iv, lt, s as istr  # noqa: E402

import mpmath as mp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.ERROR)   # silence font-subsetting notices
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "paper", "boundary.pdf")
R = Report()
iv.dps = 50
PI = iv.pi
mp.mp.dps = 40


def in_cell(x, text):
    dec = len(text.split('.')[1]) if '.' in text else 0
    half = Fr(5, 10**(dec + 1))
    p = Fr(text)
    return gt(x, I(p - half)) and lt(x, I(p + half))


# ---------------------------------------------------------------- left panel: formulas
def cycle_iv(v):
    return (PI / 2 - atan(iv.sqrt((1 - 4 * v**2) / 3))) / iv.sqrt(3 * (1 - v**2))


def pair_iv(v):
    return PI / (2 * (2 + v))


def cycle(v):
    return (mp.pi / 2 - mp.atan(mp.sqrt((1 - 4 * v**2) / 3))) / mp.sqrt(3 * (1 - v**2))


def pair(v):
    return mp.pi / (2 * (2 + v))


lo_, hi_ = mp.mpf(0), mp.mpf('0.43')
for _ in range(140):
    md = (lo_ + hi_) / 2
    if cycle(md) < pair(md):
        lo_ = md
    else:
        hi_ = md
vstar = (lo_ + hi_) / 2
vlo, vhi = I(vstar - mp.mpf('1e-30')), I(vstar + mp.mpf('1e-30'))
V = iv.mpf([vlo.a, vhi.b])
R.ok(lt(cycle_iv(vlo) - pair_iv(vlo), 0) and gt(cycle_iv(vhi) - pair_iv(vhi), 0)
     and in_cell(V, '.29380') and in_cell(pair_iv(V), '.6848'),
     'marked optimum: the curves meet at v = %s with value %s (marked .29380 and .6848; interval)'
     % (istr(V, 10), istr(pair_iv(V), 10)))
R.ok(in_cell(cycle_iv(I(0)), '.6046') and lt(abs(pair_iv(I(0)) - PI / 4), I('1e-45')),
     'left panel at v = 0: cycle %s (.6046), pair pi/4 (interval)' % istr(cycle_iv(I(0)), 8))

vs = [mp.mpf('0.43') * i / 450 for i in range(451)]
cyc_vals = [float(cycle(v)) for v in vs]
pair_vals = [float(pair(v)) for v in vs]

# ---------------------------------------------------------------- right panel: exact closed form
mu = mp.exp(2j * mp.pi / 3) - 1
tau_c = mp.pi / (3 * mp.sqrt(3))
ts = [mp.mpf(j) / 40 for j in range(1401)]


def y_abs(t, tau):
    tot, k, fact = mp.mpc(0), 0, mp.mpf(1)
    while t - (k - 1) * tau >= 0:
        tot += mu**k * (t - (k - 1) * tau)**k / fact
        k += 1
        fact *= k
    return abs(tot)


paths = {}
for fac in ('0.9', '1.0', '1.1'):
    tau = mp.mpf(fac) * tau_c
    paths[fac] = [float(y_abs(t, tau)) for t in ts]
R.ok(round(paths['0.9'][-1], 5) == 0.02173 and round(paths['1.0'][-1], 5) == 0.69062 and round(paths['1.1'][-1], 5) == 10.06932,
     'right panel end values %.5f, %.5f, %.5f (Section 10 prints .02173, .69062, 10.06932; enclosed by intervals in '
     'code/time_domain/time_domain_checks.py)' % (paths['0.9'][-1], paths['1.0'][-1], paths['1.1'][-1]))

# ---------------------------------------------------------------- drawing
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})
fig, (axl, axr) = plt.subplots(1, 2, figsize=(6.4, 2.7))
xs = [float(v) for v in vs]
lower = [min(a, b) for a, b in zip(cyc_vals, pair_vals)]
axl.fill_between(xs, 0.55, lower, color="0.93", lw=0)
axl.plot(xs, cyc_vals, color="black", lw=1.4, ls="-", label="Three-good cycle")
axl.plot(xs, pair_vals, color="0.45", lw=1.4, ls=(0, (5, 3)), label="Two-good limit")
vf, of = float(vstar), float(pair(vstar))
axl.plot([vf, vf], [0.55, of], color="0.5", lw=0.8, ls=":")
axl.plot([vf], [of], marker="o", ms=4, color="black")
axl.annotate("Optimum 0.6848", (vf, of), xytext=(0.19, 0.578), textcoords="data", ha="center", fontsize=8,
             arrowprops=dict(arrowstyle="-", color="black", lw=0.7))
axl.set_xlim(0, 0.43)
axl.set_ylim(0.55, 0.85)
axl.set_xlabel("Speed dispersion $v$")
axl.set_ylabel("Critical delay")
axl.set_title("(a) Two constraints on the designer", fontsize=9, loc="left")
axl.legend(loc="upper center", frameon=False, fontsize=8)
tf = [float(t) for t in ts]
axr.semilogy(tf, paths['0.9'], color="black", lw=1.2, ls="-", label=r"$0.9\times$ critical lag")
axr.semilogy(tf, paths['1.0'], color="0.35", lw=1.2, ls=(0, (5, 3)), label=r"$1.0\times$ critical lag")
axr.semilogy(tf, paths['1.1'], color="0.45", lw=1.2, ls=(0, (1.5, 1.5)), label=r"$1.1\times$ critical lag")
axr.set_xlim(0, 35)
axr.set_ylim(0.008, 20)
axr.set_xticks([0, 5, 10, 15, 20, 25, 30, 35])
axr.set_xlabel("Time")
axr.set_ylabel("Distance / initial distance")
axr.set_title("(b) Cycle economy, equal speeds", fontsize=9, loc="left")
axr.legend(loc="lower left", frameon=False, fontsize=8)
for ax in (axl, axr):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, metadata={"CreationDate": None, "Creator": None, "Producer": None})
print("wrote paper/boundary.pdf")
R.finish()
