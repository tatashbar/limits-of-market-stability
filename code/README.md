# Programs

Each program runs from the repository root with `python3 -I -B code/<folder>/<name>.py`, prints what it checks and ends with `RESULT: PASS`. Its saved output is `code/outputs/<name>.txt`. Section, statement, equation and figure numbers are those of the paper. Packages: see `requirements.txt` (mpmath for outward-rounded interval arithmetic and high-precision floating point, sympy for exact algebra and symbolic identities, numpy and scipy for floating-point eigenvalues and tests, matplotlib for the figure); everything else is the Python 3 standard library. Random instances use fixed seeds. Run times were measured on a laptop. `bash replay.sh` runs all of them (about 27 minutes, one after the other).

**The programs in `appendix_a`, `appendix_b` and `appendix_c` are part of the proof of Theorem 7.1.** Its proof reduces the theorem to finitely many inequalities over whole parameter intervals, and these programs verify each of them, and enclose every constant that is defined as the root of an equation, in exact rational or integer arithmetic or in outward-rounded interval arithmetic: mpmath's interval context `iv` computes the lower end of every operation (also sin, cos, exp, log, sqrt and arctan) rounded down and the upper end rounded up, so each computed interval contains the true value; decimal and rational inputs are entered as intervals that contain them. A floating-point computation only proposes centres, cells or angles; acceptance is decided exactly or by intervals. Lines labelled "test" are floating-point checks on examples and are not part of any proof. The programs of the other folders recompute the numbers of the paper (exactly, by intervals, or at 40 digits, as each line says) and test the theorems on examples; their proofs are in the paper.

The shared modules are in `lib`: `intervals.py` (interval helpers and the report lines), `cycle_series.py` (the Taylor coefficients of the cycle-margin interpolation L(x, q) of Lemma C.1, with outward rounding, and the bounds of the omitted terms) and `split_constants.py` (the certified enclosures of the constant c of Theorem A.1 and of H_k, t_k, u_k, a_k, R_k of Theorem B.1, recomputed and verified at every call).

## figures

The figure of the paper; the script checks the values it marks before it writes the PDF file into `paper/`.

- `figures/boundary.py`: draws Figure 1 into `paper/boundary.pdf`: (a) the two myopic constraints for speeds (1 + 2v, 1 - v, 1 - v), the three-good cycle and the two-good limit, with the optimum .6848 at v = .29380 (both enclosed by intervals), (b) the distance to the steady state divided by the initial distance in the three-good cycle economy at equal speeds, lags .9, 1 and 1.1 times the critical lag, from the exact closed-form solution at 40 digits. Byte-reproducible. Needs matplotlib. About 30 seconds.

## model

The model, the fixed lag and the mean age (Sections 2 to 4).

- `model/fixed_lag.py`: Sections 2.1 to 2.3 and Theorem 3.1: the scalar crossing, the orders (1), Walras' law and the derivatives, the forward rule (2), the velocity (3), the crossing directions of both rules (symbolic); the spectrum of D(I - A), the threshold roots and the strict comparison of Theorem 3.1 on random modes (floating point). About a minute.
- `model/mean_age.py`: Theorem 4.1 and the remark after it: the decimal constants by intervals (B/A < 1/6 < tan(pi/16), B_{3pi/4} < 0, also with the printed bounds for pi and sqrt 3); the support inequality (7), the chord law, the sign test (9) and the mean-age radius against brute-force modal minimization (floating point). About a minute.

## three_goods

Three goods (Sections 1, 5 and 6).

- `three_goods/three_goods.py`: Theorem 5.1 (every decimal inequality of Steps 1 to 4 in exact rational arithmetic), Theorem 6.1 and Table 1 (the optimal dispersion enclosed by a sign change, all 20 entries and the two enclosures under the table shown to round to the printed digits), the numbers of Section 1 (.60, .61, 1.66334...), Sections 6.1 and 6.2 (symbolic); a stress test of 24,000 capped economy-rule pairs and random speed vectors (floating point). About 40 seconds.

## all_goods

Every number of goods (Section 7 and Corollary 7.2).

- `all_goods/optimal_allocation.py`: Theorem 7.1 for n = 2 and the witness family behind the rows 3 to 89: c enclosed by intervals; H_k, a_k, R_k for k = 2..15 as minima over the cycle family at 40 digits (H_10 smallest); the split witness at ratio 2.007 below every full-spending cycle for n = 10, 11; a grid over the witness family for n = 3..12 (floating point). About a minute.
- `all_goods/long_cycles.py`: Theorem 7.1 from 90 goods and Corollary 7.2: the binding lengths for every n = 90..215 (n - 16, n - 15 / n - 15, n - 14 / n - 14, n - 13), the split design against the near-symmetric design at n = 88..91, and the expansion of Corollary 7.2 at n = 400..6400 with all cycle lengths at 40 digits (double precision is not enough there: adjacent lags differ by about 1.7/n^4); 16 A_0^2 = pi^4/9 exactly. About 2 minutes.
- `all_goods/section71_table.py`: the table of Section 7.1, all 40 entries, by outward-rounded intervals from the certified constants (rows 3 to 89) and from enclosed ties of the cycle envelope (rows 90 and 203), each shown to round to the printed digits; also .475%, .500107, 2.011 and 1.048. About 5 seconds.

## global

Global convergence, independent reporting laws, misrouting and the counterexamples (Section 8).

- `global/global_paths.py`: Section 8.1 (the forward generator and the escape example, exact), Theorem 8.1 (tests), Section 8.3, the spillover counterexample of Section 8.4 (.9563 < a beta/omega < .9564 < .9592 < H_1 < .9593 by intervals) and the spectral data, inequalities and power sums of the existence example of Section 8.5. About a minute.

## forward

Forward pricing at equal speeds (Section 9).

- `forward/equal_speeds.py`: Theorem 9.1 and Sections 9.1, 9.2: delta_c, the curvature numerator and the two forms of G (symbolic), the completion table of Section 9 (both rows by intervals and by the printed rational recipe); convexity, the hull, the seven-good example and brute force over hull and mixed modes (floating point). About a minute.
- `forward/mixed_modes.py`: Lemma 9.2: every constant by intervals, the polynomial bounds exactly (rational Bernstein coefficients .0170 and .00728 > .007), the identities and the sign of P'' (symbolic); the criterion against a one-sided derivative of the chord mean and a 399 x 399 grid (floating point). About 40 seconds.

## time_domain

Time-domain checks and numerical spectra (Section 10).

- `time_domain/time_domain_checks.py`: the ratios .02173, .69062, 10.06932 of the three-good cycle economy from the exact closed-form solution and the positivity of all prices on [0, 35] (intervals), the thresholds .604600, .654580, 1.663345, 1.731346 (intervals), the contour counts and the spillover root counts (floating point). About a minute.

## lib

Shared modules (described above); `split_constants.py` also runs on its own and prints the certified enclosures.

- `lib/intervals.py`: outward-rounded interval helpers (mpmath `iv`), the PASS lines and the final RESULT line.
- `lib/cycle_series.py`: the Taylor coefficients g_j(q) of L(x, q) (Lemma C.1) from the Lagrange-inversion formula, exact rationals times outward-rounded powers of 2 pi, and the Cauchy bounds of the omitted terms.
- `lib/split_constants.py`: the certified enclosures of c (Theorem A.1) and of H_k, t_k, u_k, a_k, R_k, k = 9, 10 (Theorem B.1, by the tangency conditions and the sign change of Z), and R*_89 = (88 + R_10) H_10/89 < .50016925. About 5 seconds.

## appendix_a

Appendix A: one fast market (Theorem A.1) and dimensions four through nine (Proposition A.2). Part of the proof of Theorem 7.1.

- `appendix_a/thmA1_spiral.py`: Theorem A.1: the brackets for c and theta_*, every small-angle bound and the cells S(l)^K cos^2 r > 1, the large-angle bounds F_1' > 0, F_2' < 0, F_2 < 2/5 and the tail on 438 cells, the endpoint identities, all by intervals or exactly; tests: layered witnesses, 30,000 random economies, 120 local minimizations. About a minute.
- `appendix_a/propA2_boxes.py`: Proposition A.2: the constants H/D < r_0 < 2.249 and C/D < H_0, the near-candidate bounds on interval boxes covering u <= .01, and the finite rational cover for n = 4..9 with the exact integer Rouche disk test (counts printed next to those of the paper). About 20 seconds.

## appendix_b

Appendix B: a market retaining some of its own wealth (Theorem B.1) and dimensions ten through eighty-nine (Theorem B.2). Part of the proof of Theorem 7.1.

- `appendix_b/thmB1_constants.py`: Theorem B.1: the certified enclosures of H_k, t_k, u_k, a_k, R_k against the printed table, error bounds and centres; the tail bounds (.044, .63, Bernoulli for j >= 25, 1.29, 3.25, .212) over the whole range of h; tests with home-share witnesses and random economies. About 5 seconds.
- `appendix_b/thmB1_inequality1.py`: Theorem B.1, first inequality: G_j < 1 for 3 <= j <= 24 on whole angle intervals ([.314, pi/2) for k = 9, [.1, pi/2) for k = 10) except G_k at t_k, with h in the certified box, by interval values, mean-value forms and concavity. About 2 minutes.
- `appendix_b/thmB1_inequality2.py`: Theorem B.1, second inequality: Z > 0 off [1.10, 1.47]; where Z <= 0 is possible, L(S_1), the tail bound and L(S_2) exceed -1/R_k (equality only at u_k), by intervals. About 5 seconds.
- `appendix_b/thmB1_gap.py`: Theorem B.1 at ratio 2.007: every root of every full-spending cycle through the fast market for n = 10, 11 enclosed by integer Rouche disks; the smallest lag exceeds H_k by 1.773e-7 (n = 10) and 6.027e-8 (n = 11); longer cycles in floating point. About 5 seconds.
- `appendix_b/thmB2_corner.py`: Theorem B.2: the induction cutoffs .98958 and .99980, the corner bounds (17) on interval boxes covering the corner, the root-continuation constants and the inputs of the covers, by intervals. About 20 seconds.
- `appendix_b/thmB2_cover.py`: Theorem B.2: the finite covers for n = 10 and 11 that reduce the problem to the corner (17), exact integer Rouche disk tests (counts printed next to those of the paper). About a minute.
- `appendix_b/thmB2_scores.py`: Theorem B.2 for n = 12..89: the certificate for .855 <= b <= 1.003 and the seven rows of the score criterion (18), (19), in exact rational arithmetic (minimum slack of each row printed). About 5 seconds.

## appendix_c

Appendix C: the cycle envelope, the reduction to long cycles, ninety goods and every larger market. Part of the proof of Theorem 7.1.

- `appendix_c/lemC1_shape.py`: Lemma C.1: the constants of the analytic part, the Taylor coefficients of L(x, q), the bounds (20) on the whole rectangle (adaptive interval cover plus the Cauchy remainder), the printed lags at q = 1/21 and at n = 90, a = .04844196, the minimizing length 72, and the formula for F''(a). About 10 seconds.
- `appendix_c/lemC2_C4_constants.py`: Lemmas C.2 to C.4: every decimal constant of the proofs over the whole range of its variable (intervals or exact polynomial inequalities), the identities (25) (symbolic); tests: Schur-convexity on 120 speed vectors, Lemma C.3 on random instances, Lemma C.4 against 60 split-return matrices. About 5 minutes.
- `appendix_c/propC5_bridge.py`: Proposition C.5: the inputs of the base case n = 90 (R*_89 < .50016925, B_90 > .50012119, the endpoint .05, 90/90.78), the monotonicity facts, and the certificate of 206 cells, generated by the program and verified cell by cell in exact rational arithmetic; the cells are written to `outputs/bridge_cells.csv`. About 20 seconds.
- `appendix_c/propC6_ties.py`: Proposition C.6 for 72 <= k <= 299: every tie q_k, C_k and B_k enclosed; each B_k inside its band of (33) (hulls printed); B_90 > 16 and B_187 > 15; the table rows n = 90 and 203. About 20 seconds.
- `appendix_c/propC6_long.py`: Proposition C.6 for every k >= 300: one enclosure of B_k for all such k (the single-box certificate of the text and a finer union of boxes), inside (14, 15); the crossing index (32) for every n >= 90. About 10 seconds.

## appendix_d

Appendix D: correcting own quotes.

- `appendix_d/own_quotes.py`: Propositions D.1, D.3, Theorems D.2, D.4, D.5, Section D.4: the table "How much correction is enough?" (finite entries by intervals, infinite entries exactly), the four delays .792605, .792302, .611708, .611864 (intervals), the reversal coefficients (intervals); tests of (35), D.2, D.3, D.4 (2400 positive matrices) and D.5 (simulation). About a minute.

## appendix_e

Appendix E: forward allocation for many goods (Theorem E.1). Numerical evidence; Theorem E.1 is asymptotic.

- `appendix_e/forward_expansion.py`: the coefficients of Appendix E (symbolic), 1.19 < delta_c < 1.20, the final sign (15/2)s*^2 - 2s*; 70-digit crossings at several discounts and sizes, and the n = 10^6 check of Section 10.1. About 10 seconds.
- `appendix_e/crossing_index.py`: the best crossing index for 8 discounts and sizes up to 10^5 at 50 digits, with a check that each crossing lies on the lower envelope of the cycles of the design; the residual of (38). About 2 minutes.
- `appendix_e/index_switch.py`: where the best index changes to the index of Theorem E.1: n = 9274/9275 (delta = 1.5), 5098/5099 (delta = 3), 57791/57792 (4s* = 1), by bisection at 50 digits. About 20 seconds.
