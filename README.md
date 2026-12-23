# The Limits of Market Stability: General Equilibrium and Optimal Price Adjustment under Information Delays

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

The Limits of Economic Policy — Research Series, Paper VI. The series has eleven papers, all work in progress; for the most recent version of each, check its GitHub repository:

- Paper I: [The Limits of Economic Reform: Political Implementability, Private Information, and Credible Compensation](https://github.com/tatashbar/limits-of-economic-reform), DOI 10.5281/zenodo.25374272
- Paper II: [The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, Learning, and Welfare](https://github.com/tatashbar/limits-of-rational-expectations), DOI 10.5281/zenodo.25374124
- Paper III: [The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation](https://github.com/tatashbar/limits-of-policy-counterfactuals), DOI 10.5281/zenodo.25372833
- Paper IV: [The Limits of Economic Aggregation: Heterogeneous Agents, Policy Switching, and Sharp Approximation Bounds](https://github.com/tatashbar/limits-of-economic-aggregation), DOI 10.5281/zenodo.25400047
- Paper V: [The Predictive Limits of Nash Equilibrium: Learning, Information, and Equilibrium Selection](https://github.com/tatashbar/predictive-limits-of-nash-equilibrium), DOI 10.5281/zenodo.25400049
- Paper VI (this repository): [The Limits of Market Stability: General Equilibrium and Optimal Price Adjustment under Information Delays](https://github.com/tatashbar/limits-of-market-stability), DOI 10.5281/zenodo.25400051
- Paper VII: [The Limits of Mechanism Design: Communication Constraints, Payment Caps, and Welfare in Multi-Item Auctions](https://github.com/tatashbar/limits-of-mechanism-design), DOI 10.5281/zenodo.25400054
- Paper VIII: [The Limits of AI and the Value of Human Judgment in Economic Policy](https://github.com/tatashbar/limits-of-ai-and-the-value-of-human-judgment), DOI 10.5281/zenodo.25435012
- Paper IX: [The Unobservable Foundations and Limits of Macroeconomic Policy: Joint Identification of Natural Interest Rates, Potential Output, Fiscal Capacity, and Optimal Stabilization](https://github.com/tatashbar/unobservable-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574584
- Paper X: [The Distributional Foundations and Limits of Macroeconomic Policy: Household Heterogeneity, Wealth–Earnings Dependence, and Optimal Monetary and Fiscal Policy](https://github.com/tatashbar/distributional-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574816
- Paper XI: [The Limits of Monetary Diagnosis: When the Gaps Are Unknown but the Policy Is Clear. Natural Interest Rates, Potential Output, and Fiscal Capacity under Debt-Service Feedback](https://github.com/tatashbar/limits-of-monetary-diagnosis), DOI 10.5281/zenodo.25577768

Tohid Atashbar. Version 1.2, 23 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25400051 (all versions). Version 1.2: https://doi.org/10.5281/zenodo.25579987

## What this is

A paper (`paper/limits_of_market_stability.pdf`, with its LaTeX source `paper/limits_of_market_stability.tex`, one file with the reference list inside, and its figure `paper/boundary.pdf`), twenty-nine programs that check the numbers of the paper, carry out the computer-assisted parts of its proofs and test its theorems on examples (in `code/`, with three shared modules in `code/lib/`), and their saved outputs (`code/outputs/`, including the table of cells `code/outputs/bridge_cells.csv` that one program writes).

## Changes in version 1.2

The series footnote and the series paragraph list Papers IX, X and XI.

Version 1.1 remains available under the DOI https://doi.org/10.5281/zenodo.25435503.

## Changes in version 1.1

Paper VIII of the series is named in the first-page footnote and in the paragraph on the series, and the abstract now counts eight papers; the paragraph on the series also gives the DOIs of Papers IV to VIII. No result changed.

Version 1.0 remains available under the DOI https://doi.org/10.5281/zenodo.25400052.

## The question

Sellers set prices from reports of their own orders, and the reports arrive late. A fixed budget of adjustment speed must be divided among markets before the network of who spends on what is known. The paper studies local price adjustment in Cobb-Douglas exchange economies with a unique clearing price vector, with order reports whose age follows a known law (a fixed lag, a cap on report ages, or a bound on the mean age), under myopic pricing (prices respond to reported orders) or forward pricing (quote setters track the market quote under a quadratic mandate with a discount rate). It asks for which delays prices return to the clearing vector after a small shock, and how large that delay can be made, uniformly over all spending networks, by the choice of speeds.

## Results and their status

Statement numbers are those of the paper: theorems, propositions, lemmas and corollaries are numbered within sections and appendices (Theorem 3.1, Lemma 9.2, Proposition C.6).

1. **Theorems 3.1 and 4.1 (a fixed economy).** For a fixed economy and either rule, the exact radius for a fixed lag or a cap on report ages is the smallest of explicit modal values; for forward pricing, below the radius the initial price velocities are selected uniquely and depend linearly on the price history. The radius for a bound on the mean age is the same under myopic pricing in every dimension, and under forward pricing whenever every mode has angle at least pi/3, which holds in three goods. *Proved. Under myopic pricing the fixed-lag test for a known network is known (Yela, Obando and Pantoja 2017; Trindade, Cunha and Batista 2023; Hayes 1950 in the scalar case), and so is the real-mode case of the mean-age statement (Krisztin 1990; Bernard and Crauste 2015). The constants are checked by interval arithmetic and the statements tested in floating point.*
2. **Theorems 5.1 and 6.1 (three goods).** With optional caps on the share of wealth spent outside the home market, the exact worst-case radius over all spending networks for given speeds is the smaller of two explicit bounds, from a directed three-cycle and from trade concentrated on the fastest pair. Under both rules the optimal speeds are (1 + 2v, 1 - v, 1 - v) with v given by one equation; under myopic pricing they raise the safe lag by about 13.3 percent over equal speeds. *Proved; every decimal inequality of the proof is checked in exact rational arithmetic and Table 1 by interval arithmetic.*
3. **Theorem 7.1 and Corollary 7.2 (myopic pricing, every number of goods).** For every n >= 3 the optimal speeds, unique up to labels, make one market faster and all others equal. The fast-to-slow ratio is about 2.248 for three to nine goods, 2.010 at ten, 2.011 from eleven to 89, and about 1.048 at 90, where two long cycles start to bind; from 203 goods on, the binding cycles omit thirteen and fourteen goods. The guaranteed lag exceeds the equal-speed value pi/(2n sin(pi/n)) by pi^4/(9n^3) time units asymptotically. The radius is a supremum over irreducible spending networks chosen after the speeds. *Proved for n = 2 by hand and for n = 3 also through Theorem 6.1; computer-assisted for n >= 4: Theorems A.1, B.1, B.2, Proposition A.2, Lemma C.1 (which Lemma C.4 uses) and Propositions C.5, C.6 reduce the proof to finitely many inequalities, which the programs in `code/appendix_a`, `code/appendix_b` and `code/appendix_c` verify in exact rational or integer arithmetic or in outward-rounded interval arithmetic. Corollary 7.2 rests on Theorem 7.1 and Lemma C.1.*
4. **Theorem B.1 (permutations are not enough).** From ten goods on, at the speed ratio 2.007 the worst economy splits a household's spending, so that checking only permutation economies misstates the worst case; the gap is exact but about 1e-7 in slow time units. *Computer-assisted; the gap is enclosed for ten and eleven goods; for more goods it is proved positive and at most the eleven-goods value, and its value is computed in double precision only.*
5. **Theorem 8.1 (market-specific age laws).** Under myopic pricing at unit speeds, if each market has its own law of report ages, the sharp radius in the largest mean age is pi/(2n sin(pi/n)) in every dimension, attained by a common lag on a directed n-cycle. *Proved; tested in floating point.*
6. **Section 8 (global paths and failures).** With current reports myopic prices converge from every positive initial price vector; with any positive lag, convergence from all positive histories fails even below the local threshold. Under forward pricing the mean-age comparison can fail: an example in three goods in which sellers also use a neighbor's report (checked by interval arithmetic), and an existence proof in the unmodified model in an unspecified dimension of at least 20, which rests on the theorem of Boyle and Handelman (1991). *Proved.*
7. **Theorem 9.1, Lemma 9.2 and Theorem E.1 (forward pricing).** At unit speeds the sharp mean-age radius for every n is a minimum over finitely many cycle angles; above the critical discount (about 1.1921) the longest cycle binds, below it a higher harmonic can bind. For each fixed discount at or above the critical value and all sufficiently large n, the optimal unequal speeds again make one market faster. *Proved; Theorem E.1 is asymptotic, with a threshold for n that depends on the discount and is not computed. Computations for designs with one fast market show that the stated pattern can set in late (from n = 9275 at discount 1.5, from n = 57,792 at the discount with 4s* = 1); these are numerical evidence only.*
8. **Appendix D (rules that use own quotes).** Propositions D.1, D.3 and Theorems D.2, D.4, D.5 characterize the rules that use only sales reports and the seller's own past quotes, give the optimal current correction, and give a class with global convergence for arbitrarily long delays. *Proved; the first step of Theorem D.2 is a known exact interval (Nishiguchi 2022).*

The last section of the paper names every numbered statement with its status and its programs, and the claims that are only computed.

## What is known and is used as such

The fixed-delay test for a known network under myopic adjustment (Yela, Obando and Pantoja 2017; Trindade, Cunha and Batista 2023; Olfati-Saber and Murray 2004; Nishiguchi 2022; Hayes 1950); the point delay as the least stable law at a given mean for a real coefficient (Krisztin 1990; Bernard and Crauste 2015); the angle bound for generators of order n (Dmitriev and Dynkin 1946), which the paper proves in a stronger form; the three-good prescribed-diagonal criterion for stochastic matrices (Perfect 1955; Soto, Salas and Manzaneda 2010); the spectral theorem of Boyle and Handelman (1991). Section 11 of the paper gives all comparisons, including Werning and Lorenzoni (2026), who derive forward-looking price dynamics without reporting delays.

## Limits

All results are local (small shocks, linearized dynamics) except Section 8.1 and Theorem D.5. The economies are Cobb-Douglas exchange economies, and forward pricing is a quadratic tracking game, not profit maximization. All markets share one law of report ages except in Theorem 8.1. The worst case is a supremum that strictly positive spending networks approach but do not attain. The design results use the normalization that speeds sum to the number of goods; another normalization changes the ranking of the two rules. Beyond ninety goods the gain of the optimal allocation is very small (0.004 percent of the lag at ninety goods). Theorem E.1 gives no threshold, and unequal forward speeds for a given finite number of goods above three are not solved.

## How to check

From the repository root, with Python 3 and the packages of `requirements.txt` (mpmath, sympy, numpy, scipy, matplotlib):

    python3 -I -B code/appendix_b/thmB1_inequality2.py

Each program prints what it checks and ends with `RESULT: PASS`; `bash replay.sh` runs all twenty-nine and the self-test of `code/lib/split_constants.py` (about twenty-seven minutes in all) and `code/README.md` describes each one and its run time. The saved outputs are in `code/outputs/`. `bash build.sh` typesets the paper in a new folder. `MANIFEST.sha256` lists the SHA-256 of every file (text files read with LF line ends).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs and the first version of the text were obtained with Astra; separate checks, made with Claude Fable 5.2, went through the proofs, recomputed the printed numbers with programs of their own, carried out every computer-assisted certificate of Appendices A to C again with programs written from the text, in exact rational or outward-rounded interval arithmetic, and compared the cited results with their sources, and led to corrections (the hypothesis of unit speeds was added to Theorem 9.1, the asymptotic gain of the optimal allocation was stated in time units and as a relative gain, the constants of Theorem B.1 were defined in its statement by the tangency conditions that the certificate verifies and its lower bound was stated for every ratio up to R_k, a missing bound on the slow rates was added to the root continuation in the proof of Theorem B.2, the condition on the modes was put into the statement of Theorem 4.1 and the necessity of its sign test was argued in full, steps were added to the proofs of Theorems 5.1 and A.1 and of Lemmas C.1 and C.2, the proof of Theorem E.1 was written out step by step and a remark that its index can be reached late was added, Proposition C.6 now says which part of its proof is computed, the counts of the certificate of Theorem B.1 and the table of cells of Proposition C.5 were replaced by those of the programs of the repository, descriptions of computations that these programs do not repeat were removed or replaced, the claims of the abstract and of the introduction were brought to the strength of the theorems, symbols with two meanings were renamed, and credits to earlier work were added, among them that the myopic fixed-lag test of Theorem 3.1 and the real-mode case of Theorem 4.1 are known). The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the paper.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text, figure and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *The Limits of Market Stability: General Equilibrium and Optimal Price Adjustment under Information Delays.* Version 1.2, 23 December 2026. https://doi.org/10.5281/zenodo.25400051 (all versions); https://github.com/tatashbar/limits-of-market-stability. See `CITATION.cff`.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
