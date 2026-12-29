# From the top harmonic to the output layer

## A scalar result with a free constant

Write $q=1+t^2$, $f_j=P_j/q^d$ with $\deg P_j<2d$. Use $t=-\cot(\phi/2)$ and define

$$C_j=(-1)^d P_j(-i)/2^{2d-1},\quad r_j=|C_j|,\quad H_j(\phi)=\Re(C_j e^{id\phi}).$$

The proof in [phase/PHASE.md](phase/PHASE.md) identifies $f_j$ with a degree-$d$ trigonometric polynomial vanishing at zero. Its top harmonic is $H_j$. Permitting a constant in addition to a strictly proper response with denominator $q^{d-1}$ yields the full real trigonometric space of degree at most $d-1$.

**Proposition.** With a free constant the exact uniform error on the real line after removing one factor is $r_j$. In fact subtracting $H_j$ gives an admissible approximant. A strict improvement would require the difference of two degree-$(d-1)$ approximants to alternate signs at the $2d$ cyclic extrema of $H_j$. This forces at least $2d$ zeros, impossible for a nonzero trigonometric polynomial of degree at most $d-1$. The zero-amplitude case is immediate. Taking the closure of the real line in the phase variable does not change the supremum.

Since $e^{i\phi}=(t-i)/(t+i)$, the reduced expression is explicit. Set
$$N_j(t)=\Re\{ C_j(t-i)^{2d}\},\qquad
\gamma_j=-\Re C_j,\qquad
U_j=\frac{P_j-N_j-\gamma_j q^d}{q}.$$
Then $f_j-H_j=\gamma_j+U_j/q^{d-1}$. The numerator in the division vanishes at both $i$ and $-i$ and its degree is below $2d$, giving a polynomial of degree below $2d-2$. For the supplied $d=4$ sources all arithmetic here is dyadic. The exact rationals for all 1,472 numerators and constants are in [results/bias.csv](results/bias.csv). The r column is a rounded rendering of an 80-bit lower endpoint. The indicator uses an exact enclosure. In the particular case of a frozen output at infinity, the extra constant is forbidden and the phase-dependent Chebyshev formula applies instead.

## Exact minimax cost of a block

Consider fixed output weights $V$ and bias $b$. Choose a set $S$ of responses to reduce. All other responses stay unchanged. We may adjust the vector output bias but do not change the weights. For each $j\in S$ use $U_j/q^{d-1}$ and update the output bias to

$$b'_k=b_k+\sum_{j\in S}V_{jk}\gamma_j.$$

**Theorem.** If the hidden coordinates range independently over the entire real line, the minimum uniform output error in the maximum norm is
$$
\min_{\{g_j\},b'}\sup_{t\in\mathbb R^m}\left\|(b-b')+\sum_{j\in S}V_{j,:}(f_j(t_j)-g_j(t_j))\right\|_\infty
=\max_k\sum_{j\in S}|V_{jk}|r_j .
$$
Here each $g_j$ is strictly proper with the reduced denominator. The update above attains the value. For the lower bound let $e_j=f_j-g_j$. Its half-range is at least $r_j$ by the scalar proposition, since its midpoint is the best constant in uniform norm. Half-ranges of sums of functions of independent variables add, with each scaled by the absolute weight. Indeed each variable can approach its appropriate supremum or infimum simultaneously. A constant vector cannot shrink the range of any output coordinate. Taking the largest coordinate proves optimality. For the proposed solution each remaining error is precisely the centered top harmonic, giving the matching upper bound by the triangle inequality.

For hidden inputs tied to a common image this argument still gives a **sufficient upper bound**. The matching lower bound is for the larger independent-coordinate domain only. The same proof applies to all pairwise logit differences by using the columns $V_{:,k}-V_{:,l}$. In particular a top-two margin strictly greater than twice a uniform logit bound is sufficient to keep the predicted class at that input. This margin observation makes no assumption about the true label.

## Shared inputs on a restricted domain

The independent-coordinate optimum above provides a reference for a different problem. Fix the original dense bank. For each of the 1,797 normalized Digits images let all units share one displacement in the closed Euclidean ball of radius $1/16$, without clipping. A single subset and a single bias update must work on the union of these balls. In a separated control each argument varies independently in its scalar interval at each center.

For each changed response let $H_j$ be its residual harmonic after bias adjustment. At a center, enclose $H_j(t_j+u)-D_j u$ in an interval $I_j$ for $|u|\leq\epsilon\|a_j\|_2$. For output $k$ and chosen set $S$, combine the intervals $\sum_{j\in S}V_{jk}I_j$ and add the symmetric interval of radius

$$
\epsilon\left\|\sum_{j\in S} V_{jk} D_j a_j\right\|_2 .
$$

Apply the output shift once. The norm bounds the shared linear term by Cauchy–Schwarz. This permits cancellations that independent perturbations cannot reproduce.

At budget 0.10 the unrestricted independent optimum totals 412 changes in the original twenty dense models. The separated search certifies 452 changes, and the shared-input search certifies 555. The latter figures are feasible counts. For 17 models, the selected shared-input residuals violate the separated budget even after optimizing the constant shift. The difference of 143 reductions from the independent baseline represents 286 scalar slots, before metadata. No speed gain follows from these counts.

See [shared-inputs/METHODS.md](shared-inputs/METHODS.md) for the interval enclosures, bias vectors and integer checks. Neither restricted count is proved optimal, and these counts do not establish zero error. The comparison uses identical frozen maps within a bank. The unrestricted optimum and the two restricted searches have different feasible domains.

## Count optimization

For a per-model budget $\tau$, maximize $\sum_j z_j$ under $z_j\in\{0,1\}$ and $\sum_j |V_{jk}|r_j z_j\le\tau$ for every $k$. The arithmetic model is real, including the bias update. No claim about rounding a changed output bias or evaluating kernels follows from this theorem.

In the supplied panel, 520 individual responses satisfy the strict-proper threshold 0.02. Another 70 qualify after allowing a constant. An example is base_2_48, zero-based unit 40, where the scalar error goes from 0.0230462040 to 0.0197772581. Selecting every eligible scalar at once would give worst independent-input logit error as large as 0.229568 across the 20 networks. The cardinality problem therefore uses the downstream weights explicitly. Its exact optima summed over networks are 112 at 0.02 and 412 at 0.10. These counts concern one-factor removal at fixed linear maps only.

The activation identities are checked by exact fractions in block.py. Integer square roots and dyadic endpoints bound every cost before comparing to an exact rational budget. The field called upper in results/block.csv is the initial, sometimes loose, LP upper bound. For the final proof of maximality see [cover/PROOFS.md](cover/PROOFS.md), [cover/proofs.csv](cover/proofs.csv) and the integer branch certificates. The empirical held-out observations in block.csv use floating point for illustration.
