# Joint and separated certificates

## Scope and admissible replacements

Fix one bank of real affine coordinates $t_j=a_j^T x+b_j$ and output weights $V$ with ten columns. Original dense coordinates use the archived W and b divided by two. Other coordinates use the exact real product AB of the stored binary32 matrices and the stored intercept. All comparisons freeze that bank. Let $q(t)=1+t^2$ and $f_j=P_j/q^4$, where the array Q stores the eight numerator coefficients in ascending powers. A changed unit is replaced by $U_j/q^3$ with degree below six. A new output bias is permitted. Every other unit is unchanged.

Write $z=(t-i)/(t+i)$, $C_j=P_j(-i)/128$, $r_j=|C_j|$, $H_j=\Re(C_j z^4)$ and $\gamma_j=-\Re C_j$. The explicit fit used for the neighborhood certificates satisfies

$$P_j(t)=q(t)U_j(t)+\Re[C_j(t-i)^8]+\gamma_j q(t)^4.$$

The file data/bias.csv gives $\gamma_j$ and $U_j$ as fractions. Its last two columns describe a prior scalar analysis and are unused. The validator checks all 1,472 identities exactly and checks that Q and V are shared across ranks. For a chosen set S, update the output bias to

$$ d'=d+\sum_{j\in S}\gamma_j V_{j,:}+s . $$

Then the original output minus the new output is $\sum_{j\in S} H_j V_{j,:}-s$. All indices in results/certificates.json are zero-based. For a key model_rank_den the tolerance is $1/\mathrm{den}$. Use the listed joint units and $s=$ shift_num divided by shift_den componentwise. The bounds bound_num, independent_lower and separate_upper have this same denominator. The first is for joint, the second is a lower bound for that same set with separated inputs and any constant bias, and the third is for separate_set with its own best constant shift. The separated comparison uses the same scalar construction.

## Geometry

Let $x_i$ run over all 1,797 normalized images and let $\epsilon=1/16$. The domain is the union of the closed Euclidean balls with centers $x_i$ and radius $\epsilon$, without clipping. It is larger than a check on the images and does not include every image in the unit cube. One set and one shift work across the entire union, per bank and budget. These are absolute bounds on the ten logits before softmax. No margin assumption is made.

At a center, write $t_j=t_j(x_i)$ and $\rho_j=\epsilon\|a_j\|_2$. The separated control lets each argument move freely and independently within its own interval for this center. The coupled version uses one $h$ for all units with $\|h\|_2\le\epsilon$. For any real slopes $D_j$ let $I_j$ enclose the range of $H_j(t_j+u)-D_j u$ for $|u|\le\rho_j$. For logit k, the sum before subtracting s is in

$$\sum_{j\in S} V_{jk} I_j+[-L_k,L_k],\qquad L_k=\epsilon\left\|\sum_{j\in S} V_{jk}D_j a_j\right\|_2.$$

This is interval addition with signed scaling. The formula follows from Cauchy–Schwarz for the shared linear part. Intersect the choice $D=0$ with secant slopes at the same center. Take the minimum lower endpoint and maximum upper endpoint over all centers for each output, and set its shift to the midpoint. The largest half-length is the certified bound. The cheaper separated upper bound uses $D=0$ alone. For the separated lower bound, each sampled scalar extremum can be chosen independently at a given center. Global extrema of opposite signs may come from different centers, since the constant is common. If half the witnessed range exceeds the tolerance, no constant shift works for this fixed set and fixed scalar error profiles in the separated domain.

The phase of $z^4$ has derivative $8/(1+t^2)$. Thus $|H'|\le8r$ and $|H''|\le 8r\sqrt{64+4t^2}/(1+t^2)^2\le64r$. On M equal cells over an interval of radius $\rho$, the error of linear interpolation of H or H minus a line is at most $32r\rho^2/M^2$, by the second-derivative interpolation formula. The verifier uses M = 32 and allows 128 as a fallback. It can also use the independent all-real bound when sufficient.

## Integer enclosure audit

The following allowances are specific to these files, with $B=2^{30}$, $S=2^{40}$, $J=2^{26}$, $L=2^{23}$. Input weights and offsets are rounded to nearest at scale B, output weights at scale J, and the two components of C at scale S. The arrays start as exact dyadic rationals. The checker verifies nearest rounding and $r<0.1$.

1. Let $A$ be the rounded integer input column. The integer center numerator is the dot product of the original pixel integers with A plus 16 times the integer intercept. The denominator is $16B$. The radius numerator is $\lfloor\|A\|_2\rfloor+1$ at that denominator. The error of an argument, including the center, radius and rounding of the affine map, is at most $(65/2+4/16+1/16)/B<33/B$. This also bounds the distance from any grid point to a realizable scalar point in the original separated interval. For the common ball, use the same perturbation with the rounded map. The function error is at most $0.8(33/B)=1.65/J$.
2. At each grid point, grid.cpp truncates the real and imaginary parts of z toward zero at scale S, then squares twice with truncation at the same scale. If complex error before squaring is e, afterwards it is at most $2e+e^2+\sqrt{2}/S$, starting at $\sqrt{2}/S$. The final error is less than $12/S$. With C rounding and final truncation at scale J the value error at a rounded site is below $1.01/J$. The slope formed from these values can be any fixed number for the interval proof. Its product with u is truncated with error below $1/J$. This puts the total scalar error below $3.66/J$ before the interpolation allowance.
3. The function pad is the ceiling at scale J of the interpolation error, using upward bounds on r and the radius. If $v$ is the rounded integer output column, the total slack in units of $J^{-2}$ is $\sum_j(\mathrm{pad}_j+5)|v_j|+4|S_{\rm changed}|J$. Here $S_{\rm changed}$ denotes the unit set. The extra term covers rounding of output weights times the original $|H|\le0.1$ and the floor in the slope times weight product, which contributes less than $1/J$ per unit because the rounded radius is below one. For the separated lower witness, interpolation and slopes are absent. The subtracted slack per extremum is $4\sum |v_j|+|S_{\rm changed}|J$ in the same units.
4. The support vector components are floored at scale L. Its norm increases by at most $8/L$ when restoring the 64 discarded components. A square-root proposal is accepted only after an integer square check, then this allowance and the ball radius are applied. All endpoint and budget decisions are integer comparisons. The exported CSV displays decimal approximations.
5. For these arrays the evaluator checks $|t|\le7$, so the largest scaled phase products are bounded by $50S^3<2^{127}$. The C++ kernel uses signed 128-bit products and signed 64-bit arrays. The 64 input terms are bounded by $16(4B)$ each. There are at most 128 units with $|v|\le4J$, stored residual magnitude below J and slope magnitude below $2J$. The sums of absolute height products are at most $512J^2=2^{61}$. The slope matrix product has a separate absolute integer precheck. The 64 squared support components sum to less than $64(2^{28})^2=2^{62}$. The square-root proposal is at most $2^{31}+1$ here. One support radius therefore adds less than $2^{57}$ at scale $J^2$. Endpoints, differences and slacks fit signed 64 bits. The final comparisons are in Python integers. The model is a real-valued map. Deployment with rounded coefficients, floating-point arithmetic and sparse metadata needs a separate analysis.

## A separate obstruction from the ten outputs

Suppose exactly the units of a set T change. Assume every real value of each $t_j$ is attainable separately. The vector of logit differences is $V_T^T e(x)-s$ for scalar residuals $e_j=f_j-g_j$. If $V_T c$ is the j-th coordinate vector, then
$$
\sup_x\|V_T^T e(x)-s\|_\infty
\ \ge\ {\sup_x |e_j(x)-s^Tc|\over\|c\|_1}
\ \ge\ {r_j\over\|c\|_1}.
$$
The last step is the single-unit alternation bound in [floor/README.md](floor/README.md). For full row rank, take $G=V_TV_T^T$ and $c=V_T^TG^{-1}e^{(j)}$. With ten outputs $\|c\|_1\le\sqrt{10(G^{-1})_{jj}}$. Consequently
$$
E_T\ge L(T)=\max_j r_j\sqrt{\det G\over 10\,\mathrm{cof}_{jj}G}.
$$
This lower bound is independent of how similar the input directions become. It applies to arbitrary admissible scalar numerator refits. It can fail to be positive when the output rows become dependent, as in the constructed one-output difference. For bounded inputs one must replace $r_j$ by the appropriate scalar minimax error on its actual attainable set. For more changed units, the extraction vector must cancel those other rows too.

The program triples.py checks all 2,192,704 within-model triples once because V and the original scalar profiles are shared across ranks. It scales V to integers and rounds r down and up at scale $2^{60}$. Each Gram determinant and principal cofactor is strictly positive. The reported number is a downward lower bound on $10^4 L(T)/C(T)$ where $C(T)=\max_k\sum_{j\in T}|V_{jk}|r_j$. Indeed it floors the intermediate maximum of the squared numerator ratios before division by the squared upper cost and an integer square root. The common scales cancel. The smallest certified ratio was 0.0536 and the lower median was 0.2955. In 2,072,890 triples the ratio was at least 0.20. Fields above_... use inclusive cutoffs. These are lower bounds, not estimates of the true optimum. For the original inputs the independent-coordinate obstruction is stronger for triples. This output test still works after collapsing their inputs onto a shared unbounded scalar coordinate.

## Search versus verification

The full-region heuristic uses two orderings of independent costs (plain and dual weighted), each with and without the independent optimum as a prefix. A further greedy ordering estimates the growth of output ranges on a subsample of centers. Prefixes are tested until a heuristic stopping rule. The point-only field in search.csv is incidental and truncated by the stopping rule. The independent verifier reads the proposed sets only. The two restricted counts are feasible lower bounds on maximum counts. The same-set separated obstruction isolates the effect of a common perturbation without claiming cardinality optimality.

The separate empirical exercise uses indices.npz and seed 450 for the stress perturbations. It selects a new subset from fitting images only. The method called cert_rule uses a floating-point shift from those fitting regions and the original harmonic construction. It has no guarantee on held-out images. Each other fit adds six coefficients per changed unit in the basis of real and imaginary parts of $z,z^2,z^3$. These basis additions can be folded into a strictly proper reduced numerator and output bias by subtracting their value at infinity. The independent fit minimizes the sum of squared unit errors weighted by squared row norms of V. The joint fit minimizes the squared norm after the output map. Both center the features, apply a common ridge penalty and select from six powers of ten, $10^{-6}$ through $10^{-1}$, by validation logit MSE. Source logits are targets. Test refers only to this distillation split. For each method the replay computes the trigonometric features independently and checks all test and stress columns from saved coefficients.
