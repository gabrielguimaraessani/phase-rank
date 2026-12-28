# A phase coordinate, a closed minimax formula and certified probes

## 1. What transfers from ordered differences

For $q(x)=a+2bx+cx^2$ with $c>0$ and $\Delta=ac-b^2>0$, set
$$
\theta(x)=\arctan((cx+b)/\sqrt\Delta).
$$
The polarized ratio of *Nine Observations*, §1, obeys
$$
r_q(u,v)=\frac{a+b(u+v)+cuv}{v-u}
=\sqrt\Delta\cot(\theta(v)-\theta(u)),\qquad
\theta'(x)=\sqrt\Delta/q(x).
$$
This follows from tangent subtraction. The ordered difference is $T_{2b/a,c/a}=a/(r_q-b)$ wherever defined. Thus equal phase increments give a constant ordered difference. The discriminant identity in *Gonality, Rigidity and Rational Points*, §7, becomes $r_q^2+\Delta=q(u)q(v)/(v-u)^2$.

We use this for **input sites of a known response family**, with $q=1+x^2$ after affine normalization. It does not assert that unknown activation outputs form a three-layer chain. The cotangent change of variable has a classical precedent in spectral methods [1].

## 2. One optimal deletion on the whole real line

Write $\mathcal F_d=\{P(x)/(1+x^2)^d:\deg P<2d\}$ for $d\ge1$, with $\mathcal F_0=\{0\}$. Set $x=-\cot(\phi/2)$ and $F(\phi)=f(x)$, with $F(0)=0$ by continuity. This identifies $\mathcal F_d$ isometrically in uniform norm with the real trigonometric polynomials of degree at most $d$ vanishing at 0. Indeed the monomial of index $j$ becomes $(-1)^j\cos^j(\phi/2)\sin^{2d-j}(\phi/2)$, and the spaces each have dimension $2d$. The top harmonic is $\Re(Ce^{id\phi})$ with
$$ C=(-1)^dP(-i)/2^{2d-1}.$$

**Claim.** The best uniform error on deleting one copy of $q$ is zero for $C=0$. Otherwise choose $C=\sigma r e^{-id\psi}$ with $r=|C|$, $\sigma=\pm1$ and $|\psi|\le\pi/(2d)$. Put $h=\cos(\pi/(4d))/\cos(\psi/2)$. Then
$$
E_d(C)=\inf_{g\in\mathcal F_{d-1}}\|f-g\|_{\infty,\mathbb R}
=r h^{-2d},\qquad
F-G_* = \sigma E_d(C)\,T_{2d}\big(h\cos((\phi-\psi)/2)\big).
$$
Here $T_j(\cos v)=\cos(jv)$ is the Chebyshev polynomial. In particular $r\le E_d(C)\le r\sec^{2d}(\pi/(4d))$. The maximal factor at $d=4$ is about 1.16791. Any fixed positive repeated quadratic reduces to this case by the same affine change in the source and target and by absorbing constant factors in the numerators.

**Proof.** The proposed residual vanishes at zero since $h\cos(\psi/2)=\cos(\pi/(4d))$. The leading coefficient of $T_{2d}$ is $2^{2d-1}$, so the degree-$d$ harmonic is precisely $\sigma r\cos(d(\phi-\psi))$. Hence $G_*$ belongs to the smaller space. As $0<h\le1$, the absolute residual is at most $E_d(C)$. Its argument runs continuously from $\cos(\pi/(4d))$ to its negative and therefore passes through the $2d-1$ values $\cos(j\pi/(2d))$, $1\le j<2d$, in sequence at interior sites. There the residual attains alternating signed values of maximum magnitude. Strict improvement would require a nonzero trigonometric polynomial of degree $\le d-1$ to alternate signs at those sites. It would have at least $2d-2$ interior zeros and the additional zero at $0$. Multiplication by $e^{i(d-1)\phi}$ turns it into a polynomial of degree at most $2d-2$ in $e^{i\phi}$, a contradiction. The case $C=0$ follows by deleting the absent top harmonic. This is an alternation argument in the spirit of [2].

**Explicit reduced numerator.** For $T_{2d}(s)=\sum_{j=0}^d t_j s^{2j}$, put
$$
U(x)=\sigma E_d(C)\sum_{j=0}^d t_j h^{2j}
 (\sin(\psi/2)-x\cos(\psi/2))^{2j}(1+x^2)^{d-j}.
$$
Then $G_*(x)=[(P-U)/(1+x^2)]/(1+x^2)^{d-1}$ with exact polynomial division before deployment. When $C=0$ use $U=0$. This is a real formula. A finite-precision implementation requires a new check after rounding. The formula is for one deletion and the entire line. On a strict interval it gives an upper bound, which can be conservative. In the earlier experiment $907$ profiles reached tolerance $0.02$ on $[-2,2]$ and only $520$ on the whole line.

## 3. Eight readings and one known anchor

Let $N=2d+1$. At $\phi_j=2\pi j/N$, $x_0=\infty$ by projective convention, $F(0)=0$, and $x_j=-\cot(\pi j/N)$ for $1\le j<N$. The ordered difference $T_{0,1}(x_j,x_{j+1})=\tan(\pi/N)$ on the consecutive finite pairs. With $D_d(t)=\sum_{k=-d}^d e^{ikt}$,
$$
F(\phi)=\frac1N\sum_{j=1}^{N-1}F(\phi_j)D_d(\phi-\phi_j),\qquad
C=\frac2N\sum_{j=1}^{N-1}F(\phi_j)e^{-id\phi_j}.
$$
Discrete orthogonality proves both identities. With normalized circle $L^2$ norm on the function and Euclidean norm on the samples, the sampling map divided by $\sqrt N$ is an isometry. Its condition number is one in these norms, **not** in monomial coefficients.

If each finite reading is in error by at most $\eta$, the exact worst reconstruction error in uniform norm is $L_N\eta$ with
$$ L_N=\frac{1-(-1)^d+2\sum_{m=1}^d(\sec(\pi m/N)-(-1)^{d+m})}{N}.$$
Indeed the pointwise amplification is the sum of absolute cardinal functions excluding the anchor. Reduce any evaluation point to $\pi+t$, $|t|\le\pi/N$, by cyclically relabeling the full grid. The smallest cardinal magnitude is at the farthest site, now index zero, because the numerators of $|D_d|$ in its sine quotient agree. Removing this term bounds the sum with any one site omitted. For $-d\le j\le d$, $D_d(\pi+t-2\pi j/N)$ has sign $(-1)^{d-j}$ in the open cell. The sum of these signed Dirichlet kernels has constant coefficient one and cosine coefficient $2\sec(\pi m/N)$ by the finite geometric sum. Removing index zero leaves nonnegative cosine coefficients, so the maximum is at $t=0$. It is attained at the actual point $\pi$ with independent noise signs chosen accordingly. Thus $L_9=2.2507456767$. The outermost cyclic nodes are $\pm2.7474774$. If the oracle is limited to $[-2,2]$, use a different design.

## 4. Error decisions under measurement noise

For $d=4$ and any eight distinct finite nodes, the top harmonic is $C=\sum W_j f(x_j)$ with
$$W_j=\frac{(1+x_j^2)^4}{128}\prod_{k\ne j}\frac{-i-x_k}{x_j-x_k}.$$
This is ordinary interpolation of $P$. Since $E_4$ is the quotient norm modulo $\mathcal F_3$, the exact worst perturbation in the optimal error is $B\eta$, where $B=\max_{s_j=\pm1} E_4(\sum_j s_j W_j)$. Convexity gives the bound by the vertices of the cube, and equality is possible starting with the zero function. Computing the top harmonic alone need not incur the full reconstruction factor $L_9$.

For noisy values $v_j$, the possible coefficients fill the translated polygon
$$\mathcal Z=\sum_j W_j v_j+\eta\sum_j[-W_j,W_j].$$
Every point is possible because the eight evaluations are a bijection on $\mathcal F_4$. For symmetric nodes and sorted $x_j$ one can orient $W_j$ to a positive multiple of $-x_j+i$. Their angles strictly increase. A linear functional on these vectors changes sign at most once, so the 16 vertices are traced by starting at all minus signs, adding twice the oriented generators in order, then subtracting twice in order. The maximum score occurs at a vertex. If the origin is outside, the minimum occurs on the boundary. For the few cases unresolved by $B\eta$, the program checks vertices and, as needed, subdivides edges. Each edge midpoint score minus the score of its half-vector is a lower bound by the triangle inequality. A case called ambiguous has explicit evidence on both sides of the threshold, not a timeout. All decisions concern whether a suitable reduced expression exists for each possible profile. A single expression uniformly suitable for all compatible profiles is a different requirement.

The table uses nearest rounding with step $2\eta$, $\eta=2^{-9}$. Counts include both successes and rigorous exclusions among the 1,472 profiles. The last column uses the full polygon. Equal numbers of probes are used, but their allowed ranges differ. The prior compact nodes were designed for a different objective. The two tuned grids are local numerical proposals minimizing $B$ over symmetric nodes, subsequently rounded to six decimals and checked. There is no global optimality claim for the grid.

| Nodes | Maximum absolute site | Score gain B | Settled with B | Settled with polygon |
|---|---:|---:|---:|---:|
| Uniform | 2 | 3.311322 | 783 | 963 |
| Previous compact | 1.798534 | 1.959167 | 1,034 | 1,075 |
| Tuned compact | 2 | 1.521526 | 1,132 | 1,138 |
| Cyclic | 2.747478 | 1.261741 | 1,192 | 1,194 |
| Tuned wider | 3.027077 | 1.240410 | 1,212 | 1,218 |

## 5. Exact ambiguity of the other observation model

The two regular triples in *Genus 321*, §1, and *Gonality, Rigidity and Rational Points*, §10, generate the same nine values and the distinct tenth entries $1125/541$ and $375/307$. The minimax absolute prediction error on this pair equals half the separation, $71250/166087$, attained by their midpoint. The checker verifies both forward and reverse operations, the regularity restrictions and the two predictions over exact fractions. This ambiguity does not concern the fixed rational response family above. The genus or gonality calculations are not used or independently audited.

**Real corollary.** In the parameter order $(A_1,B_1,A_2,B_2,A_3,B_3,x_0,y_0,z_0,C)$ let $\Phi$ map a regular generating tuple to its ten consecutive observations $(x_0,\ldots,x_9)$. The script real_jacobian.py differentiates the three updates by the relation $z(1-Bxy)=x+y+Axy$ and uses exact rational elimination. The two determinants, in the order of the tenth entries above, are

$$
-\frac{1994432766226693257243654846067369921875}{708923728454767894934191174440976384},
\qquad
\frac{17931290129658545353528387338340941796875}{1487748272462443731473330656678320013312}.
$$

All required nonvanishing conditions hold on a real open neighborhood of either tuple. The inverse function theorem gives open output neighborhoods on which a local regular inverse exists. Intersect each with the straight line fixing the first nine entries and varying the tenth. The possible real tenth entries therefore include a nondegenerate interval around each displayed value, and these intervals can be made disjoint. This conclusion does not imply an interval of rational **generators**. Finiteness or rigidity over the other fields in the manuscripts cannot substitute for this real test.

## Reproduction

Run **python -B phase/real_jacobian.py** for the real corollary using only the Python standard library. Run **python -B phase/check_phase.py** from the parent folder with Python 3.12 and NumPy, with assertions enabled. The checker reads data/base_*.npz and the AAA column of data/old_states.csv. It verifies the threshold for every profile via nested square roots. For $d=4$ and $r>0$ use
$$ E_4(C)=r\left(\frac{1+\sqrt{(1+\sqrt{(1+|\Re C|/r)/2})/2}}{1+\cos(\pi/8)}\right)^4.$$
The cyclic nodes are isolated by exact signs of $\Im(x+i)^9$. The interval operations use directed integer rounding. In analytic.csv and nodes.csv, columns ending in scaled denote integer endpoints in units of $2^{-106}$. Other displayed floating values are descriptive. The exact checks cover the ideal source functions, quantization, and decisions, not the rounding errors of a deployed kernel. sampling.csv gives all five precision settings. collision.csv has rational entries. No priority is asserted.

Run **python -B phase/reduced.py** to emit reduced.csv. The polynomial formula needs no trigonometric evaluations at $d=4$. With $C=a+ib$, $r>0$ and $\sigma=1$ when $a\ge0$ or $-1$ otherwise, compute $c_2=\sqrt{(1+|a|/r)/2}$, $c_1=\sqrt{(1+c_2)/2}$ and
$$
\tan(\psi/2)=\frac{-\sigma b}{4r c_2 c_1(1+c_1)},\qquad
h(\sin(\psi/2)-x\cos(\psi/2))=\cos(\pi/16)(\tan(\psi/2)-x).
$$
The code constructs an interval enclosure of each ideal reduced numerator coefficient and checks the division remainder. The six coefficients h0 through h5 are stored in ascending powers. For coefficient perturbations bounded by $e_i$, the additional absolute error after division by $(1+x^2)^3$ is at most
$$
\max_{0\le j\le3}\frac{e_{2j}+(e_{2j-1}+e_{2j+1})/2}{\binom3j}
$$
by $2|x|^{2j+1}\le x^{2j}+x^{2j+2}$, with absent indices zero. The resulting rational upper bound on the total error is upper_num divided by upper_den. All 520 feasible profiles retain the tolerance with these binary32 coefficients in real arithmetic. The 952 remaining coefficient rows are approximations exceeding the target, not approved replacements.

[1] J. P. Boyd, [Spectral methods using rational basis functions on an infinite interval](https://www.sciencedirect.com/science/article/pii/0021999187901586), *Journal of Computational Physics* (1987), for the cotangent map and Fourier expansion.

[2] R. Pachón and L. N. Trefethen, [Barycentric-Remez algorithms for best polynomial approximation in the chebfun system](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2009_132.pdf), Theorem 2.2, for the classical alternation lower bound in polynomial approximation.
