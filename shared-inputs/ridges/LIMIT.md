# Leading constants and a parity effect for simultaneous deletion

## Setting and result

Let $d\ge2$ and $m\ge1$ be fixed integers. Write
$$
q(x)=1+x^2,\quad \lambda_j=m/2-j,\quad t_j=x-\lambda_j h,\quad
q_j=q(t_j),\quad w_j=(-1)^{m-j}{m\choose j}, \quad j=0,\ldots,m .
$$
Let $P_j$ be real polynomials of degree below $2d$, all with $P_j(i)=p\ne0$. The uncentered inputs $x+jh$ give the same error by translation. Define
$$
E(h)=\inf_{b,U_j}\sup_{x\in\mathbb R}
\left|\sum_j w_j\left(\frac{P_j(t_j)}{q_j^d}-\frac{U_j(t_j)}{q_j^{d-1}}\right)-b\right| ,
\qquad \deg U_j<2d-2.
$$
Here $b$ is a free scalar bias. The $U_j$ may be different for every unit, depend on $h$, and have arbitrarily large real coefficients. All units share exactly one scalar coordinate, fixed spacing $h>0$ and one scalar output. Allowing the nominally similar but distinct inputs to vary freely is a different problem.

Set
$$
e=m(d-1),\quad K=(m+1)(d-1),\quad D=K+1=e+d,\qquad
D_j=(-1)^j j!(m-j)!,\quad S_l=\sum_{j=0}^m j^l D_j^{d-2},
$$
with $j^0=1$.

**Theorem.** If either $d$ or $m$ is even, then
$$
\boxed{E(h)=h^e\left(2^{-e-2d+1}m! |p|\, |S_0|+O(h^2)\right).}
$$
If $d$ and $m$ are both odd, the exponent increases by one. More precisely,
$$
E(h)=h^{e+1}(c_*+O(h^2)),\qquad
(D+1)\,a_*\le c_*\le(D+2)\,a_*,
\qquad a_*=2^{-e-2d} m! |p|\, |S_1|>0 .
$$
An exact variational expression for $c_*$ appears below. The constants in the big-O terms need not be uniform in $m$ or $d$.

For the centered examples in [RIDGES.md](RIDGES.md), $d=4$ and $p=128i^m$. The leading constant simplifies to
$$\frac{m!}{2^{3m}}\sum_{j=0}^m \big(j!(m-j)!\big)^2.$$
The polynomial-division approximant in that note attains the correct exponent. Its error divided by the optimal error with free bias tends to $2^{6m+7}$. The distinction can be large even at small orders.

## Interpolation with colliding poles

Let $Q_h=\prod q_j$, $N_h=\sum_j w_j P_j(t_j)(Q_h/q_j)^d$ and $R_h=N_h\bmod Q_h$. The polynomial quotient over $Q_h^{d-1}$ is an allowed approximant by partial fractions, since the factors are coprime at every $h>0$ and the weights are nonzero. Indeed all numerators of degree below $2K$ over $Q_h^{d-1}$ are allowed. Including the bias allows degree at most $2K$. Only $R_h$ matters to the distance.

Use $\xi_j=i+\lambda_j h$ and $B_j=\prod_{l\ne j}(2i+(l-j)h)$. Then $Q_h'(\xi_j)=2i h^m D_j B_j$ and $N_h(\xi_j)=w_jp h^{md}D_j^d B_j^d$. Lagrange interpolation at these roots and their conjugates gives the polynomial identity
$$
\frac{R_h(x)}{h^e}=
2\Re\left[\frac{(-1)^m m!p}{2i}
\sum_{j=0}^m D_j^{d-2} B_j^{d-1}\frac{Q_h(x)}{x-\xi_j}\right],
$$
where the real part acts coefficientwise. This is a polynomial in $h$ even at the collision. Reflection of the centered nodes shows $Q_{-h}=Q_h$ and $R_{-h}=(-1)^m R_h$, the latter by uniqueness of the interpolation values, even for unequal $P_j$ with common $p$.

Define $A_l=(-1)^m m!p(2i)^{e-1}S_l$. At zero the last display gives
$$R_h/h^e\longrightarrow R_0^*=q^m\, 2\Re[A_0(x+i)].$$
The sum $S_0$ is positive for even $d$. For odd $d$ and even $m$ it is positive by pairing indices $j$ and $m-j$ and using strict decrease of $(j!(m-j)!)^{d-2}$ up to the midpoint. The resulting alternating list has twice each magnitude except the last, which only improves the strict decrease. For odd $d$ and odd $m$ the pairs cancel. Then
$$S_1=\sum_{j=0}^{(m-1)/2}(-1)^j(2j-m)(j!(m-j)!)^{d-2}<0$$
by the same alternating argument. In this case the first derivative in $h$ gives
$$
\frac{R_h}{h^{e+1}}\longrightarrow R_1^*=q^{m-1}L(x),\qquad
L(x)=-2\Re\left[A_1\left((x+i)^2+\frac{K}{2i}q(x)(x+i)\right)\right].
$$
Indeed the logarithmic derivative of $B_j^{d-1}$ at zero is $K(m/2-j)/(2i)$, while the derivative of $1/(x-\xi_j)$ at zero is $(m/2-j)/(x-i)^2$. The $m/2$ terms vanish by $S_0=0$. The real polynomial $L$ satisfies $L(i)=4A_1$. In both cases the convergence of the scaled remainder is coefficientwise with error $O(h^2)$ by the reflection parity.

## Passing to a fixed approximation space

Write $\delta=0$ unless $m,d$ are both odd, when $\delta=1$. Put $B=Q_h/q^{m+1}$ and $T=(R_h/h^{e+\delta})/q^{d(m+1)}$. Exactly
$$
\frac{E(h)}{h^{e+\delta}}=
\inf_{\deg G\le2K}
\left\|B^{-(d-1)}\left(\frac{T}{B}-\frac{G}{q^K}\right)\right\|_{\infty,\mathbb R}.
$$
In particular, no limiting assumption on the individual partial-fraction coefficients is needed. By the coefficient estimates $B=1+O(h^2)$ uniformly and $T\to T_0=R_\delta^*/q^{d(m+1)}$ uniformly at the same rate. Bounding the positive weight above and below and using the 1-Lipschitz property of distance proves convergence with $O(h^2)$ error to the distance of $T_0$ from the displayed fixed space.

Use $x=-\cot(\phi/2)$, $z=e^{i\phi}=(x-i)/(x+i)$. The fixed space is precisely the real trigonometric polynomials of degree at most $K$. Substitution verifies inclusion and equality follows by dimension. In the first case $T_0=2\Re[A_0(x+i)]/q^D$. Its highest harmonic has amplitude $2|A_0|/2^{2D-1}$, by expanding the monomials under this substitution. Keeping only this harmonic as error is optimal. Any strict improvement forces alternating signs of a degree-$(D-1)$ difference on $2D$ cyclic sites, impossible by its zero count. This is the first formula. For the examples with $p=128i^m$ and $d=4$, $A_0$ is purely imaginary, so $\|T_0\|_\infty=2|A_0|$, proving the quoted ratio for the division-only fit.

In the odd case $T_0=L/q^{D+1}$. Its distance from degree $K$ trigonometric polynomials is $c_*$. Since $1/(x-i)=(z^{-1}-1)/(2i)$, the first of two conjugate summands of $T_0$ is
$$
\frac{A_1}{4}\left[z^{-2}+(K-2)z^{-1}+1-K\right]\left(\frac{2-z-z^{-1}}4\right)^K .
$$
Thus the two missing harmonic orders are $K+2=D+1$ and $K+1=D$, with amplitudes $a_*=2|A_1|/4^{K+1}$ and $(D+1)a_*$. The triangle inequality gives the stated upper bound. For the lower bound, sample at the $2D$ equally spaced extrema of the harmonic of order $D$, multiply by alternating signs, then average. This functional has norm one and annihilates every frequency below $D$ as well as $D+1$. It returns $(D+1)a_*$ in absolute value.

**Fixed bias and scope.** If the additional constant is fixed to zero, replace $\deg G\le2K$ by $\deg G<2K$. The limit distance is now to trigonometric polynomials vanishing at $\phi=0$. Both exponents are unchanged since the smaller space cannot improve the positive limits and the remainder fit itself has the required order. For the first case the single-deletion Chebyshev formula in the prior phase study computes this modified constant. For $d=1$ the reduced space consists of constants alone. The ordinary $m$-th difference has order $h^m$ for the common strictly proper source, from the integral formula for differences and its nonconstant $m$-th derivative. It is excluded from this theorem.

## Exact checks and finite-spacing bounds

Run **python -B ridges/limit.py** from the parent directory after **python -B ridges/joint.py**. The checker uses Python integer and fraction arithmetic. Rounded CSV values are for display.

1. [parity.csv](parity.csv) uses $P_j(x)=3+4x$ and $h=2^{-72}$ for $1\le m\le8$ and $2\le d\le5$. It forms the true remainder by division. Write $\rho=\|Q_h-q^{m+1}\|_{\mathrm{coeff},1}$, $v=\|R_h/h^{e+\delta}-R_\delta^*\|_{\mathrm{coeff},1}$. Since the normalized monomials have sup norm at most one, $\|T/B-T_0\|_\infty\le (v+\rho\|R_\delta^*\|_{\mathrm{coeff},1})/(1-\rho)$. The fixed-space identity transfers this to the scaled distance. The checked endpoints are within a relative $10^{-8}$ of the corresponding limiting bounds in these cases.
2. [limit.csv](limit.csv) treats the 32 centered $d=4$ examples at the original finite spacings and uses the free-bias objective. Both $Q_h$ and $R_h$ are even. Here use the **unscaled** target $P=R_h/q^{4(m+1)}$ and the same $B$. Exact Laurent coefficients follow from $1/q=(2-z-z^{-1})/4$ and $x^2/q=(2+z+z^{-1})/4$. With $\rho$ the sum of the absolute Laurent coefficients of $1-B$, check $\rho<1$. Truncate $P/B$ to $V=P\sum_{l=0}^{s-1}(1-B)^l$. The remaining uniform error is at most $\epsilon=\|P\|_{\mathrm{Laurent},1}\rho^s/(1-\rho)$. If $v_j=v_{-j}$ denote the coefficients of $V$, alternating averaging on $\phi=k\pi/D$ gives a lower witness. Truncation to frequencies at most $K$ gives an upper witness. Hence
$$
\frac{2|\sum_{l\ge0} v_{(2l+1)D}|-\epsilon}{(1+\rho)^3}
\le E(h) \le
\frac{2\sum_{j\ge D}|v_j|+\epsilon}{(1-\rho)^3}.
$$
The columns quotient_ratio_low and quotient_ratio_high enclose the error of the explicit division-only refit from joint.csv divided by $E(h)$. At $h=1/64$, $m=4$, these tests imply $1.4752\cdot10^{-21}<E(h)<1.5038\cdot10^{-21}$. These are uniform real-arithmetic bounds with free bias. They do not cover storage or evaluation rounding.

## Related context

D. Batenkov and Y. Yomdin, [Geometry and Singularities of the Prony Mapping](https://arxiv.org/pdf/1301.1336), §6, discuss finite differences and coalescing nodes in the Prony problem. Their objective differs from the uniform approximation with one lower denominator power at each translated input here. The proof above is self-contained. No priority claim is made.
