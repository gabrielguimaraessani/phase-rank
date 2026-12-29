# Exact fusion, finite differences and a joint refit

This supplement concerns one hidden layer with real nonconstant affine inputs $t_j(x)$ and a fixed linear output map $V$. All identities concern real arithmetic. Terms with constant arguments can be absorbed into the output bias. The source response is $P_j(t_j)/q(t_j)^d$, with $q(t)=1+t^2$, real $P_j$ of degree below $2d$, and $d\ge 1$. Affinely shifted or scaled positive quadratics reduce to this normalization by completing the square and rescaling the numerator. Let
$$
z(t)=(t-i)/(t+i),\quad C_j=(-1)^d P_j(-i)/2^{2d-1},
\qquad H_j(t)=\Re(C_j z(t)^d).
$$
Then $f_j-H_j$ is a constant plus a strictly proper rational response with denominator $q^{d-1}$. Indeed $\Re(C_j(t-i)^{2d})$ means the polynomial with the real parts of its coefficients. It agrees with $P_j$ at $-i$ and $i$. After division by $q$ the result has at most a constant polynomial part, which the output bias absorbs.

## 1. Exactly when lossless deletion is possible

Group a selected set $S$ by equality up to sign of the affine arguments, $t_j=\epsilon_j u_g$ with $\epsilon_j=\pm1$. Write $C_j^+=C_j$ and $C_j^-=\overline{C_j}$. Define
$$Z_{gk}=\sum_{j\in S\cap g}V_{jk} C_j^{\epsilon_j}.$$

**Theorem.** Keeping every unselected response fixed, reducing the power by one for all selected responses is lossless on an input set with nonempty interior if and only if every $Z_{gk}=0$. The result concerns the same linear maps, with an adjustable output bias.

**Proof.** Sufficiency follows by using $f_j-H_j$ since $z(-u)=1/z(u)$ on the real line. For necessity, clear the denominators. Equality on a nonempty open set implies a polynomial identity, valid over the complex numbers. Two real nonconstant affine functions have a common complex pole hyperplane $u=\pm i$ exactly when they agree up to sign. Indeed coincident hyperplanes require the defining affine equations to be proportional, and the real gradients force a real multiplier. Comparing the imaginary constants then forces a sign. At a generic point of $u_g=-i$, multiply by $(u_g+i)^d$ and restrict to that hyperplane. All reduced terms vanish, as do terms from distinct groups. The remaining coefficient is a nonzero scalar multiple of $Z_{gk}$. In one variable this argument is ordinary pole isolation.

If the representatives $u_g$ vary independently over all of $\mathbb R$, the exact minimax error for this deletion is
$$\max_k\sum_g |Z_{gk}|.$$
For an upper bound, the centered errors in each group sum to $\Re(Z_{gk}z(u_g)^d)$. For a lower bound, the half-range of the error in each group is at least $|Z_{gk}|$. After centering by its midpoint, any strict improvement would force a real trigonometric polynomial of degree at most $d-1$ to change sign at least $2d$ times around the circle. This is impossible by the root count after clearing negative powers. Half-ranges add for independent inputs. With dependent representatives, the displayed expression remains an upper bound.

**Example.** Take $t_1=u$, $t_2=-u$, unit output weights, $d=4$, $P_1(t)=2+t$ and $P_2(t)=q(t)(1-2t+t^2)-(2-t)$. Both leading harmonics are nonzero, yet the sum equals $(1+u)^2/q(u)^3$. Here the group fuses into one scalar response. For multiple outputs the combined numerator may be vector-valued, so a single scalar response is not automatic.

**Larger replacement class.** For arbitrary real-affine ridge functions with univariate rational responses, every surviving pole hyperplane of the original sum must occur in the replacement. Its multiplicity there must be at least the surviving order. One new ridge can account only for parallel hyperplanes, even if its univariate function has arbitrary degree. Consequently the number of distinct nonparallel surviving directions is a lower bound on the hidden width. This statement does not cover nonlinear inner maps, multiple hidden layers, finite input grids or approximate matching.

On all 20 dense banks and their 60 data-aware rank-8, 16 and 24 variants, the first two input rows certify that every pair of slopes within each bank is nonparallel. All 261,248 two-by-two minors tested are nonzero, each of the 5,888 original numerators has nonzero value at $-i$, and every output row is nonzero. The checker uses exact dyadic matrices, including the products $AB$. Hence none of these particular banks admits any lossless width reduction on an open input set within the larger one-hidden-layer rational ridge class. This is an algebraic assertion about full-dimensional inputs. Image data can be much more restricted.

## 2. Nearby arguments and the original finite differences

For one cluster write $t_j=\epsilon_j(u+\delta_j)$, $a_j=V_{jk}C_j^{\epsilon_j}$ for output $k$, and $|\delta_j|\le\rho_j$ on a domain. The error from the explicit harmonic deletion is $\Re\sum_j a_j z(u+\delta_j)^d$. The input $u$ and offsets may depend on the same underlying image.

For $m\ge1$ the sharp complex derivative bound is
$$B_{d,m}=\sup_{t\in\mathbb R}|(z^d)^{(m)}(t)|
=m!\sum_{\ell=1}^{\min(d,m)}{d\choose\ell}2^\ell{m-1\choose\ell-1}.$$
Indeed $|z|=1$ and $|z^{(p)}(t)|\le 2p!$ for $p>0$ by differentiating $1-2i/(t+i)$. In the product rule choose the $\ell$ factors differentiated at least once, then a composition of $m$ into $\ell$ positive parts. The multinomial coefficient cancels their factorials. Equality holds at zero by the expansion $z(t)=-(1+it)/(1-it)$. In particular $B_{d,1}=2d$ and $B_{d,2}=4d^2$.

Taking $B_{d,0}=1$, Taylor's formula with integral remainder gives an upper bound
$$
\sum_{p=0}^{m-1}\frac{B_{d,p}}{p!}\sup_x\left|\sum_j a_j\delta_j(x)^p\right|
+\frac{B_{d,m}}{m!}\sum_j |a_j|\rho_j^m.
$$
The first part is zero when the weighted moments through order $m-1$ vanish pointwise. The formula also accounts for inexact cancellation. Use the smaller of this bound and the independent-coordinate bound for each cluster and output.

For $m+1$ arguments $t_j=t+(j-m/2)h$ with $j=0,\ldots,m$, take weights $w_j=(-1)^{m-j}{m\choose j}$ and common leading coefficient $C$. The error is exactly the centered order-$m$ forward difference of $H(t)=\Re(Cz(t)^d)$. Repeated application of the fundamental theorem of calculus gives the stronger bound
$$
\left|\sum_j w_j H(t_j)\right|\le |C| B_{d,m}|h|^m .
$$
This works pointwise even with image-dependent $h$. For $C=(-i)^m$ at even $d$, the ratio to the bound tends to one as $h\to0$ at $t=0$. No frequency of occurrence of this structured pattern in trained networks is implied.

## 3. A stronger law when all reduced numerators can be refitted

Consider the same arithmetic progression of one-dimensional inputs with fixed spacing $h>0$, $n=m+1$, even $d\ge 2$, $m\ge1$, one scalar output and the above nonzero binomial weights. Suppose all $P_j(i)$ have the same nonzero value. Put $q_j=1+t_j^2$, $Q=\prod_j q_j$, and $N=\sum_j w_jP_j(t_j)(Q/q_j)^d$. The original block is $N/Q^d$. Define the remainder $R=N\bmod Q$ and $U=(N-R)/Q$.

The approximant $U/Q^{d-1}$ is realizable by one strictly proper reduced numerator per original response. Indeed the $q_j$ are pairwise coprime, so partial fractions split this strictly proper rational function into terms over $q_j^{d-1}$, each with numerator degree below $2d-2$. The prescribed weights are nonzero and can be absorbed into the numerators. The explicit residual is $R/Q^d$.

**Theorem.** As $h\downarrow0$, both the best uniform error after simultaneous reduction (even allowing an output constant) and the uniform error of this explicit refit have order $\Theta(h^{m(d-1)})$.

**Proof.** Set $\lambda_j=m/2-j$, $\xi_j=i+\lambda_j h$, $D_j=\prod_{k\ne j}(\lambda_j-\lambda_k)=(-1)^j j!(m-j)!$. At this upper pole
$$
N(\xi_j)=w_jP_j(i) h^{md}D_j^d
\prod_{k\ne j}(2i+(\lambda_j-\lambda_k)h)^d.
$$
The $2n$ interpolation values for $R$ at the two conjugate pole clusters are $O(h^{md})$. Their Lagrange basis polynomials have coefficients $O(h^{-m})$, since exactly $m$ neighboring nodes coalesce and the other cluster stays separated. Thus all coefficients of $R$ are $O(h^{m(d-1)})$. Since $Q(t)$ is uniformly comparable to $(1+t^2)^n$ for small $h$ and $\deg R<2n$, the real-line upper bound follows.

Any competitor has residual $L/Q^d$ with $\deg L\le2nd$ and $L(\xi_j)=N(\xi_j)$. The order-$m$ divided difference of $L$ on the upper cluster equals
$$
\sum_j\frac{N(\xi_j)}{h^mD_j}
=h^{m(d-1)}\left[P_0(i)(2i)^{md}\sum_j w_j D_j^{d-1}+O(h)\right].
$$
For even $d$ the sum is $(-1)^m m!\sum_j (j!(m-j)!)^{d-2}$, nonzero. The absolute divided difference is bounded by a fixed multiple of $\|L/Q^d\|_\infty$. To see this, interpolate $L$ on $2nd+1$ fixed distinct real sites in $[-1,1]$. There $Q^d$ is uniformly bounded, so every coefficient of $L$ is bounded by a constant times that norm. Divided differences of a monomial on bounded nodes remain bounded as the nodes collide, since they are zero below degree $m$ and complete homogeneous symmetric polynomials otherwise. This proves the lower bound. Constants can depend on $m,d$ and the source data. No finite-$h$ optimality of the displayed refit is claimed.

## 4. Exact experiments and representation cost

The script uses $d=4$, $C=(-i)^m$ and $P_j(t)=128(\Re C-t\Im C)+\mathbf{1}_{j=0}(1+t^2)$. The added lower term retains a nonvanishing signal as $h\to0$. The targets approach $(-1)^m/(1+t^2)^3$. The following rows at $h=1/64$ are selected from 32 constructed examples with $1\le m\le8$ at four spacings. Entries are rounded for display.

| Order | Independent bound | Harmonic deletion | Joint refit | Separate FP32 lower | Fused FP32 upper |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0.124916 | 0.00780916 | 0.0091231 | 0.00780918 |
| 2 | 4 | 0.0156021 | 0.00000214046 | 0.38456 | 0.00000215847 |
| 3 | 8 | 0.00200914 | 1.731e-9 | 7.0682 | 3.167e-8 |
| 4 | 16 | 0.000273599 | 3.224e-12 | 18.699 | 3.466e-8 |

Both unrounded residual magnitudes have their exact global maximum at the centered argument $t=0$ in all 32 tests. The programs clear the positive denominator, verify the two polynomial signs at the rational value attained there, and check nonnegativity on the whole line by exact Bernstein subdivision in $t^2/(1+t^2)$. The denominators are even polynomials. In [differences.csv](differences.csv) and [joint.csv](joint.csv) the rational columns preserve these exact maxima.

The final two columns concern storage of coefficients in binary32, with the subsequent operations interpreted as real. Individual numerators reconstructed by partial fractions can grow extremely large. The separate lower bound evaluates those rounded polynomials at 17 rational sites with exact arithmetic. The fused upper bound stores the numerator in powers of the original centered input $t$ and retains the denominator $Q(t)^3$ in its factored form. If $e_j$ are the absolute numerator rounding errors, and $b_{2j}$ are the even coefficients of $Q^3$, add $\max_j (e_{2j}+(e_{2j-1}+e_{2j+1})/2)/b_{2j}$ to the real residual norm with missing terms zero. This is valid by $2|t|^{2j+1}\le t^{2j}+t^{2j+2}$ and the checked positivity of all even coefficients. The result does not include arithmetic roundoff, overflow or latency. At larger degrees, stable evaluation needs separate treatment.

The two forms store the same nominal count of numerator coefficients. Fusion expresses the group with one shared argument, a degree below $6n$ numerator and one factored denominator. Independent deployment of the large partial fractions is unsafe in these synthetic cases.

Run both commands from the parent package directory with Python, NumPy and assertions enabled.
~~~sh
python -B ridges/ridges.py
python -B ridges/joint.py
~~~
In [joint_coefficients.csv](joint_coefficients.csv), columns u0 through u5 are coefficients in ascending powers of $t_j$, before multiplication by the stored weight. [fused.csv](fused.csv) instead uses the common argument $t$. The slope test in [slopes.csv](slopes.csv) treats all binary32 inputs as exact dyadic reals. The proofs above are self-contained derivations without a priority claim.
