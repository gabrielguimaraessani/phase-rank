# A near-minimax construction with a finite-spacing certificate

Use the translated scalar example in [RIDGES.md](RIDGES.md). There are $n=m+1$ inputs $t_j=t-\lambda_j h$ with $\lambda_j=m/2-j$, $h>0$, and weights $w_j=(-1)^{m-j}{m\choose j}$. The same nonzero top harmonic coefficient $C$ occurs at each input. The output bias can be adjusted. The optimal uniform error over the real line after one deletion at each unit is $E_*$. Write $q_j=1+t_j^2$, $Q=\prod q_j$, $z(t)=(t-i)/(t+i)$ and $z_j=z(t_j)$.

## A closed-form competitor

Define
$$
B=\prod_j z_j,\qquad
c_j=w_j C\prod_{k\ne j}\left(
\frac{(\lambda_j-\lambda_k)h}{(\lambda_j-\lambda_k)h-2i}
\right)^{d-1},
\qquad S=\sum_j c_j z_j.
$$
The proposed residual is $R_*(t)=\Re(B^{d-1} S)$. Its supremum is bounded by $U_0=\sum_j |c_j|$. The construction is called all-pass because $|z_j|=|B|=1$ for real $t$.

**Admissibility.** At the pole $t=\lambda_j h-i$ the coefficient of $z_j^d$ inside the complex expression is
$$c_j\prod_{k\ne j} z_k(\lambda_j h-i)^{d-1}=w_j C.$$
Terms with any other final factor have pole order at most $d-1$ there. The real part on the real line is the half-sum with the coefficient-conjugate rational expression, which gives exactly the required order-$d$ pole at both conjugate sites. Thus subtracting the proposed residual cancels all order-$d$ poles. The new bias shift is $-\Re S(\infty)$ because the original output apart from its bias is strictly proper. The rest has denominator $Q^{d-1}$ and is strictly proper. Partial fractions yield an admissible reduced numerator at each original unit. This argument uses scalar output and nonzero fixed weights.

**Alternation certificate.** Let $\eta$ be any unit complex number. Suppose $\Re(S/(\eta z(t)))\ge L>0$ on the extended real line. Then
$$
L\le E_*\le\|R_*\|_\infty\le\sup_t |S(t)|.
$$
The unwrapped argument of $\eta B^{d-1}z(t)$ increases strictly through $2\pi((d-1)n+1)$ over one traversal of the real line with infinity identified. The derivative of each factor's argument is $2/(1+t_j^2)$ or $2/(1+t^2)$. At the $2((d-1)n+1)$ alternating sites where the product is $+1$ or $-1$, the signed residual is at least $L$. Any strictly better competitor with error below $L$ would differ from the proposed approximant by a real rational function over $Q^{d-1}$ taking the alternating signs at those sites. Its numerator has degree at most $2(d-1)n$, whereas even the consecutive finite sign changes require more roots. If infinity is an alternating site, start there and proceed through the other sites. This gives the same contradiction.

## Explicit relative factor for even d

Let $D_j=\prod_{k\ne j}(\lambda_j-\lambda_k)=(-1)^j j!(m-j)!$. For even $d$ all $w_j D_j^{d-1}$ have the same sign $(-1)^m$. Take $\eta=(-1)^m i^{m(d-1)} C/|C|$. Relative to this direction the argument of $c_j$ is a sum of $-(d-1)\arctan((\lambda_j-\lambda_k)h/2)$. Its absolute value is at most $(d-1)m(m+1)h/4$. The unwrapped phase difference between $z_j$ and $z(t)$ has magnitude at most $2|\lambda_j|h\le mh$. Consequently, with $\rho=h[m+(d-1)m(m+1)/4]<\pi/2$,
$$
U_0\cos\rho\le E_*\le \|R_*\|_\infty\le U_0.
$$
For fixed $m,d$ this gives a relative factor $1+O(h^2)$ without an optimization. In particular
$$
E_*\sim |C|(h/2)^{m(d-1)}
\sum_{j=0}^m |w_j| |D_j|^{d-1}.
$$
This sharper constant explains why the plain remainder fit can be much less accurate despite having the right order.

## Exact checks on the synthetic examples

For $d=4$, $C=(-i)^m$ and the source numerators of [RIDGES.md](RIDGES.md), $\eta=1$. In 24 experiments with $m=1,\ldots,8$ and $1/h=64,128,256$, the two rational values
$$U=S(\infty),\qquad L=-\Re S(0)$$
satisfy $0<L\le U$. The checker verifies $U^2-|S|^2\ge0$ and $\Re(S/z)-L\ge0$ on the real line after clearing positive denominators by the exact Bernstein procedure. The first bound is attained by $R_*$ in the limit at infinity. Thus $U$ is the exact error of this explicit fit. The value $L$ is a lower bound for the best error. Taking $-\Re S(0)$ as a positive certificate is instance-dependent. For example it does not give a positive bound at $m=8,h=1/32$.

At $m=2,d=4,h=1/64$ the certified interval is
$$
\frac{5047041000079364}{1239376316780954833637146625}
\le E_*\le
\frac{1234836946944}{302508254034892563738625},
$$
or approximately $[4.07224,4.08199]\cdot10^{-12}$. Its endpoint ratio is below 1.002395. This is a structured example with aligned leading harmonics and a common scalar input. A general trained layer has no such alignment guarantee.

Run **python -B ridges/allpass.py** from the parent directory with NumPy installed. In [allpass_coeffs.csv](allpass_coeffs.csv) degree −1 is the bias change. The other rows give ascending powers of $t$ in the numerator over $Q^3$. Exact rational division verifies the cancellation at all poles. The last column of [allpass.csv](allpass.csv) bounds the loss after storing the fused numerator and bias in binary32, by the coefficient estimate from RIDGES.md. At $m=2,h=1/64$ this yields an upper bound below $1.585\cdot10^{-8}$. The denominator and arithmetic are interpreted as exact here. No guarantee for the rounding of intermediate operations follows from coefficient storage alone.
