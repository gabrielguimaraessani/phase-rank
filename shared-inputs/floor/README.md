# A lower bound from escaping to infinity

## Scope

The input here is **every** real vector in dimension 64. The affine input map and output weights are fixed. The question is how many chosen scalar responses can each lose one copy of 1 + t² with a freely refitted, strictly proper numerator and an adjustable output bias. Unchanged responses cancel in the difference. All quantities represent real functions with the given floating-point coefficients interpreted exactly. The test concerns a separate approximation of each frozen map. It does not measure the error of changing from a dense map to a low-rank map.

### The obstruction

Write each hidden coordinate as $t_j(x)=a_j^T x+b_j$. The original activation is $f_j(t)=P_j(t)/(1+t^2)^4$ with $\deg P_j<8$. Given a changed set $S$, its response $g_j$ has denominator $(1+t^2)^3$ and numerator of degree below six. The output weight vector for unit $j$ is $V_{j,:}$. We measure the supremum of the largest absolute logit error, allowing any constant adjustment of the final bias.

Let $r_j=|P_j(i)|/128$. For any $g_j$, the half-range of $f_j-g_j$ on the real line is at least $r_j$. To see this put $t=-\cot(\phi/2)$. The original response becomes a real trigonometric polynomial of degree at most four with top harmonic $\Re(P_j(-i)e^{4i\phi}/128)$, while the replacement has degree at most three. Both vanish at phase zero. A constant shift centers the range. A residual with centered norm strictly below $r_j>0$ would force the difference from that top harmonic to have alternating signs at its eight cyclic extrema. A nonzero trigonometric polynomial of degree three cannot have eight distinct zeros. Conversely, dropping the top harmonic and recentering at phase zero gives an admissible replacement, with the constant absorbed into the output bias. The smaller space has dimension six and equals all real trigonometric polynomials of degree at most three vanishing there. The case $r_j=0$ is immediate.

For any set $T$ define

$$C(T)=\max_k\sum_{j\in T}|V_{jk}|r_j.$$

On independent real coordinates the exact minimum for $S$ is $C(S)$. This follows by adding half-ranges for each output and by the construction just given. With dependent coordinates the same $C(S)$ is an upper bound.

**Flat lower bound.** Suppose $T\subseteq S$ and the columns $a_j$ indexed by $T$ are linearly independent. Suppose also that every $a_j$ with $j\in S\setminus T$ lies outside their span. Then every legal approximation of $S$, regardless of its numerator coefficients and bias, has error at least $C(T)$.

Indeed, prescribe arbitrary real inputs to all coordinates in $T$ and choose a solution $x_0$ by independence. If $T=S$ there is nothing else to arrange. Otherwise pick $v$ in the common kernel of the selected linear forms with $a_j^Tv\ne0$ for all remaining changed indices. Such a vector exists because each forbidden condition cuts out a proper linear subspace of that kernel, and finitely many proper subspaces cannot cover a real vector space. Along $x_0+sv$ as $s\to\infty$, both strictly proper functions at all remaining changed units vanish. The bias is constant, and the coordinates in $T$ stay fixed at their prescribed values. Taking the supremum over these limiting error vectors proves the independent-coordinate lower bound $C(T)$. The argument leaves no room for cancellation by those extra units at infinity.

If no index of the entire bank outside $T$ lies in its span, this lower bound applies to **every** superset of $T$. The upper bound $C(S)$ itself is attained as an optimum whenever the columns in $S$ are independent, even if many other columns are dependent.

**Transfer of a cardinality optimum.** Let $c$ be the known largest feasible count under the independent-coordinate model at budget $\tau$. Suppose every set of at most $c+2$ columns is independent, or that all columns are independent. Then the optimum is still $c$ on the full real input space. An independent-optimal selection remains feasible by the general upper bound. In any larger subset $S$, choose $c+1$ indices as $T$. They satisfy $C(T)>\tau$ by the independent obstruction. Each extra column lies outside their span, so the flat lower bound rules out $S$ itself. This proof does not assume that optimal errors for dependent hidden coordinates are monotone under set inclusion.

## Verified results

The previous integer selection and branch certificates are rechecked by global_check.py. The input weights of the dense originals are W/2. For a low-rank data variant the columns of A are independently verified to be linearly independent, so testing its B suffices for the column dependencies of AB. The Q and V arrays match the corresponding dense source exactly.

At a budget of 0.02 for each of the 20 original banks, the global optimum over all of real input space is **112 in total**. In particular, even the eight banks wider than 64 provide no extra conversions on this domain. At 0.10 the 12 width-at-most-64 banks have a verified global total of 162. The other eight global optima at 0.10 were not determined. The independent solution gives a feasible total of 412 across all 20 in that case.

Additional verified global transfers under a one-million-group-union cap per low-rank case are as follows. No inference should be drawn about the untested cases. The cap is a computation choice.

| Input rank bound | Banks proved at 0.02 | Total for those banks | Banks proved at 0.10 | Total for those banks |
|---:|---:|---:|---:|---:|
| 8 | 7 | 17 | 0 | — |
| 16 | 11 | 39 | 2 | 14 |
| 24 | 14 | 57 | 4 | 31 |

A separate local test examines every one-item enlargement of the earlier independent optimum. Each exclusion in this table also rules out all larger supersets containing that particular enlargement. Positive results for this local test alone do not rule out a different, non-nested selection.

| Map | Excluded additions at 0.02, out of 1,360 | Excluded additions at 0.10, out of 1,060 |
|---|---:|---:|
| Dense | 1,360 | 1,060 |
| Rank 24 | 1,360 | 781 |
| Rank 16 | 1,360 | 444 |
| Rank 8 | 1,339 | 169 |

The local witness for each output sorts lower bounds on the nonnegative costs in an enlargement and takes at most rank minus one terms. The strongest of the ten witnesses is tested for independence and absence of outside columns in its span. When the whole enlargement has size at most rank minus one, the checker simultaneously tests all such enlargements by projecting away the selected columns and verifying that every remaining projected direction is nonzero and that no two are proportional. For larger enlargements the check uses a separate elimination on the proposed witness. Displayed costs are rounded. All comparisons use rational lower bounds and integer square roots.

## Checking many column sets without listing each set

The global rank test uses a deterministic grouping argument. To certify independence up to order $k=c+2$, partition the columns in their given order into $g$ contiguous groups with boundaries $\lfloor jn/g\rfloor$, where $n$ is the width. Put $d=k-2$. Take the smallest $g\ge d$ such that the total size of the largest $d$ groups is at most the number of matrix rows minus two.

Enumerate all $d$-group unions. For each union verify independence of its columns. Project away their span by Gaussian elimination and check all columns in groups **after** the last selected group. Each such column must be nonzero in the quotient, and each pair must be independent there. Any at-most-$k$ columns occupying at most $d$ groups can be covered by padding that group list up to $d$. If they occupy more groups, take the first $d$ occupied groups. There are at most two selected columns left, in later groups. The quotient check proves the desired independence in either case. For instance, order 12 at width 128 with 64 rows requires 352,716 unions of ten groups from 21.

Rows are scaled by powers of two to clear denominators. A nonzero minor modulo a prime implies the corresponding integer minor is nonzero, hence the real rank conclusion is exact. No converse is assumed. Local and small direct checks use 1,000,003. The C++ grouped check uses $p=2^{31}-1$, with primality tested by trial division. Its pivot update on each nonpivot row is pivot times current row minus the eliminated coefficient times pivot row. The products are formed as a sum using $p$ minus a residue for the negative multiplier. The unreduced sum is below $2p^2<2^{63}$, so unsigned 64-bit integer arithmetic suffices. Two base-$2^{31}$ folds and a conditional subtraction give the exact residue. Projected pairs are tested by a nonzero two-by-two minor. The Python driver checks the exact number of visited unions against the binomial coefficient.

## Reproduction

Run **sh floor/run.sh** from the parent folder on Linux with Python, NumPy and a C++17 compiler. No numerical optimization package or solver is needed. Keep assertions enabled. The global files give the cases admitted by the rank check. In global.csv an unconfirmed row contains the independent optimum only. The local files summary.csv and extensions.csv document the witness tests at all ranks and budgets. A zero exclusion flag means the indicated lower bound did not settle the case.

These arguments need unbounded inputs. They give no lower bound by escape for a bounded pixel cube, a finite set of images or local perturbation balls. Nor do they apply when the affine maps themselves are changed as part of the approximation.
