# Exact cardinality certificates for block compression

Each model is treated separately. For budget $1/b$ the objective is to convert as many hidden responses as possible from the original power four to power three, with free adjustment of the output bias, holding the linear weights fixed. This is the robust formulation with **independent** real hidden coordinates. The result is conditional on that model and that family of replacements. Real data can have correlated hidden coordinates and permit a different optimum.

For coordinate $j$ the half-range cost is $r_j=|P_j(i)|/128$. With output weights $V$ the ten constraints on a chosen set $S$ are

$$\sum_{j\in S}|V_{jk}|r_j \le 1/b,\qquad 1\le k\le 10.$$

The proof uses the integer matrices from block.scaled. With one common positive integer scale $T$, these satisfy $L_{kj}/T\le |V_{jk}|r_j\le U_{kj}/T$. The dyadic square-root enclosures use integer square roots. For every selected set in results/block.json, the verifier checks $b\sum_{j\in S}U_{kj}\le T$ in every row.

## Ruling out one more conversion

All costs are nonnegative. To exclude every set larger than $S$, it suffices to exclude sets of size $|S|+1$ even for the relaxed integer costs $w_{jk}=bL_{kj}$ and capacity $T$ in each row. Each node in trees.json is one of three kinds.

1. A triple holds a unit index and two children. Removing the index from the remaining choices, the first child excludes that unit and the second includes it. Inclusion subtracts its entire cost vector from the remaining capacity and decreases the required count by one.
2. An empty list certifies a negative capacity or too few remaining units to reach the required count.
3. A list of ten nonnegative integers gives a weighting vector $y$. Let $h$ denote the number of further units needed, $c$ the vector of remaining capacities, and $s_1\le\dots\le s_N$ the sorted costs $y^\top w_j$ over all undecided units. The verifier checks

$$\sum_{i=1}^h s_i> y^\top c.$$

No selection of $h$ units can obey every capacity at this node. This proves exclusion by induction on the tree. All leaf inequalities, inclusions and feasible-set checks use integer arithmetic. A floating LP proposes multipliers and branching choices only when rebuilding. Solver optimality or solver termination messages are never used as certificates.

## Results and reproduction

| Logit budget per model | Models | Exact sum of maxima | Nodes | Weighted leaves |
|---|---:|---:|---:|---:|
| 0.02 | 20 | 112 | 268 | 135 |
| 0.10 | 20 | 412 | 712 | 366 |

The 40 original LP bounds leave 15 single-unit gaps. All 15 close under branching. Across the forest there are 470 splits, 501 weighted leaves and 9 immediate impossibilities. The largest tree has 379 nodes and the greatest depth over all trees is 15. The CSV lists all 40 results. These budgets apply separately to each model. They are not a combined error allowance across models.

From the parent package directory run the following commands to verify the stored certificate and optionally rebuild it. The first line does not call an optimization solver.

~~~sh
python -B cover/trees.py
python -B cover/trees.py --build
~~~

Rebuilding overwrites only the tree file and its summary in this folder. LP proposals can vary across platforms. Always use the verification command after regeneration.
