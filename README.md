# Randomized CNA Matrix Factorization

A Python implementation of a randomized heuristic for factoring an observed copy-number alteration (CNA) matrix into a binary perfect-phylogeny matrix and a consecutive-ones matrix. The algorithm combines minimum-cost flow in breakpoint graphs, rooted spanning trees, weighted-support greedy perfect-phylogeny correction, and randomized restarts.

## Problem formulation

Given a nonnegative integer matrix $C \in \mathbb{Z}_{\geq 0}^{n\times k}$, where $n$ is the number of observed taxa and $k$ is the number of ordered genomic regions, find a factorization

$$
C = AB,
$$

where, for some number of mutations $q$,

- $A \in \{0,1\}^{n\times q}$ is a rooted binary perfect-phylogeny matrix. Entry $A_{i,j}=1$ indicates that taxon $i$ contains mutation $j$.
- $B \in \{0,1\}^{q\times k}$ has the consecutive-ones property along its rows. Each row is a distinct, nonempty interval of genomic regions.

The perfect-phylogeny condition requires the supports of every pair of columns of $A$ to be nested or disjoint. In particular, if $S_j=\{i:A_{i,j}=1\}$, then for every pair $j,h$,

$$
S_j\cap S_h=\varnothing,\qquad
S_j\subseteq S_h,\qquad\text{or}\qquad
S_h\subseteq S_j.
$$

The model assumes irreversible unit copy-number gains, an all-zero ancestral state, and no repeated interval rows in $B$. It does not model losses or noisy observations. The algorithm seeks a feasible factorization, with minimum-cardinality interval decompositions used as a local optimization criterion; it does not guarantee a globally minimum value of $q$.

## Installation

Requirements: Python 3.10 or later, NumPy, and NetworkX.

```bash
python -m pip install numpy networkx
```

Place `cna_script_weighted_retention.py` in your working directory. The script can be imported as a Python module or executed directly. No external optimization solver is required.

## Quick start

Run the included synthetic example:

```bash
python cna_script_weighted_retention.py --verbose
```

To customize the synthetic instance and search budget:

```bash
python cna_script_weighted_retention.py --n 20 --m 40 --k 80 --seed 42 --max-trees 25 --restarts 20 --verbose --print-matrices
```

### Factor an observed CNA matrix

```python
import numpy as np
from cna_script_weighted_retention import factorize_cna

C = np.array([
    [0, 0, 0],
    [0, 1, 2],
    [1, 1, 2],
    [2, 1, 2]
])

result = factorize_cna(C, seed=44, verbose=True)

if result.success:
    A, B = result.A, result.B
    print("A =\n", A)
    print("B =\n", B)
    print("C = A @ B:", np.array_equal(C, A @ B))
    print("Mutation intervals:", result.mutation_order)
else:
    print(result.message)
```

For a numeric CSV file without headers, replace the example matrix with `C = np.loadtxt("C.csv", delimiter=",")`. The input must be a nonempty two-dimensional matrix of nonnegative, integer-valued entries. Fractional entries are rejected rather than silently truncated.

### Google Colab

Upload the Python script to the Colab working directory (typically `/content`). Run `%pip install numpy networkx` if necessary, then execute the Python example above in a notebook cell. Alternatively, use `!python cna_script_weighted_retention.py --verbose` to run the synthetic example.

## Algorithm

```mermaid
flowchart TD
    C[Observed CNA matrix C] --> P[Deduplicate rows and add zero root if needed]
    P --> G[Construct weighted directed graph G]
    G --> T[Compute minimum-cost rooted spanning tree]
    T --> L[Assign interval labels using minimum-cost flow]
    L -->|Feasible| R[Weighted-support local correction and repair]
    R -->|Feasible| F[Assemble and verify global factorization]
    F -->|Valid| S[Return A and B]
    L -->|Failure| Q{Restarts remaining?}
    R -->|Failure| Q
    F -->|Invalid| Q
    Q -->|Yes| L
    Q -->|No| D{Tree and draw budgets remaining?}
    D -->|Yes| N[Sample a new bounded-cost tree directly from G]
    N --> L
    D -->|No| X[Return heuristic failure]
    G -->|No rooted spanning tree| X
```

### 1. Preprocessing and construction of the directed graph

Identical rows of $C$ are consolidated, and an all-zero row is introduced if one is not already present. The original row mapping is retained so that the output matrix $A$ can be restored to the order and multiplicity of the input taxa. In the following, $C_u$ denotes a row of this preprocessed matrix.

Construct a directed graph $G=(V,E)$ with one vertex per distinct CNA row. A directed edge $(u,v)$ is included if $C_v-C_u$ is nonnegative and admits a decomposition into distinct consecutive-ones vectors.

For a nonnegative difference vector $x=C_v-C_u$, define the discrete derivative

$$
\partial(x)=(x_1,x_2-x_1,\ldots,x_k-x_{k-1},-x_k).
$$

Construct a breakpoint graph $H_{\partial(x)}$ on vertices $1,\ldots,k+1$. Each directed edge $(i,j)$, with $i\lt j$, represents the interval $[i,j-1]$ and has unit capacity and unit cost. Writing $f_{ij}$ for its flow, the balance constraints are

$$
\sum_{j\gt i} f_{ij}-\sum_{h\lt i}f_{hi}
=\partial(x)_i,
\qquad i=1,\ldots,k+1.
$$

with $0\leq f_{ij}\leq1$. Integral minimum-cost flow minimizes $\sum_{i\lt j}f_{ij}$ and yields an interval decomposition of $x$. NetworkX uses the opposite demand convention, so the node demand is $-\partial(x)_i$.

For example, $x=(1,2,1)$ has two minimum-cardinality decompositions:

$$
(1,2,1)=(1,1,1)+(0,1,0)=(1,1,0)+(0,1,1).
$$

The cost of $(u,v)$ in $G$ is the minimum flow cost. If no feasible flow exists, the edge is omitted.

The implementation prunes intervals crossing zero coordinates, caches costs for repeated difference vectors, and computes costs of binary difference vectors directly by counting maximal runs of ones.

### 2. Rooted spanning tree selection

Since the CNA rows are distinct and edges are directed from coordinatewise smaller to larger rows, every edge satisfies

$$
\sum_{i=1}^k C_{u,i}\lt\sum_{i=1}^k C_{v,i}.
$$

Consequently, $G$ is a directed acyclic graph (DAG). Provided the all-zero vertex is its unique root, a minimum-cost rooted spanning tree $T^*$ is obtained by selecting the cheapest incoming edge at each non-root vertex. Its cost is

$$
w(T^*)=\sum_{v\neq r}\min_{(u,v)\in E} w(u,v).
$$

The algorithm first attempts to factor $C$ using $T^*$. If all labeling and repair attempts fail on the current tree, it samples a new rooted spanning tree directly from $G$, subject to

$$
w(T)\leq 2w(T^*).
$$

To enforce this bound, let $b_v$ be the minimum incoming cost at vertex $v$ and initialize a slack budget $R=w(T^*)$. Visit non-root vertices in random order, choosing a random incoming edge with $w(u,v)-b_v\leq R$. After each selection, subtract its excess cost from $R$. The resulting tree is rooted, acyclic, and within the cost bound. The preceding tree is not used as a starting point; previously attempted trees are remembered only to reject duplicate samples.

### 3. Interval decompositions and randomized restarts

For each tree edge $(u,v)$, compute a minimum-cost interval decomposition of $C_v-C_u$. To prevent the same interval from being acquired independently at different source taxa, maintain a mutation ownership map. Once an interval is assigned to an edge leaving $u$, it is unavailable to edges leaving other source vertices, but may be shared by other edges leaving $u$.

Each tree receives one deterministic attempt (edges processed in increasing original edge cost), followed by up to $n$ randomized restarts by default, where $n$ is the number of original input rows. Each restart clears the mutation ownership map, shuffles the edge order, and randomizes the choice among minimum-cardinality flow solutions. It also randomizes repair order and correction tie-breaking.

For a breakpoint graph with $p$ allowable edges, randomly permute secondary costs $r_e\in\{0,\ldots,p-1\}$ and assign the edge costs

$$
c_e=p^2+1+r_e.
$$

The total secondary cost is at most $p(p-1)/2$, so the minimum number of selected intervals remains the primary objective. This allows different optimal interval decompositions to be explored without increasing their cardinality merely to break ties.

### 4. Local binary matrices

For every non-leaf vertex $u$ of the labeled tree, construct a local binary matrix $A_u$ whose rows correspond to $u$ and its immediate children, and whose columns correspond to distinct mutations assigned to edges leaving $u$. The row corresponding to $u$ is zero, while a child's row records the mutations acquired on its incoming edge.

If $A_u$ already satisfies the perfect-phylogeny condition, no correction is needed.

### 5. Weighted greedy perfect-phylogeny correction

For each mutation column $c$ corresponding to an interval $[i_c,j_c]$, define its length and weight by

$$
\ell_c=j_c-i_c+1,\qquad w_c=\frac{1}{\ell_c^2}.
$$

Let $\mathrm{supp}(c)$ denote the set of local taxa containing mutation $c$. The greedy algorithm first retains a column of largest support without modification and partitions the taxa into those containing and not containing that mutation. At each subsequent step, select a remaining column $c$ and a current partition piece $P$ maximizing the weighted retained support:

$$
\max_{c,P}\frac{|\mathrm{supp}(c)\cap P|}{\ell_c^2}.
$$

Equivalently, the score of a candidate pair is

$$
s(c,P)=w_c|\mathrm{supp}(c)\cap P|.
$$

Ties favor larger retained support, then larger original support; any remaining ties can be randomized. The implementation uses exact rational arithmetic for score comparisons. After selecting a pair, all entries equal to one outside the selected piece are changed to zero. Thus, the corrected support is $\mathrm{supp}(c)\cap P$, and the problematic entries correspond to $\mathrm{supp}(c)\setminus P$. Replace $P$ by the following parts, omitting any empty part:

$$
P\cap\mathrm{supp}(c),\qquad P\setminus\mathrm{supp}(c).
$$

Remove $c$ from the set of remaining columns and repeat until all columns have been processed. Since each new corrected support lies within a single piece of the current partition, it is nested within or disjoint from each previously retained support. Consequently, the corrected matrix satisfies the perfect-phylogeny condition.

The inverse-square weighting prioritizes short mutations with large retained supports. Short intervals generally offer fewer alternative decompositions, so it is desirable to retain them before the partition becomes increasingly fragmented. For the same number of retained entries, a singleton interval receives a score 100 times that of an interval of length 10.

For example, consider three candidate pairs at a given iteration:

| Mutation | Interval length | Retained entries | Removed entries | Weighted retained support |
| --- | ---: | ---: | ---: | ---: |
| $c_1$ | 2 | 4 | 1 | **1.00** |
| $c_2$ | 5 | 6 | 1 | 0.24 |
| $c_3$ | 10 | 8 | 2 | 0.08 |

The algorithm selects $c_1$, since $4/2^2=1$ is the largest weighted retained support. Unlike minimizing weighted removed entries, this criterion rewards retaining short mutations early. It remains a heuristic and does not guarantee a minimum number of corrections or successful subsequent interval repairs.

### 6. Repair of problematic entries

The correction changes the interval sums associated with affected tree edges. To preserve the observed CNA differences, group all removed mutations associated with a given child taxon $v$. If $D_v$ is the set of these removed intervals and $\chi^\alpha$ denotes the binary vector for interval $\alpha$, compute

$$
x_v=\sum_{\alpha\in D_v}\chi^\alpha.
$$

Re-decompose $x_v$ using minimum-cost flow restricted to intervals not already reserved by the current labeling or earlier repairs. Replace the removed intervals with this new decomposition. Each new interval belongs to a single child in the local matrix, preserving the local perfect-phylogeny condition. The original edge difference $C_v-C_u$ is unchanged.

The reserved set retains initially used intervals, even if some are later removed. If a repair cannot be found, restart the entire labeling and repair procedure on the current tree, or sample a new tree once the restart budget is exhausted.

### 7. Global factorization and verification

Construct $B$ using one row for each distinct interval in the repaired tree. Construct $A$ by propagating mutations along root-to-taxon paths: a taxon inherits all mutations of its parent and gains the intervals assigned to its incoming edge.

Restore the original CNA row order and multiplicities in $A$, excluding any artificial root. The implementation verifies the factorization both before and after this restoration:

- $C=AB$ under ordinary matrix multiplication;
- $A$ is binary and satisfies the rooted perfect-phylogeny condition;
- $B$ is binary and every row is a distinct, nonempty consecutive-ones vector.

The first verified factorization is returned. If the search budget is exhausted, the algorithm reports failure rather than returning an invalid factorization.

## Synthetic data generation

The script includes functions to generate feasible instances with known ground truth.

```python
from cna_script_weighted_retention import (
    generate_perfect_phylogeny,
    generate_consecutive_ones,
    factorize_cna,
    verify_factorization,
)

n, m, k = 20, 40, 80
A_true = generate_perfect_phylogeny(n, m, seed=42)
B_true = generate_consecutive_ones(m, k, seed=43)
C = A_true @ B_true

result = factorize_cna(C, seed=44, max_trees=25, restarts=n)
if result.success:
    print(verify_factorization(C, result.A, result.B))
    print("Inferred mutations:", len(result.mutation_order))
    print("Active generating mutations:", A_true.any(axis=0).sum())
```

Here $m$ is the number of generating mutations, with $0\leq m\leq k(k+1)/2$ and $1\leq n\leq m+1$. The generator constructs a rooted tree with $m$ mutations and retains $n$ taxa including the root. The interval generator samples $m$ distinct nonempty intervals uniformly without replacement. Some generating mutations may become unobserved when taxa are removed. The inferred factorization need not coincide with the generating factorization because the decomposition may not be unique.

## Parameters

The principal interface is:

```python
factorize_cna(C, *, seed=None, max_trees=25, restarts=None,
              max_tree_draws=None, verbose=False)
```

| Parameter | Default | Description |
| --- | --- | --- |
| `C` | Required | Nonnegative integer CNA matrix. |
| `seed` | `None` | Seed for local random generators; set an integer for reproducible search. |
| `max_trees` | `25` | Maximum number of distinct trees attempted, including the initial minimum-cost tree. |
| `restarts` | `None` | Number of randomized restarts per tree, in addition to the initial deterministic attempt. `None` uses the number of original input rows. |
| `max_tree_draws` | `None` | Total limit on random tree draws (including duplicate samples). `None` uses `20 * max_trees`. |
| `verbose` | `False` | Print search progress and failure diagnostics. |

For direct execution, the command-line interface additionally accepts `--n`, `--m`, `--k` (defaults 20, 40, 80), `--seed` (default 42), `--max-trees`, `--restarts`, `--max-tree-draws`, `--verbose`, and `--print-matrices`. The CLI uses `seed` for generating $A$, `seed + 1` for generating $B$, and `seed + 2` for factorization.

## Output and diagnostics

`factorize_cna()` returns a `FactorizationResult` object.

| Attribute | Description |
| --- | --- |
| `success`, `message` | Outcome and explanatory message. |
| `A`, `B` | Verified factor matrices on success; otherwise `None`. |
| `mutation_order` | One-based inclusive interval labels in the same order as columns of `A` and rows of `B`. |
| `tree` | Successful repaired NetworkX arborescence, with interval labels and flow information on its edges. |
| `C_unique`, `row_map`, `added_root` | Preprocessed CNA matrix, mapping from original row indices, and artificial-root indicator. |
| `minimum_tree_cost`, `max_tree_cost`, `selected_tree_cost` | Initial minimum cost, twice-minimum bound, and successful tree's original graph cost. These are not necessarily the final number of distinct mutations. |
| `trees_tried`, `attempts` | Number of distinct trees and total labeling/repair attempts. |
| `failures`, `history` | Failure counts by stage and per-attempt diagnostic records (including seeds and failed edges when applicable). |
| `local_results` | Local matrices, corrected matrices, permutations, removed entries, and repairs for the successful tree. |
| `elapsed` | Total factorization runtime in seconds. |

Tree vertices and diagnostic edge endpoints index `C_unique`, not the original input matrix. To map original taxon `i` to its tree vertex, use `result.row_map[i]`.

For example, print the attempt history using standard Python:

```python
for attempt in result.history:
    print(attempt)
```

Or, optionally, install pandas and use `pd.DataFrame(result.history)` for tabular analysis.

## Limitations

This is a heuristic for exact factorization, not a complete decision procedure. A reported failure does not establish that no valid factorization exists. In particular:

- Only a bounded number of trees are considered, and trees costing more than twice the initial minimum are excluded.
- The randomized tree sampler is not uniform, and randomized flow costs do not guarantee enumeration of every minimum-cost decomposition or exploration of nonminimal decompositions.
- Mutation ownership and the conservative reserved-interval set may exclude otherwise feasible solutions. The tree search also uses observed CNA rows (plus the zero root) as vertices rather than explicitly searching over arbitrary unobserved ancestral states.
- The weighted retained-support criterion is greedy and does not guarantee a minimum number of removed entries or a feasible repair.
- The algorithm stops at the first verified factorization and does not guarantee minimum global mutation count or recovery of the generating phylogeny.

The main computational bottleneck is generally construction of the graph $G$: there are up to $O(n^2)$ candidate ordered pairs of taxa, each potentially requiring a flow computation on a breakpoint graph with $k+1$ vertices and $O(k^2)$ edges. Pruning and caching reduce the number and size of these computations in practice. The restart and tree budgets trade additional computation for opportunities to find a feasible factorization.
