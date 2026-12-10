"""Randomized CNA factorization: C = A @ B.

A is a rooted binary perfect-phylogeny matrix; B has distinct, nonempty
consecutive-ones rows. Intervals use 1-based inclusive coordinates.

Dependencies: numpy, networkx.  Import factorize_cna() to use your own C.
The executable example generates a synthetic feasible instance.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
import argparse
import random
import time

import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------
# Input validation and synthetic data
# ---------------------------------------------------------------------------


def _integer_array(x, ndim, name):
    """Validate before casting, so fractional values cannot be truncated."""
    x = np.asarray(x)
    if x.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions.")
    if x.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real integers.")
    if x.dtype.kind == "f":
        if (not np.all(np.isfinite(x)) or np.any(x != np.trunc(x))
                or np.any(x >= 2**63) or np.any(x < -2**63)):
            raise ValueError(f"{name} must contain finite int64-valued integers.")
    elif x.dtype.kind == "u" and np.any(x > np.iinfo(np.int64).max):
        raise ValueError(f"{name} contains integers outside int64 range.")
    return x.astype(np.int64, copy=False)


def generate_perfect_phylogeny(n, m, seed=None):
    """Generate n observed taxa from a rooted tree with m mutations."""
    if m < 0 or not 1 <= n <= m + 1:
        raise ValueError("Require m >= 0 and 1 <= n <= m + 1.")
    rng = random.Random(seed)
    A = np.zeros((m + 1, m), dtype=np.int64)
    for j in range(m):
        parent = rng.randrange(j + 1)
        A[j + 1] = A[parent]
        A[j + 1, j] = 1
    keep = [0] + sorted(rng.sample(range(1, m + 1), n - 1))
    return A[keep]


def generate_consecutive_ones(m, k, seed=None):
    """Generate m distinct, nonempty intervals on k genomic regions."""
    if k < 1 or not 0 <= m <= k * (k + 1) // 2:
        raise ValueError("Require k >= 1 and 0 <= m <= k(k+1)/2.")
    rng = random.Random(seed)
    intervals = [(i, j) for i in range(k) for j in range(i + 1, k + 1)]
    B = np.zeros((m, k), dtype=np.int64)
    for r, (i, j) in enumerate(rng.sample(intervals, m)):
        B[r, i:j] = 1
    return B


def prepare_C(C):
    """Deduplicate taxa, insert a zero root if absent, retain inverse mapping."""
    C = _integer_array(C, 2, "C")
    if C.shape[0] == 0 or C.shape[1] == 0 or np.any(C < 0):
        raise ValueError("C must be a nonempty, nonnegative integer matrix.")
    added_root = not np.any(np.all(C == 0, axis=1))
    augmented = np.vstack((C, np.zeros((1, C.shape[1]), dtype=np.int64))) if added_root else C
    unique, inverse = np.unique(augmented, axis=0, return_inverse=True)
    # np.unique sorts lexicographically, so the zero vector is row 0.
    return C, unique, inverse.ravel()[:len(C)], added_root


# ---------------------------------------------------------------------------
# Breakpoint graphs and minimum-cost interval decompositions
# ---------------------------------------------------------------------------


def discrete_derivative(x):
    x = _integer_array(x, 1, "x")
    if len(x) == 0:
        return np.zeros(1, dtype=np.int64)
    return np.concatenate(([x[0]], np.diff(x), [-x[-1]]))


def _positive_runs(x):
    """Return maximal positive runs as zero-based half-open index pairs."""
    positive = np.asarray(x) > 0
    d = np.diff(np.r_[False, positive, False].astype(np.int8))
    return zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))


def minimum_interval_flow(x, *, forbidden=(), rng=None):
    """Return (number of intervals, sparse flow, intervals), or None.

    Only unit-capacity intervals contained in positive runs of x are created.
    Forbidden intervals are omitted. With rng, random secondary edge costs
    break ties, while the primary minimum-number-of-intervals objective is
    preserved exactly. This samples alternative optima, not uniformly.
    """
    x = _integer_array(x, 1, "x")
    if np.any(x < 0):
        return None
    if not np.any(x):
        return 0, {}, []

    forbidden = set(forbidden)
    d = discrete_derivative(x)
    H = nx.DiGraph()
    H.add_nodes_from((i + 1, {"demand": -int(v)}) for i, v in enumerate(d))

    edges = []
    for start, stop in _positive_runs(x):
        for i in range(int(start) + 1, int(stop) + 1):
            for j in range(i + 1, int(stop) + 2):
                if (i, j - 1) not in forbidden:
                    edges.append((i, j))

    if rng is None:
        H.add_edges_from((i, j, {"capacity": 1, "weight": 1}) for i, j in edges)
    else:
        rng.shuffle(edges)
        q = len(edges)
        # Total secondary cost is <= q(q-1)/2, strictly below scale.
        scale = q * q + 1
        H.add_edges_from((i, j, {"capacity": 1, "weight": scale + rank})
                         for rank, (i, j) in enumerate(edges))

    try:
        flow = nx.min_cost_flow(H)
    except nx.NetworkXUnfeasible:
        return None
    used = {(i, j): int(flow[i][j]) for i, j in H.edges() if flow[i][j] > 0}
    mutations = sorted((i, j - 1) for i, j in used)
    return len(mutations), used, mutations


def minimum_interval_cost(x):
    """Minimum number of distinct intervals in an unrestricted decomposition."""
    x = _integer_array(x, 1, "x")
    if np.any(x < 0):
        return None
    if np.all(x <= 1):
        return sum(1 for _ in _positive_runs(x))
    result = minimum_interval_flow(x)
    return None if result is None else result[0]


def minimum_allowed_interval_flow(x, source, mutation_owner, rng=None):
    forbidden = {alpha for alpha, owner in mutation_owner.items() if owner != source}
    return minimum_interval_flow(x, forbidden=forbidden, rng=rng)


def minimum_unused_interval_flow(x, U, rng=None):
    return minimum_interval_flow(x, forbidden=U, rng=rng)


# ---------------------------------------------------------------------------
# Directed graph and bounded-cost randomized spanning arborescences
# ---------------------------------------------------------------------------


def build_graph(C):
    """Create G on distinct nonnegative rows of C, including the zero root."""
    C = _integer_array(C, 2, "C")
    if not len(C) or not C.shape[1] or np.any(C < 0):
        raise ValueError("C must be nonempty and nonnegative.")
    if len(np.unique(C, axis=0)) != len(C):
        raise ValueError("Deduplicate C first (or use factorize_cna).")
    G = nx.DiGraph()
    G.add_nodes_from(range(len(C)))
    cache = {}
    for v in range(len(C)):
        for u in range(len(C)):
            if u == v or np.any(C[u] > C[v]):
                continue
            difference = C[v] - C[u]
            key = tuple(difference)
            if key not in cache:
                cache[key] = minimum_interval_cost(difference)
            cost = cache[key]
            if cost is not None:
                G.add_edge(u, v, weight=cost)
    return G


def _incoming_choices(G):
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("G must be a DAG; use distinct CNA rows.")
    roots = [v for v in G if G.in_degree(v) == 0]
    if len(roots) != 1:
        raise ValueError("G must have exactly one vertex with indegree zero.")
    root = roots[0]
    choices = {v: sorted(((u, int(data["weight"]))
                         for u, _, data in G.in_edges(v, data=True)),
                        key=lambda item: (item[1], item[0]))
               for v in G if v != root}
    return root, choices


def tree_cost(T):
    return sum(int(data["weight"]) for _, _, data in T.edges(data=True))


def minimum_cost_spanning_tree(G):
    """On a DAG, the cheapest incoming edge at each nonroot vertex is optimal."""
    root, choices = _incoming_choices(G)
    T = nx.DiGraph()
    T.add_nodes_from(G.nodes())
    for v, options in choices.items():
        u, cost = options[0]
        T.add_edge(u, v, weight=cost)
    T.graph["root"] = root
    return T


def random_rooted_spanning_tree(G, max_cost, rng=None, *, incoming=None):
    """Sample a tree directly from G, without using any preceding tree.

    Reserve the sum of minimum incoming costs for all unassigned vertices.
    Choose a random vertex order and a random affordable parent for each.
    The resulting tree always satisfies tree_cost(T) <= max_cost. The
    distribution is not uniform over all bounded-cost trees.
    """
    rng = rng if rng is not None else random.Random()
    root, choices = _incoming_choices(G) if incoming is None else incoming
    minimum = sum(options[0][1] for options in choices.values())
    slack = max_cost - minimum
    if slack < 0:
        raise ValueError("The tree cost bound is below the minimum tree cost.")
    vertices = list(choices)
    rng.shuffle(vertices)
    T = nx.DiGraph()
    T.add_nodes_from(G.nodes())
    for v in vertices:
        options = choices[v]
        base = options[0][1]
        affordable = [(u, cost) for u, cost in options if cost - base <= slack]
        u, cost = rng.choice(affordable)
        T.add_edge(u, v, weight=cost)
        slack -= cost - base
    T.graph["root"] = root
    return T


def _tree_signature(T):
    return frozenset(T.edges())


# ---------------------------------------------------------------------------
# Mutation labeling and local perfect-phylogeny correction
# ---------------------------------------------------------------------------


class HeuristicFailure(Exception):
    def __init__(self, stage, message, edge=None):
        super().__init__(message)
        self.stage = stage
        self.edge = edge


def compute_mutation_labels(T, C, rng=None):
    """Fresh ownership per attempt. Random restarts shuffle all tree edges."""
    labeled_T = T.copy()
    mutation_owner = {}
    edges = sorted(T.edges(), key=lambda e: (T.edges[e]["weight"], e))
    if rng is not None:
        rng.shuffle(edges)
    for a, b in edges:
        result = minimum_allowed_interval_flow(C[b] - C[a], a, mutation_owner, rng)
        if result is None:
            raise HeuristicFailure("mutation_labeling", "No allowed interval decomposition.", (a, b))
        cost, flow, mutations = result
        labeled_T[a][b].update(mutation_cost=cost, flow=flow, mutations=mutations)
        mutation_owner.update({alpha: a for alpha in mutations})
    labeled_T.graph["mutation_owner"] = mutation_owner
    return labeled_T


def build_local_binary_matrices(labeled_T, C):
    local_matrices = {}
    k = C.shape[1]
    for a in labeled_T:
        children = sorted(labeled_T.successors(a))
        if not children:
            continue
        taxa = [a] + children
        mutations = sorted({alpha for b in children for alpha in labeled_T[a][b]["mutations"]})
        index = {alpha: j for j, alpha in enumerate(mutations)}
        A = np.zeros((len(taxa), len(mutations)), dtype=np.int64)
        vectors = np.zeros((len(mutations), k), dtype=np.int64)
        for j, (start, end) in enumerate(mutations):
            vectors[j, start - 1:end] = 1
        for r, b in enumerate(children, 1):
            for alpha in labeled_T[a][b]["mutations"]:
                A[r, index[alpha]] = 1
        local_matrices[a] = dict(matrix=A, taxa=taxa, mutations=mutations,
                                 mutation_vectors=vectors)
    return local_matrices


def is_perfect_phylogeny_matrix(A):
    try:
        A = _integer_array(A, 2, "A")
    except ValueError:
        return False
    if np.any((A != 0) & (A != 1)):
        return False
    supports = [set(np.flatnonzero(A[:, j])) for j in range(A.shape[1])]
    for i, S in enumerate(supports):
        for T in supports[i + 1:]:
            if S & T and not (S <= T or T <= S):
                return False
    return True


def is_consecutive_ones_matrix(B):
    try:
        B = _integer_array(B, 2, "B")
    except ValueError:
        return False
    if np.any((B != 0) & (B != 1)):
        return False
    return all(not len(s := np.flatnonzero(row)) or s[-1] - s[0] + 1 == len(s)
               for row in B)


def canonicalize_greedy(A, mutations=None, rng=None):
    """Weighted 1-to-0 correction of local binary matrices.

    Retain the original largest-support first step, then choose (c, P)
    maximizing |supp(c) intersect P| / length(c)^2. Among equal weighted
    scores, favor larger retained support, then larger original support;
    remaining ties may be randomized.
    If mutations is omitted, all lengths are 1 (unweighted correction).
    Returns corrected matrix, original row/column permutations, removals.
    """
    A = _integer_array(A, 2, "A")
    if np.any((A != 0) & (A != 1)):
        raise ValueError("A must be binary.")
    n, m = A.shape
    lengths = [1] * m if mutations is None else [j - i + 1 for i, j in mutations]
    if len(lengths) != m or any(length < 1 for length in lengths):
        raise ValueError("Provide one valid interval per mutation column.")
    if n == 0 or m == 0 or is_perfect_phylogeny_matrix(A):
        return A.copy(), list(range(n)), list(range(m)), []

    weights = [Fraction(1, int(length)**2) for length in lengths]
    supports = [set(np.flatnonzero(A[:, c])) for c in range(m)]
    remaining = list(range(m))
    # Keep the first mutation unchanged, as in the original algorithm.
    if rng is not None:
        rng.shuffle(remaining)
    first = max(remaining, key=lambda c: len(supports[c]))
    remaining.remove(first)
    order = [first]
    corrected = A.copy()
    problems = []
    pieces = [p for p in (sorted(supports[first]),
                          sorted(set(range(n)) - supports[first])) if p]
    while remaining:
        candidates = []
        best_key = None
        for p, piece in enumerate(pieces):
            for c in remaining:
                retained = len(supports[c].intersection(piece))
                # Negate the score because the selection loop minimizes keys.
                key = (-weights[c] * retained, -retained, -len(supports[c]))
                if best_key is None or key < best_key:
                    best_key = key
                    candidates = [(p, c)]
                elif key == best_key:
                    candidates.append((p, c))
        p, c = rng.choice(candidates) if rng is not None else min(candidates)
        piece = pieces[p]
        removed = supports[c] - set(piece)
        for r in sorted(removed):
            corrected[r, c] = 0
            problems.append((r, c))
        inside = [r for r in piece if r in supports[c]]
        outside = [r for r in piece if r not in supports[c]]
        pieces[p:p + 1] = [part for part in (inside, outside) if part]
        order.append(c)
        remaining.remove(c)
    row_order = [r for piece in pieces for r in piece]
    return corrected[np.ix_(row_order, order)], row_order, order, problems


def recompute_problematic_entries(local_info, problems, U, rng=None, *, source=None):
    """Replace all removed mutations for a taxon together, as originally."""
    used = set(U)
    grouped = defaultdict(list)
    for r, c in problems:
        grouped[r].append(c)
    rows = sorted(grouped)
    if rng is not None:
        rng.shuffle(rows)
    repairs = {}
    for r in rows:
        columns = grouped[r]
        target = local_info["mutation_vectors"][columns].sum(axis=0)
        taxon = local_info["taxa"][r]
        result = minimum_unused_interval_flow(target, used, rng)
        if result is None:
            raise HeuristicFailure("greedy_repair", "No unused interval decomposition for removed mutations.",
                                   (source, taxon))
        cost, flow, mutations = result
        repairs[taxon] = dict(local_row=r,
                              old_mutations=[local_info["mutations"][c] for c in columns],
                              target=target, replacement_cost=cost, flow=flow,
                              new_mutations=mutations)
        used.update(mutations)
    return repairs, used


def apply_greedy_repairs(labeled_T, C, rng=None):
    repaired_T = labeled_T.copy()
    local_matrices = build_local_binary_matrices(labeled_T, C)
    U = {alpha for _, _, data in repaired_T.edges(data=True) for alpha in data["mutations"]}
    local_results = {}
    nodes = sorted(local_matrices)
    if rng is not None:
        rng.shuffle(nodes)
    for a in nodes:
        info = local_matrices[a]
        A_prime, rows, cols, problems = canonicalize_greedy(info["matrix"], info["mutations"], rng)
        repairs, U = recompute_problematic_entries(info, problems, U, rng, source=a)
        for b, repair in repairs.items():
            data = repaired_T[a][b]
            removed = set(repair["old_mutations"])
            mutations = sorted([alpha for alpha in data["mutations"] if alpha not in removed]
                               + repair["new_mutations"])
            data.update(mutations=mutations, mutation_cost=len(mutations),
                        flow={(i, j + 1): 1 for i, j in mutations})
        local_results[a] = dict(A=info["matrix"], A_prime=A_prime,
                                row_order=rows, column_order=cols, problems=problems,
                                repairs=repairs)
    # Distinguish the reserved set U from mutations actually in the final tree.
    owners = {alpha: a for a, _, data in repaired_T.edges(data=True) for alpha in data["mutations"]}
    repaired_T.graph.update(mutation_owner=owners, used_mutations=set(owners), reserved_mutations=U)
    return repaired_T, local_results, U


# ---------------------------------------------------------------------------
# Global reconstruction and verification
# ---------------------------------------------------------------------------


def build_global_factorization(repaired_T, C):
    n, k = C.shape
    roots = [v for v in repaired_T if repaired_T.in_degree(v) == 0]
    if len(roots) != 1 or not nx.is_arborescence(repaired_T) or set(repaired_T) != set(range(n)):
        raise HeuristicFailure("reconstruction", "Expected an arborescence on every taxon.")
    root = roots[0]
    if np.any(C[root]):
        raise HeuristicFailure("reconstruction", "Root CNA vector is not zero.")
    order = sorted({alpha for _, _, data in repaired_T.edges(data=True) for alpha in data["mutations"]})
    index = {alpha: j for j, alpha in enumerate(order)}
    A = np.zeros((n, len(order)), dtype=np.int64)
    B = np.zeros((len(order), k), dtype=np.int64)
    for j, (start, end) in enumerate(order):
        B[j, start - 1:end] = 1
    for v in nx.topological_sort(repaired_T):
        if v == root:
            continue
        parent = next(repaired_T.predecessors(v))
        A[v] = A[parent]
        for alpha in repaired_T[parent][v]["mutations"]:
            A[v, index[alpha]] = 1
    return A, B, order


def verify_factorization(C, A, B):
    return (A.shape[0] == C.shape[0] and B.shape[1] == C.shape[1]
            and A.shape[1] == B.shape[0] and np.array_equal(A @ B, C)
            and is_perfect_phylogeny_matrix(A) and is_consecutive_ones_matrix(B)
            and np.all(np.any(B != 0, axis=1))
            and len(np.unique(B, axis=0)) == B.shape[0])


@dataclass
class FactorizationResult:
    success: bool = False
    A: np.ndarray | None = None
    B: np.ndarray | None = None
    mutation_order: list = field(default_factory=list)
    tree: nx.DiGraph | None = None
    local_results: dict = field(default_factory=dict)
    C_unique: np.ndarray | None = None
    row_map: np.ndarray | None = None
    added_root: bool = False
    minimum_tree_cost: int | None = None
    max_tree_cost: int | None = None
    selected_tree_cost: int | None = None
    trees_tried: int = 0
    attempts: int = 0
    failures: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    message: str = ""
    elapsed: float = 0.0


def factorize_cna(C, *, seed=None, max_trees=25, restarts=None, max_tree_draws=None,
                  verbose=False):
    """Attempt a valid factorization; stop at the first verified success.

    1. Try the minimum-cost rooted spanning tree.
    2. On each tree, try a deterministic labeling/repair and then up to n
       randomized restarts (n = number of original input rows).
    3. If all attempts fail, sample another distinct tree directly from G,
       with cost at most twice the minimum tree cost.
    4. Stop at max_trees distinct trees, or max_tree_draws random samples.

    max_trees includes the minimum-cost tree. Random draws of a previously
    tried tree are skipped. max_tree_draws defaults to 20 * max_trees.
    Set restarts to override n. A returned failure is not an infeasibility
    certificate. Tree nodes index C_unique, while returned A indexes C.
    """
    if max_trees < 1 or (restarts is not None and restarts < 0):
        raise ValueError("Require max_trees >= 1 and restarts >= 0.")
    max_tree_draws = 20 * max_trees if max_tree_draws is None else max_tree_draws
    if max_tree_draws < 0:
        raise ValueError("max_tree_draws must be nonnegative.")
    start = time.perf_counter()
    C, unique, inverse, added_root = prepare_C(C)
    restarts = len(C) if restarts is None else restarts
    rng = random.Random(seed)
    result = FactorizationResult(C_unique=unique, row_map=inverse, added_root=added_root)
    failures = Counter()

    def finish(message):
        result.message = message
        result.failures = dict(failures)
        result.elapsed = time.perf_counter() - start
        if verbose:
            print(f"{message} ({result.elapsed:.3f} seconds)")
        return result

    G = build_graph(unique)
    try:
        initial = minimum_cost_spanning_tree(G)
    except ValueError as exc:
        failures["graph_construction"] += 1
        return finish(f"No rooted spanning tree in G: {exc}")
    incoming = _incoming_choices(G)
    result.minimum_tree_cost = tree_cost(initial)
    result.max_tree_cost = 2 * result.minimum_tree_cost
    seen = set()
    draws = 0
    T = initial

    while True:
        seen.add(_tree_signature(T))
        result.trees_tried += 1
        cost = tree_cost(T)
        if verbose:
            print(f"Tree {result.trees_tried}/{max_trees}: cost {cost} "
                  f"(maximum {result.max_tree_cost})")
        for attempt in range(restarts + 1):
            result.attempts += 1
            # Independent sub-seeds make the randomized attempts reproducible.
            attempt_seed = None if attempt == 0 else rng.getrandbits(64)
            attempt_rng = None if attempt_seed is None else random.Random(attempt_seed)
            record = dict(tree=result.trees_tried, tree_cost=cost, restart=attempt,
                          seed=attempt_seed)
            try:
                labeled = compute_mutation_labels(T, unique, attempt_rng)
                repaired, local_results, _ = apply_greedy_repairs(labeled, unique, attempt_rng)
                A_unique, B, mutations = build_global_factorization(repaired, unique)
                A = A_unique[inverse]
                if not verify_factorization(unique, A_unique, B) or not verify_factorization(C, A, B):
                    raise HeuristicFailure("verification", "Final factorization failed validation.")
            except HeuristicFailure as exc:
                failures[exc.stage] += 1
                record.update(status="failure", stage=exc.stage, edge=exc.edge, message=str(exc))
                result.history.append(record)
                if verbose:
                    print(f"  Attempt {attempt + 1}/{restarts + 1}: {exc.stage}; "
                          f"edge={exc.edge}; {exc}")
                continue
            record.update(status="success", mutations=len(mutations))
            result.history.append(record)
            result.success = True
            result.A, result.B = A, B
            result.tree, result.local_results = repaired, local_results
            result.mutation_order = mutations
            result.selected_tree_cost = cost
            return finish("SUCCESS: verified C = A @ B with distinct intervals and a perfect phylogeny.")

        if result.trees_tried >= max_trees:
            return finish("FAIL: distinct-tree budget exhausted; feasibility is undetermined.")
        # An independent draw uses G and the fixed minimum-cost bound only.
        # Previously attempted trees are used solely to discard duplicates.
        while draws < max_tree_draws:
            draws += 1
            candidate = random_rooted_spanning_tree(G, result.max_tree_cost, rng, incoming=incoming)
            if _tree_signature(candidate) not in seen:
                T = candidate
                break
        else:
            return finish("FAIL: random-tree draw budget exhausted; feasibility is undetermined.")


# ---------------------------------------------------------------------------
# Executable synthetic example
# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--m", type=int, default=40)
    parser.add_argument("--k", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-trees", type=int, default=25)
    parser.add_argument("--restarts", type=int, default=None, help="Default: n restarts per tree.")
    parser.add_argument("--max-tree-draws", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--print-matrices", action="store_true")
    args = parser.parse_args(argv)
    A_true = generate_perfect_phylogeny(args.n, args.m, seed=args.seed)
    B_true = generate_consecutive_ones(args.m, args.k, seed=args.seed + 1)
    C = A_true @ B_true
    result = factorize_cna(C, seed=args.seed + 2, max_trees=args.max_trees,
                           restarts=args.restarts, max_tree_draws=args.max_tree_draws,
                           verbose=args.verbose)
    if not args.verbose:
        print(result.message)
    print(f"Trees tried: {result.trees_tried}; labeling/repair attempts: {result.attempts}")
    print(f"Minimum tree cost: {result.minimum_tree_cost}; cost bound: {result.max_tree_cost}")
    print(f"Selected tree cost: {result.selected_tree_cost}")
    print(f"Failure counts: {result.failures}; elapsed: {result.elapsed:.3f}s")
    if result.success:
        print(f"Inferred distinct mutations: {len(result.mutation_order)}")
        print(f"Active generating mutations: {np.count_nonzero(A_true.any(axis=0))}")
        if args.print_matrices:
            print("C =\n", C, "\nA =\n", result.A, "\nB =\n", result.B,
                  "\nMutation intervals =\n", result.mutation_order)
    return result


if __name__ == "__main__":
    main()
