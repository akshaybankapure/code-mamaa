---
title: Backtracking template for combinatorial search
description: Learn the backtracking template for combinatorial search, recognise pruning opportunities, implement state restoration, and apply it to N‑Queens, subset‑sum...
track: dsa
updated: 2027-01-01
review: passed
---
Backtracking systematically explores a search space by making a series of choices, undoing each choice (backtrack) when it leads to a dead‑end. By pruning infeasible branches early and restoring state efficiently, exponential brute‑force enumeration becomes tractable for many combinatorial problems.

## How to recognise it
- The problem asks for **all** or **any** configuration that satisfies a set of constraints (e.g., placing N queens, selecting a subset that sums to a target, generating permutations).
- Input size is modest (typically *n* ≤ 20‑30) but the naïve solution would be O(kⁿ) for some branching factor *k*.
- Constraints can be expressed **incrementally**: after adding one element you can test whether the partial solution is still viable.
- The solution space forms a **tree** where each level corresponds to a decision (choose element i, place queen in row i, etc.).
- The statement mentions “no two … conflict”, “exact sum”, or “unique ordering”, hinting at a feasibility check that can be performed locally.

## The core idea
Backtracking maintains a **partial solution** `state` that satisfies all constraints up to the current depth. The invariant is:

> At depth *d*, `state` is a valid prefix of some complete solution.

When extending `state` with a candidate, we test the **local feasibility**. If the test fails, we prune the entire subtree rooted at that candidate. After exploring a child, we **undo** the modification (restore the previous `state`) before trying the next candidate. This restoration guarantees that each recursive call works with a clean copy of the prefix, preserving the invariant.

## Template
```python
def backtrack(depth, state):
    """
    depth: current level in the decision tree (0‑based)
    state: mutable structure representing the partial solution
    """
    if is_complete(state, depth):
        output(state)                 # record or return a solution
        return

    for cand in candidates(state, depth):
        if not feasible(state, cand, depth):
            continue                  # prune this branch

        # ---- make choice ----
        apply(state, cand, depth)     # mutate state to include cand

        backtrack(depth + 1, state)   # recurse

        # ---- undo choice ----
        revert(state, cand, depth)    # restore state to previous prefix
```

**Variant notes**  
- *N‑Queens*: `state` is a list of column indices; `feasible` checks column and diagonal conflicts.  
- *Subset‑sum*: `state` holds the current sum; `apply` adds the candidate value, `revert` subtracts it.  
- *Permutations*: `state` is a list of chosen indices; `candidates` are the unused elements, and `revert` swaps back.

## Complexity
- **Time**: O(b^d) in the worst case, where *b* is the average branching factor and *d* the depth (often *n*). Pruning reduces the effective branching factor dramatically; for N‑Queens the number of explored nodes is far smaller than n! (empirically much lower, though no simple closed‑form bound like O(n · log n) is known).  
- **Space**: O(d) for the recursion stack plus the mutable `state` (usually O(n)). No additional exponential storage is required because solutions are emitted on the fly.

The reason backtracking is efficient is that each node is visited at most once, and infeasible subtrees are never expanded.

## Classic problems
1. **N‑Queens** – place N queens on an N×N board so that no two share a row, column, or diagonal. The key is to prune any column that conflicts with previously placed queens.
2. **Subset Sum / Partition** – choose a subset whose sum equals a target. Early termination when the running sum exceeds the target cuts the search space.
3. **Permutation Generation** – list all orderings of a collection. Swapping in‑place and back‑swapping avoids extra copies.
4. **Combination Sum** – find all unique combinations that add to a target, allowing repeated use of candidates. Sorting candidates enables early break when the remaining target is smaller.
5. **Sudoku Solver** – fill a 9×9 grid respecting row, column, and 3×3 box constraints. Selecting the cell with the fewest legal digits (minimum‑remaining‑value heuristic) yields strong pruning.
6. **Word Break / Sentence Formation** – split a string into dictionary words. Memoising dead‑ends (a form of pruning) prevents repeated work; see also the [depth-first search traversal patterns](/library/dsa-patterns/depth-first-search-traversal-patterns/).
7. **Knight’s Tour** – move a knight to visit every board square exactly once. Warnsdorff’s rule (choose the move with fewest onward moves) is a heuristic that dramatically reduces backtracking depth.
8. **All‑Possible‑Parentheses** – generate well‑formed parentheses strings of length 2n. The invariant is the count of open versus close brackets; pruning occurs when closes exceed opens.

## Common bugs
- **Off‑by‑one in depth checks** – forgetting that depth starts at 0 leads to missing the base case or accessing out‑of‑range indices.
- **Mutable shared state** – using a global list without proper revert can leak changes across branches; always undo in the reverse order of apply.
- **Incorrect feasibility test** – testing only after the full depth rather than locally causes exponential blow‑up.
- **Missing candidate ordering** – for problems that rely on sorted candidates (e.g., Combination Sum), failing to sort leads to duplicate solutions or missed pruning.
- **Stack overflow** – Python recursion limit may be hit for n > 1000; switch to an explicit stack or increase `sys.setrecursionlimit`.

## Frequently asked questions

### How does backtracking differ from brute‑force recursion?
Brute‑force explores every leaf of the decision tree, while backtracking inserts a feasibility check after each choice. If the check fails, the entire subtree is discarded, reducing the number of leaves examined.

### When should I prefer iterative over recursive backtracking?
If the recursion depth can exceed Python’s default limit (≈1000) or if you need fine‑grained control over the call stack (e.g., to pause/resume search), an explicit stack loop mimics the recursive template and avoids stack overflow.

### Can I combine backtracking with other patterns like two‑pointer or sliding window?
Yes. For example, in the “subset sum with sorted array” problem you can prune using two‑pointer bounds inside the feasibility test. However, the core search still follows the backtracking template.

### How do I avoid generating duplicate solutions?
Common techniques are: (1) sort the input and skip candidates equal to the previous one when they appear at the same depth, (2) use a `used` boolean array for permutations, and (3) enforce an ordering constraint (e.g., always pick candidates with index ≥ last chosen).

### Is memoisation compatible with backtracking?
Memoisation (caching dead‑ends) can be layered on top of backtracking to avoid re‑exploring identical sub‑states, especially in subset‑sum or word‑break problems. The cache stores the tuple `(depth, state_signature)` that led to failure.

### When is backtracking not the right tool?
If the problem admits a polynomial‑time algorithm (e.g., via dynamic programming, greedy, or graph algorithms) or if the search space is too large for any pruning to be effective, backtracking will be slower than the optimal approach. In such cases, consider patterns like [binary search on answer space](/library/dsa-patterns/binary-search-on-answer-space/) or [dynamic programming on intervals](/library/dsa-patterns/dynamic-programming-on-intervals/).
