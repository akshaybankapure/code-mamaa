---
title: Dynamic programming on intervals
description: Learn interval dynamic programming, recognise patterns, and implement optimal solutions for matrix chain multiplication, optimal BST, and longest...
track: dsa
updated: 2027-01-01
review: passed
---
Interval DP solves problems where the optimal solution for a whole range depends on optimal solutions of its sub‑ranges. By exploiting the overlapping sub‑problems and optimal sub‑structure on contiguous intervals, a naïve exponential recursion collapses to a polynomial‑time DP.

## How to recognise it
- The input is a sequence (array, string, list of matrices) and the answer is defined over a **contiguous segment** `[l, r]`.
- The recurrence combines results of **two non‑overlapping sub‑intervals** that together form the current interval.
- The cost/score of an interval depends on the **boundary elements** (e.g., ends of a string, first and last matrix) or on a **choice of a pivot** inside the interval.
- Brute‑force description mentions “try every possible split point” or “choose a root for each sub‑tree”.
- Constraints allow `n` up to a few hundred or a thousand, making `O(n³)` feasible but `O(2ⁿ)` impossible.

## The core idea
Define `dp[l][r]` as the optimal value for the interval that starts at index `l` and ends at `r` (inclusive). The invariant is:

> For any `l ≤ r`, `dp[l][r]` stores the optimum achievable for that exact sub‑interval, assuming all decisions inside the interval are optimal.

The transition enumerates every possible split point `k` (`l ≤ k < r`) that separates the interval into `[l, k]` and `[k+1, r]`. The cost contributed by the split is computed from the problem‑specific formula (e.g., multiplication cost, tree weight, palindrome match). The recurrence is:

```
dp[l][r] = min_{k in [l, r)} ( dp[l][k] + dp[k+1][r] + cost(l, k, r) )
```

or `max` depending on the objective. Because each sub‑interval is strictly smaller, filling the table in increasing interval length guarantees that required sub‑problems are already solved.

## Template
```python
def interval_dp(values):
    """
    Generic interval DP template.
    values: list or string of length n
    Returns dp table and the optimal value for the whole interval.
    """
    n = len(values)
    # dp[l][r] is defined for 0 <= l <= r < n
    dp = [[0] * n for _ in range(n)]

    INF = float('inf')          # large number for minimisation
    # base case: intervals of length 1
    for i in range(n):
        dp[i][i] = base_case(values, i)

    # consider intervals of increasing length
    for length in range(2, n + 1):          # length = r - l + 1
        for l in range(0, n - length + 1):
            r = l + length - 1
            best = INF   # initialise for minimisation
            for k in range(l, r):          # split point
                left  = dp[l][k]
                right = dp[k + 1][r]
                cur   = combine(left, right, values, l, k, r)
                if cur < best:
                    best = cur
            dp[l][r] = best
    return dp, dp[0][n - 1]

# ---- problem‑specific helpers ---------------------------------
def base_case(values, i):
    """Return cost for a single element interval."""
    # e.g., 0 for matrix chain, frequency for optimal BST, 1 for palindrome
    return 0

def combine(left, right, values, l, k, r):
    """Merge two sub‑interval results and add split cost."""
    # Example for matrix chain multiplication:
    #   dim[l] * dim[k+1] * dim[r+1] + left + right
    raise NotImplementedError
```

*Variants*:  
- **Maximum** instead of minimum → initialise `best = -INF` (where `INF = float('inf')`) and use `if cur > best`.  
- **Reconstruction** → store the split `k` that gave `best` in a separate `opt[l][r]` table and backtrack.  
- **Circular intervals** (e.g., burst balloons) → duplicate the array and run DP on length `n` windows.

## Complexity
The three nested loops give `O(n³)` time: `n` choices for interval length, `n` start positions, and up to `n` split points. Space is `O(n²)` for the DP table. This is optimal for most classic interval DP problems unless additional structure (monotonicity, quadrangle inequality) allows speed‑ups such as **Knuth optimisation** ([link](/library/dsa-patterns/knuth-optimisation-dp-speedup/)), which reduces the inner loop to `O(1)` and overall time to `O(n²)`.

## Classic problems
1. **Matrix Chain Multiplication** – Given dimensions `d0…dn`, choose parenthesisation to minimise scalar multiplications. The split cost is `d[l] * d[k+1] * d[r+1]`.
2. **Optimal Binary Search Tree** – With search frequencies for keys `k1…kn`, build a BST minimising expected search cost. Cost of a split adds the sum of frequencies in the interval to both sub‑trees.
3. **Longest Palindromic Subsequence** – For a string, find the longest subsequence that reads the same forwards and backwards. If `s[l]==s[r]`, `dp[l][r]=dp[l+1][r-1]+2`; otherwise take the max of dropping either end.
4. **Burst Balloons** – Each balloon has a value; bursting at position `i` yields `val[left]*val[i]*val[right]`. DP on intervals computes maximum coins.
5. **Stone Merging** – Merge adjacent piles with cost equal to sum of piles; DP finds minimal total cost. The interval cost is the sum of stones in `[l, r]`.
6. **Remove Boxes / Candy Crush** – Removing a contiguous block of equal colour gives points proportional to `k²`. DP tracks extra same‑colour boxes attached to the left side of the interval.
7. **Palindrome Partitioning Minimum Cuts** – Minimum cuts to split a string into palindromes. `dp[l][r]` stores the fewest cuts; split cost is `1 + dp[l][k] + dp[k+1][r]` when the two halves are palindromes.
8. **Circular DP for Maximum Score** – Problems like “maximum coins from a circular arrangement” are handled by duplicating the array and applying the interval DP on every length‑`n` window.

## Common bugs
- **Off‑by‑one in indices**: Remember that `dp[l][r]` includes both ends; length is `r - l + 1`. The split loop must stop at `r-1`.
- **Uninitialised base cases**: Forgetting to set `dp[i][i]` leads to using default zero where a non‑zero base is required (e.g., palindrome length 1 should be 1).
- **Mutable default arguments**: If you store reconstruction data in a list of lists, avoid using a mutable default in a helper function.
- **Integer overflow in languages without big ints**: Multiplication cost in matrix chain can exceed 32‑bit; use Python’s arbitrary precision or 64‑bit integers.
- **Incorrect cost aggregation**: For optimal BST the sum of frequencies must be recomputed or pre‑computed with a prefix sum; omitting it yields wrong results.

## Frequently asked questions

### How does interval DP differ from classic 1‑D DP?
Classic DP usually works on a prefix or suffix (`dp[i]` depends on earlier indices). Interval DP works on any contiguous segment, requiring a two‑dimensional table because the sub‑problem is defined by both left and right boundaries.

### When can I reduce the `O(n³)` DP to `O(n²)`?
If the optimal split point `k` for `dp[l][r]` is monotonic with respect to `l` and `r` (the **quadrangle inequality**), Knuth optimisation applies. Many cost functions that are additive and satisfy the convexity property (e.g., optimal BST, stone merging) qualify.

### Do I need to store the whole `dp` table for reconstruction?
Only the split indices (`opt[l][r]`) are needed to rebuild the solution. You can keep the numeric table for computation and a parallel table of splits, or store both in a tuple.

### Can interval DP handle circular structures?
Yes. Duplicate the sequence (`values = values * 2`) and run DP on intervals of length `n`. The answer is the best value among all `dp[i][i+n-1]` for `0 ≤ i < n`.

### How does this pattern relate to tree DP?
A binary tree can be seen as a hierarchy of intervals when the nodes are ordered by an inorder traversal. Optimal BST is a direct example where the DP on intervals corresponds to DP on the tree structure.

### Is memoisation with recursion interchangeable with the bottom‑up table?
Conceptually yes; a top‑down recursion with `@lru_cache` will compute the same sub‑problems. However, bottom‑up avoids recursion depth limits and often has lower constant factors, which matters in interview settings.
