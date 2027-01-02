---
title: Knuth optimisation for DP speedup
description: Learn how Knuth optimisation speeds up interval DP using quadrangle inequality and monotonicity, with a Python template and interview‑ready examples.
track: dsa
updated: 2027-01-01
review: flagged
---
Knuth optimisation turns a naïve `O(n³)` interval DP into an `O(n²)` solution by exploiting structural properties of the cost function. It is especially useful for optimal merge patterns and other problems where the optimal split point moves monotonically.

## How to recognise it
- DP state is defined on an interval `[l, r]` and recurrence chooses a split `k` between `l` and `r`.  
- The naïve recurrence is `dp[l][r] = min_{k∈[l,r)} (dp[l][k] + dp[k+1][r] + C(l,r))`.  
- The cost function `C(l,r)` satisfies the **quadrangle inequality**: `C(a,c) + C(b,d) ≤ C(a,d) + C(b,c)` for `a ≤ b ≤ c ≤ d`.  
- The optimal split index `opt[l][r]` is **monotone**: `opt[l][r‑1] ≤ opt[l][r] ≤ opt[l+1][r]`.  
- Input size is up to a few thousand (so `O(n²)` is acceptable) and a brute‑force `O(n³)` would time out.  

## The core idea
Knuth proved that if the quadrangle inequality and monotonicity hold, the optimal split for `[l, r]` lies between the optimal splits of the two neighbouring intervals: `opt[l][r‑1] ≤ opt[l][r] ≤ opt[l+1][r]`.  
By restricting the search for `k` to this narrowed window, each DP cell can be filled in amortised constant time, yielding an overall `O(n²)` algorithm. This invariant is the only reason the optimisation is correct; violating it invalidates the speed‑up.

## Template
```python
def knuth_dp(cost):
    """
    cost[i][j] : cost of merging interval [i, j] (i <= j)
    Returns dp[i][j] = minimum total cost for interval [i, j].
    Assumes quadrangle inequality and monotonicity hold.
    """
    n = len(cost)
    dp = [[0] * n for _ in range(n)]
    opt = [[0] * n for _ in range(n)]

    # base: intervals of length 1 have zero cost, opt = i
    for i in range(n):
        opt[i][i] = i

    # increasing interval length
    for length in range(2, n + 1):
        for l in range(0, n - length + 1):
            r = l + length - 1
            # search range limited by monotonicity
            start = opt[l][r - 1]
            end   = opt[l + 1][r] if l + 1 <= r else r
            best = float('inf')
            best_k = start
            for k in range(start, end + 1):
                cur = dp[l][k] + dp[k + 1][r] + cost[l][r]
                if cur < best:
                    best = cur
                    best_k = k
            dp[l][r] = best
            opt[l][r] = best_k
    return dp
```
*Variants*:  
- If the cost depends on the size of the interval (e.g., `C(l,r)=sum[l..r]`), pre‑compute prefix sums and use `cost[l][r]=prefix[r+1]-prefix[l]`.  
- For circular arrangements, duplicate the array and run the DP on each possible start, keeping the minimum.  

## Complexity
- **Time**: `O(n²)` – each of the `n²/2` interval states scans at most the width of its monotone window, which amortises to constant work per state.  
- **Space**: `O(n²)` for the `dp` and `opt` tables; can be reduced to `O(n)` if only the previous length is needed and the problem permits in‑place updates.  

## Classic problems
1. **Optimal binary search tree** – minimise expected search cost given key probabilities; the cost function is the sum of frequencies, satisfying quadrangle inequality.  
2. **Matrix chain multiplication** – minimise scalar multiplications; the cost of multiplying a chain is additive, and optimal split indices are monotone.  
3. **Optimal merge pattern / Huffman‑like merging of sorted lists** – merging `k` files with given sizes; total cost equals sum of merged sizes, which obeys the required inequalities.  
4. **Stone merging (Stone Game VII variant)** – repeatedly merge adjacent piles; the cost is the sum of pile weights, leading to monotone optimal splits.  
5. **DP on convex polygons (minimum triangulation)** – weight of a triangle is a function of its three vertices; quadrangle inequality holds for many geometric weight definitions.  
6. **File concatenation with compression overhead** – similar to optimal merge but with an extra fixed overhead per merge; still respects the monotone property.  
7. **Batch processing with setup time** – schedule jobs in batches where batch cost is a convex function of total processing time; optimal batch boundaries move monotonically.  
8. **Optimal prefix code with limited alphabet size** – extension of Huffman where arity > 2; DP on intervals benefits from Knuth optimisation when the arity cost is convex.  

## Common bugs
- **Off‑by‑one in window bounds** – `opt[l+1][r]` is undefined for `l+1 > r`; guard with a conditional or initialise `opt` correctly.  
- **Mutating the `cost` matrix** – never modify `cost` inside the loops; it must remain read‑only to preserve the quadrangle property.  
- **Incorrect base cases** – forgetting to set `dp[i][i]=0` or `opt[i][i]=i` leads to wrong search ranges.  
- **Assuming monotonicity without proof** – applying the template to a cost that violates the quadrangle inequality yields incorrect results and may increase runtime to `O(n³)`.  
- **Memory blow‑up** – for `n > 5000`, `O(n²)` space may exceed limits; consider rolling arrays or sparse representation.  

## Frequently asked questions

### What exactly is the quadrangle inequality and why does it matter?
It states `C(a,c) + C(b,d) ≤ C(a,d) + C(b,c)` for any `a ≤ b ≤ c ≤ d`. This inequality guarantees that merging larger intervals does not create a cheaper split than merging smaller, nested intervals, which underpins the monotone behaviour of optimal split points.

### How can I verify monotonicity for a new cost function?
Compute `opt[l][r]` for small `n` using the naïve `O(n³)` DP and check that `opt[l][r‑1] ≤ opt[l][r] ≤ opt[l+1][r]` holds for all feasible `l, r`. If it holds empirically and the cost is convex or additive, the property is likely true.

### Can Knuth optimisation be combined with other DP speed‑ups?
Yes. For example, after applying Knuth, you can still use prefix sums to evaluate `C(l,r)` in `O(1)`, or integrate a **divide‑and‑conquer** optimisation when the monotone property is weaker (the so‑called “Aliens trick”).

### What if the interval DP has a non‑additive cost, like `max` instead of `sum`?
`max` does not satisfy the quadrangle inequality, so Knuth optimisation is not applicable. In such cases, consider **monotonic queue** or **segment tree** tricks instead.

### Is the `opt` table always necessary for the final answer?
No. `opt` is only needed to restrict the search range. If you only need the optimal value, you can discard `opt` after computing each length, but you must keep the current window bounds somewhere.  

---  

*Related patterns*: see the [dynamic programming on intervals](/library/dsa-patterns/dynamic-programming-on-intervals/) page for other interval‑DP techniques, and the [divide‑and‑conquer sorting and searching](/library/dsa-patterns/divide-and-conquer-sorting-searching/) guide for alternative `O(n log n)` DP optimisations.
