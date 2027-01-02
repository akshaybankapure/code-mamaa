---
title: Fenwick tree (Binary Indexed Tree) usage
description: Learn how Fenwick trees (Binary Indexed Trees) enable O(log n) prefix sums, point updates, and range queries with a clear Python template and...
track: dsa
updated: 2027-01-01
review: passed
---
Fenwick trees turn naïve O(n) prefix‑sum or update loops into logarithmic‑time operations, making range‑sum and point‑update problems scalable for large arrays.

## How to recognise it
- The problem asks for many **prefix sums**, **range sum queries**, or **point updates** on a mutable array.
- Constraints include `n` up to 10⁵ – 10⁶ and up to 10⁵ – 10⁶ queries, ruling out O(n) per query.
- Queries are online (interleaved updates and reads) rather than offline batch processing.
- The operation is **associative** (addition) and **invertible** (subtracting two prefix sums gives a range sum).
- No need for arbitrary range modifications (otherwise a segment tree with lazy propagation may be required).

## The core idea
A Fenwick tree stores cumulative information in a compact form using the binary representation of indices.  
For any index `i` (1‑based), `tree[i]` holds the sum of the original array elements in the interval `(i - LSB(i), i]`, where `LSB(i) = i & -i`.  
The invariant: the sum of `tree` entries visited by repeatedly clearing the lowest set bit of an index equals the prefix sum up to that index. Updating an element adds the delta to all `tree` cells whose intervals contain the index, which are reached by repeatedly adding the LSB.

## Template
```python
class FenwickTree:
    """Fenwick (Binary Indexed) Tree for sum queries."""
    def __init__(self, size: int):
        # 1‑based internal array; extra slot simplifies index math
        self.n = size
        self.bit = [0] * (size + 1)

    def build(self, arr):
        """Optional O(n) build from a zero‑based list."""
        for i, val in enumerate(arr, 1):
            self.bit[i] += val
            j = i + (i & -i)
            if j <= self.n:
                self.bit[j] += self.bit[i]

    def _add(self, idx: int, delta: int):
        """Add delta to element at 1‑based index idx."""
        while idx <= self.n:
            self.bit[idx] += delta
            idx += idx & -idx

    def point_update(self, pos: int, new_val: int):
        """Replace arr[pos] (0‑based) with new_val."""
        # compute current value via prefix diff
        cur = self.prefix_sum(pos) - self.prefix_sum(pos - 1)
        self._add(pos + 1, new_val - cur)

    def prefix_sum(self, idx: int) -> int:
        """Return sum of arr[0..idx] (0‑based). idx < 0 yields 0."""
        if idx < 0:
            return 0
        s = 0
        i = idx + 1          # convert to 1‑based
        while i:
            s += self.bit[i]
            i -= i & -i
        return s

    def range_sum(self, l: int, r: int) -> int:
        """Sum of arr[l..r] inclusive, 0‑based."""
        return self.prefix_sum(r) - self.prefix_sum(l - 1)
```
*Variants*:  
- **Range add, point query** – store differences instead of sums and flip the direction of updates.  
- **Maximum / minimum** – a BIT can support *prefix* max/min queries with point updates by replacing `+=` with `max` (or `min`) and initializing with the appropriate identity. It cannot answer arbitrary range max/min queries via subtraction because `max`/`min` are not invertible.  
- **Modulo arithmetic** – perform updates and queries modulo a prime, useful for combinatorial counts.

## Complexity
- **Build**: O(n) when using the linear‑time `build` method; otherwise O(n log n) by inserting each element.  
- **Point update**: O(log n) – each iteration jumps to the next index that includes the updated position.  
- **Prefix / range sum**: O(log n) – the loop climbs the tree by clearing the lowest set bit.  
- **Space**: O(n) for the internal `bit` array; no recursion or auxiliary structures.

The logarithmic bound stems from the fact that the number of set bits in any index ≤ log₂ n, and each loop step removes one set bit.

## Classic problems
1. **Dynamic range sum queries** – maintain an array with interleaved updates and sum queries; Fenwick gives O(log n) per operation.  
2. **Inversion count** – process elements from right to left, using a Fenwick to count how many smaller values have already appeared.  
3. **K‑th order statistic in a multiset** – store frequencies in a Fenwick; binary‑search on the prefix sum to locate the k‑th element.  
4. **Number of subarrays with sum ≤ K** – transform prefix sums into a Fenwick of compressed values and query counts of earlier prefixes ≤ current‑K.  
5. **Range update, point query** – store the difference array in a Fenwick; a point query becomes a prefix sum of differences.  
6. **2‑D prefix sum queries** – build a Fenwick tree of Fenwick trees (or a 2‑D BIT) to support rectangle sum updates/queries.  
7. **Online median of a sliding window** – maintain two Fenwick trees for lower and upper halves of the window’s value frequencies; each slide updates both trees in O(log U) where U is the value range.  
8. **Dynamic connectivity on a line** – treat intervals as additive contributions and query coverage at points via a Fenwick.

## Common bugs
- **Off‑by‑one**: The internal structure is 1‑based; forgetting to offset input indices causes wrong ranges.  
- **Negative indices** in `prefix_sum`; guard with `if idx < 0: return 0`.  
- **Using mutable default arguments** for the `bit` list – always initialise inside `__init__`.  
- **Overflow** when storing large sums in languages without big integers; in Python this is safe, but in C++/Java use 64‑bit.  
- **Incorrect build**: forgetting the propagation step `bit[j] += bit[i]` leads to O(n log n) build and wrong values.  
- **Mixing 0‑based and 1‑based in binary‑search on prefix sums** – ensure the search uses the same indexing as the tree.

## Frequently asked questions

### How does a Fenwick tree differ from a segment tree?
A Fenwick tree stores prefix‑aggregated intervals implicitly using binary index tricks, yielding a smaller constant factor and O(n) memory. Segment trees keep an explicit binary tree, supporting arbitrary range updates (with lazy propagation) and non‑invertible operations more naturally, but at higher space and code complexity.

### Can a Fenwick tree handle non‑commutative operations?
Only if the operation is associative and has an invertible prefix (e.g., addition). Non‑invertible operations (like string concatenation) break the prefix‑sum invariant, so a segment tree is required.

### When should I choose a 2‑D BIT over a 2‑D segment tree?
Use a 2‑D BIT when the grid is modest in size (e.g., ≤ 10³ × 10³) or when one dimension is small and you need only point updates with rectangle‑sum queries. It is simpler and uses O(n m) memory, which becomes prohibitive for dimensions as large as 10⁵ each. A 2‑D segment tree adds a logarithmic factor per dimension and is preferable for larger or more complex update patterns.

### Is it possible to compress values for a Fenwick tree?
Yes. When the array values lie in a large range (e.g., up to 10⁹) but only `m` distinct values appear, coordinate‑compress them to `[1..m]` and build the BIT on the compressed indices. This is common in order‑statistic and inversion‑count problems.

### How do I perform a binary search on the prefix sums stored in a BIT?
Iteratively test bits from the highest power of two ≤ n. Keep a running index `pos` and accumulated sum `curr`. If `curr + bit[pos + step] < target`, add `step` to `pos` and `bit[pos]` to `curr`. After the loop, `pos + 1` is the smallest index with prefix sum ≥ target. This technique yields O(log n) k‑th order queries.
