---
title: Segment tree with lazy propagation
description: Learn the segment tree with lazy propagation pattern, recognise interval problems, implement a clean Python template and master range queries, point...
track: dsa
updated: 2027-01-01
review: passed
---
Segment trees with lazy propagation turn naïve O(N·Q) interval updates and queries into O(log N) operations, enabling fast solutions for large‑scale range‑based problems.

## How to recognise it
- The input is an array or sequence on which you must support many **range queries** (sum, min, max, gcd, etc.).
- Updates affect **continuous intervals** (add a value to every element in \[l, r\], set all to a constant, etc.).
- Constraints: N ≈ 10⁵ – 10⁶, Q ≈ 10⁵ – 10⁶, making O(N·Q) brute force impossible.
- Queries and updates are interleaved; offline processing (e.g., Mo’s algorithm) is either too slow or disallowed.
- The operation is **associative** (or can be expressed as a monoid) so that results from sub‑segments can be combined.

## The core idea
A segment tree stores, at each node, the aggregate information for its interval.  
The **invariant**: for any node covering interval \[L, R\], the stored value equals the correct aggregate of the current array values in that interval, *provided* that any pending lazy tags on the node’s ancestors have been applied to the node before it is accessed.  

Lazy propagation defers updates: when an update fully covers a node’s interval, we modify the node’s aggregate directly and store a *lazy tag* describing the pending operation for its children. The tag is pushed down only when a child is visited later (during a query or a partial update). This preserves the invariant while keeping each operation logarithmic.

## Template
```python
class LazySegTree:
    """Segment tree with lazy propagation for range add / range sum.
    Change combine, apply, and lazy_merge for other monoids."""
    def __init__(self, data):
        n = len(data)
        self.N = 1
        while self.N < n:          # power of two
            self.N <<= 1
        self.size = self.N << 1
        self.tree = [0] * self.size          # aggregates
        self.lazy = [0] * self.size          # pending adds
        # build leaves
        self.tree[self.N:self.N + n] = data
        for i in range(self.N - 1, 0, -1):
            self.tree[i] = self.tree[i << 1] + self.tree[i << 1 | 1]

    def _apply(self, idx, length, val):
        """Apply lazy value `val` to node `idx` covering `length` elements."""
        self.tree[idx] += val * length
        if idx < self.N:                     # not a leaf
            self.lazy[idx] += val

    def _push(self, idx, length):
        """Push pending updates from node `idx` to its children."""
        if self.lazy[idx]:
            half = length // 2
            self._apply(idx << 1, half, self.lazy[idx])
            self._apply(idx << 1 | 1, half, self.lazy[idx])
            self.lazy[idx] = 0

    def _range_update(self, l, r, val, idx, left, right):
        if r <= left or right <= l:          # no overlap
            return
        if l <= left and right <= r:         # total cover
            self._apply(idx, right - left, val)
            return
        self._push(idx, right - left)
        mid = (left + right) // 2
        self._range_update(l, r, val, idx << 1, left, mid)
        self._range_update(l, r, val, idx << 1 | 1, mid, right)
        self.tree[idx] = self.tree[idx << 1] + self.tree[idx << 1 | 1]

    def range_add(self, l, r, val):
        """Add `val` to every element in [l, r)."""
        self._range_update(l, r, val, 1, 0, self.N)

    def _range_query(self, l, r, idx, left, right):
        if r <= left or right <= l:
            return 0                         # identity for sum
        if l <= left and right <= r:
            return self.tree[idx]
        self._push(idx, right - left)
        mid = (left + right) // 2
        return (self._range_query(l, r, idx << 1, left, mid) +
                self._range_query(l, r, idx << 1 | 1, mid, right))

    def range_sum(self, l, r):
        """Return sum of elements in [l, r)."""
        return self._range_query(l, r, 1, 0, self.N)
```
*Variants*: replace `+`/`*` with `min`/`max` for range min/max, store `gcd` for range GCD, or keep a pair `(sum, min)` for combined queries; adjust `_apply` and the identity return accordingly.

## Complexity
- Building: O(N) time, O(N) space.
- Each `range_add` or `range_sum`: O(log N) because the recursion visits at most two nodes per tree level.
- The lazy tag ensures that each node’s pending update is propagated at most once per level, so the total work per operation stays O(log N). Consequently, the amortised cost per operation over a long sequence remains logarithmic.

## Classic problems
1. **Range addition, range sum query** – the textbook use‑case; the lazy tag stores the pending increment.
2. **Range assignment, range minimum query** – lazy tag holds a “set‑to” value and a flag; combine uses `min`.
3. **Counting sub‑arrays with bounded sum** – transform to prefix sums and use a segment tree to query how many prefixes fall in a target interval after each update.
4. **Dynamic connectivity on a line** – treat each edge as an interval; updates toggle connectivity, queries ask if two points share the same component.
5. **Maximum sub‑array sum with point updates** – store for each node the total sum, best prefix, best suffix, and best sub‑array; merging follows the classic Kadane‑style combination.
6. **Interval stabbing queries** – given many intervals, support adding/removing intervals and querying how many cover a point; lazy propagation handles bulk additions.
7. **Range XOR update, point query** – lazy tag stores XOR value; query walks down applying pending XORs.
8. **2‑D rectangle sum with point updates** – build a segment tree of segment trees (or use a Fenwick tree); each inner tree uses lazy propagation for column‑wise range updates.

## Common bugs
- **Off‑by‑one on half‑open intervals** – the template uses `[l, r)` consistently; mixing inclusive bounds leads to missed elements.
- **Forgot to push before recursing** – accessing children without propagating pending tags yields stale aggregates.
- **Incorrect identity value** – using `0` for min or `inf` for max breaks the combine step.
- **Length mis‑calculation** – `_apply` must multiply the lazy value by the exact number of elements the node covers; using `right‑left` after a push can be wrong if the node is not a leaf.
- **Mutating input data after building** – the tree does not track external list changes; always modify through the tree methods.

## Frequently asked questions

### How does lazy propagation differ from a Fenwick tree?
A Fenwick tree (Binary Indexed Tree) supports point updates and prefix queries in O(log N) but cannot efficiently handle arbitrary range updates without additional tricks. Lazy segment trees natively support both range updates and range queries, at the cost of higher constant factors and more memory.

### Can I store multiple aggregates (e.g., sum and min) in the same tree?
Yes. Each node can hold a tuple `(sum, min)`. The combine step returns `(left.sum + right.sum, min(left.min, right.min))`. Lazy tags must be designed to update both components consistently.

### What if the update operation is not additive (e.g., set to max of current and X)?
Lazy propagation works for any **associative** operation that can be composed. For a “set‑to‑max” update, the tag must store the pending maximum and the apply step updates the node’s value to `max(node, tag)`. The tag composition is also a max.

### How deep can the recursion go, and is recursion safe in Python?
The recursion depth equals the height of the tree, `⌈log₂ N⌉`. For N up to 10⁶ this is ≤ 20, well within Python’s default recursion limit. If you prefer an iterative implementation, you can replace the recursive helpers with explicit stacks.

### When should I prefer a segment tree over a divide‑and‑conquer approach?
Divide‑and‑conquer (e.g., offline queries sorted by Mo’s algorithm) can achieve O((N+Q)√N) for static arrays but struggles with online updates. If updates are interleaved or the query count is large, a lazy segment tree gives guaranteed O(log N) per operation, which is asymptotically better.

### Is it possible to compress coordinates for large index ranges?
Yes. If the array size is huge but only O(Q) distinct positions are ever referenced, map each used index to a compact coordinate and build the tree on that compressed domain. The lazy logic remains unchanged.
