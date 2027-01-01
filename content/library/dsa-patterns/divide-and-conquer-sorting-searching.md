---
title: Divide‑and‑conquer for sorting and searching
description: Learn the divide‑and‑conquer pattern, recognise its signals, apply merge sort, quicksort and BST traversal, and avoid common pitfalls in coding interviews.
track: dsa
updated: 2027-01-01
review: flagged
---
Divide‑and‑conquer repeatedly splits a problem into independent sub‑problems, solves each recursively, and merges the results. This transforms naïve exponential or quadratic approaches into logarithmic‑factor algorithms such as merge sort, quicksort, and balanced binary‑search‑tree traversals.

## How to recognise it
- The statement mentions “sorted”, “ordered”, “balanced”, or “search in a range”.
- Input size is large (≥ 10⁵) and a naïve O(n²) or O(2ⁿ) solution would time out.
- The problem can be expressed as “process the left half and the right half independently”.
- You are asked to combine results from two disjoint subsets (e.g., count inversions, find kth smallest).
- Recursion depth of log n is hinted, or the solution space can be represented as a binary tree.

## The core idea
The invariant is that each recursive call works on a *contiguous* segment that is a correct sub‑problem of the original. After solving the left and right segments, a *merge* step restores the global property (sorted order, correct count, balanced tree). Because the sub‑problems are independent, their costs add, giving the recurrence `T(n) = 2·T(n/2) + O(n)` for merge‑type algorithms, which solves to `O(n log n)`.

## Template
```python
def divide_conquer(arr, lo, hi):
    """
    Generic divide‑and‑conquer skeleton.
    arr : list to be processed in‑place or read‑only
    lo, hi : inclusive lower bound, exclusive upper bound
    Returns whatever the problem asks for (sorted list, count, etc.).
    """
    # base case: segment small enough to solve directly
    if hi - lo <= 1:                     # 0 or 1 element
        return base_result(arr, lo, hi)

    # split point – usually the midpoint
    mid = lo + (hi - lo) // 2

    # solve left and right independently
    left_res  = divide_conquer(arr, lo, mid)
    right_res = divide_conquer(arr, mid, hi)

    # combine the two results
    return merge(left_res, right_res, arr, lo, mid, hi)


# ----------------------------------------------------------------------
# Variant 1 – Merge sort (stable sorting)
def merge_sort(arr):
    def base_result(a, l, r):
        return a[l:r]                     # copy the slice

    def merge(left, right, a, l, m, r):
        i = j = 0
        merged = []
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i]); i += 1
            else:
                merged.append(right[j]); j += 1
        merged.extend(left[i:]); merged.extend(right[j:])
        a[l:r] = merged                     # write back
        return merged

    divide_conquer(arr, 0, len(arr))
    return arr


# ----------------------------------------------------------------------
# Variant 2 – Quicksort (in‑place, average O(n log n))
def quicksort(arr):
    def base_result(a, l, r):
        return None                         # nothing to do

    def merge(_, __, a, l, m, r):
        # partition around a pivot (here we use Lomuto scheme)
        pivot = a[r-1]
        i = l
        for j in range(l, r-1):
            if a[j] < pivot:
                a[i], a[j] = a[j], a[i]
                i += 1
        a[i], a[r-1] = a[r-1], a[i]
        # recurse on the two sides; the merge step is just the partition
        divide_conquer(a, l, i)      # left part
        divide_conquer(a, i+1, r)    # right part
        return None

    divide_conquer(arr, 0, len(arr))
    return arr


# ----------------------------------------------------------------------
# Variant 3 – BST inorder traversal (produces sorted order)
class Node:
    def __init__(self, val, left=None, right=None):
        self.val, self.left, self.right = val, left, right

def inorder(root):
    def helper(node):
        if not node:
            return []
        left  = helper(node.left)
        right = helper(node.right)
        return left + [node.val] + right
    return helper(root)
```
*Each variant keeps the same split‑solve‑merge skeleton; only the `base_result` and `merge` functions differ.*

## Complexity
- **Time**: The recurrence `T(n) = 2·T(n/2) + O(n)` solves to `O(n log n)` for merge sort and balanced quicksort. In the worst case quicksort degrades to `O(n²)` when the pivot choice yields highly unbalanced splits; randomised pivot selection restores the expected `O(n log n)`.
- **Space**: Merge sort needs `O(n)` auxiliary array for merging; quicksort can be in‑place with `O(log n)` call‑stack space (average) or `O(n)` in the worst case. BST traversal uses `O(h)` stack space, where `h` is tree height (log n for balanced trees).

The logarithmic depth comes from repeatedly halving the problem size; the linear work at each level stems from merging or partitioning.

## Classic problems
1. **Sorting an array** – merge sort and quicksort are the textbook solutions; the key is to split the array and merge in linear time.
2. **Counting inversions** – after sorting halves, count cross‑inversions while merging; the divide‑and‑conquer invariant guarantees each inversion is counted exactly once.
3. **K‑th smallest element** – quickselect partitions the array and recurses only on the side containing the k‑th element, yielding expected `O(n)` time.
4. **Closest pair of points in 2‑D** – divide the plane, solve recursively, then merge by scanning a strip of width `2·δ`; this reduces the naïve `O(n²)` to `O(n log n)`.
5. **Range query on a static array** – build a segment tree (a divide‑and‑conquer structure) where each node stores aggregated information for its interval; queries run in `O(log n)`.
6. **Maximum subarray sum (Kadane’s divide‑and‑conquer version)** – compute left‑max, right‑max, and crossing‑max; the recurrence yields `O(n log n)`.
7. **Balanced BST construction from sorted data** – recursively pick the middle element as root, building left/right subtrees; results in a height‑balanced tree.
8. **Matrix multiplication (Strassen’s algorithm)** – split each matrix into quadrants, recursively multiply, and combine; reduces the exponent from 3 to ~2.81.

## Common bugs
- **Off‑by‑one** in slice boundaries (`hi` exclusive vs inclusive) leads to infinite recursion or missed elements.
- **Incorrect base case**: forgetting the `hi - lo <= 1` guard for empty sub‑arrays causes stack overflow.
- **Mutating shared structures** during merge (e.g., overwriting `arr` before the right half is read) produces wrong results.
- **Unbalanced recursion** in quicksort when pivot selection is deterministic on already sorted input; use random pivot or median‑of‑three.
- **Assuming stability**: quicksort as shown is not stable; if stability is required, switch to merge sort or a stable partition scheme.

## Frequently asked questions

### How does divide‑and‑conquer differ from dynamic programming?
Divide‑and‑conquer solves independent sub‑problems and merges their results, while dynamic programming solves overlapping sub‑problems and stores intermediate results to avoid recomputation. The former typically has a `T(n) = a·T(n/b) + f(n)` recurrence; the latter often follows a `T(n) = Σ T(sub) + O(1)` with memoisation.

### When should I prefer quicksort over merge sort in an interview?
If the problem asks for an in‑place sort with limited extra memory, quicksort is the natural choice. Mention the expected `O(n log n)` time and `O(log n)` stack usage, and discuss randomised pivot selection to avoid the worst‑case.

### Can I use divide‑and‑conquer on non‑array data structures?
Yes. Binary‑search‑tree traversals, segment trees, and divide‑and‑conquer on graphs (e.g., finding bridges) all rely on recursively processing disjoint sub‑structures. The invariant changes from “segment is sorted” to “sub‑tree satisfies BST property” or “segment stores correct aggregate”.

### How does the merge step stay linear?
During merging we advance two pointers, each moving at most the length of its half. No element is examined more than once, so the work is proportional to the combined size `n`. This linear merge is analogous to the two‑pointer technique described in [/library/dsa-patterns/two-pointer-technique-array-problems/](/library/dsa-patterns/two-pointer-technique-array-problems/).

### Is it safe to implement divide‑and‑conquer recursively in Python for n ≈ 10⁶?
Python’s default recursion limit (~1000) will overflow for deep recursions. Either increase the limit with `sys.setrecursionlimit`, convert the recursion to an explicit stack, or choose an iterative algorithm (e.g., heap sort) when `n` is very large.

### How does divide‑and‑conquer relate to the binary search on answer space pattern?
Both split the search space logarithmically, but binary search on answer space works on a monotonic predicate rather than on data elements. The underlying principle—reducing the problem size by half each step—is shared, and you can often combine the two, for example by binary searching the optimal pivot value in quickselect.
