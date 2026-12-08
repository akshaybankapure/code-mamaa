---
title: Sliding window pattern
description: Master the sliding window pattern, learn to spot its cues, apply the invariant, use a clean Python template, and solve classic interview problems in O(n) time.
track: dsa
updated: 2026-12-08
review: passed
---
The sliding window pattern replaces nested loops that examine every sub‑array or substring with a single pass that maintains a dynamic range. By expanding and shrinking a window over the input, you turn an O(n²) brute‑force scan into an O(n) solution while preserving the required property.

## How to recognise it
- The problem asks for the **longest**, **shortest**, **maximum**, **minimum**, or **count** of contiguous sub‑arrays/substrings that satisfy a numeric or combinatorial constraint (e.g., sum ≤ k, at most M distinct characters, product < X).
- Input is a **linear container** (array, list, string, or even a singly‑linked list) and the constraint can be evaluated incrementally as the window moves.
- The desired answer depends on **contiguous** elements, not arbitrary subsets; wording often includes “subarray”, “substring”, “continuous segment”, or “window”.
- The naïve description mentions “check every possible window” or “use two nested loops”. That is a red flag that a sliding window can improve the complexity.
- The constraint is **monotonic** with respect to window size: adding elements never makes a previously valid window invalid for “≤”‑type constraints, or removing elements never makes an invalid window become valid for “≥”‑type constraints. This monotonicity enables the shrink/expand logic.

## The core idea
Maintain two indices, `left` and `right`, that delimit the current window.  
**Convention:** we use a half‑open interval `[left, right)`, i.e., `left` is inclusive and `right` is exclusive.  
**Invariant:** At the start of each outer iteration the window is **valid** (it satisfies the problem’s constraint). When we move `right` one step we **expand** the window and update an auxiliary state (sum, frequency map, product, etc.). If the new window becomes invalid, we **shrink** by moving `left` forward until the window becomes valid again. Because each index only moves forward, the total number of pointer movements is bounded by `2 · n`, giving linear time.

The invariant can be expressed in two equivalent ways depending on the problem:

1. **Expand‑until‑invalid, then shrink** – useful for “maximum length while condition holds”.
2. **Shrink‑until‑valid, then record** – useful for “minimum length that satisfies condition”.

Both rely on the fact that the condition can be updated in O(1) when the window changes by a single element.

## Template
```python
def sliding_window(seq, is_valid):
    """
    seq: list, tuple, or string – the data to scan.
    is_valid: callable(state, left, right) -> bool.
        Returns True if the current window satisfies the problem's constraint.
        `state` must contain all information needed for the test (e.g., sum,
        frequency map, product, length, etc.).
    Returns the optimal value required by the problem (e.g., max length, min size).
    """
    left = 0
    best = None               # initialise according to problem (0, inf, etc.)
    state = {}                # holds aggregates such as sum, freq map, product

    for right in range(len(seq)):
        # ---------- expand ----------
        # Update state with the new element seq[right].
        # Example for a running sum:
        # state['sum'] = state.get('sum', 0) + seq[right]

        # ---------- shrink ----------
        # While the window violates the constraint, move left forward.
        while not is_valid(state, left, right + 1):   # right+1 because interval is [left, right+1)
            # Remove seq[left] from the state.
            # Example for sum:
            # state['sum'] -= seq[left]
            left += 1
            # If the window becomes empty, break to avoid infinite loop.
            if left > right:
                break

        # ---------- record ----------
        # Compute candidate answer from current window.
        # For a maximum‑length problem:
        # length = right - left + 1          # because right is inclusive here
        # best = max(best, length) if best is not None else length
        best = update_best(best, left, right, state)

    return best
```

**Variant notes**

- **Fixed‑size window** – replace the shrink loop with `if right - left + 1 == K: …; left += 1`. No auxiliary state beyond the aggregate needed for the fixed size.
- **Distinct‑count constraint** – store a `defaultdict(int)` in `state['freq']`; the validity test checks `len(state['freq']) <= M`.
- **Product constraint** – keep `state['prod']`; when shrinking, divide by `seq[left]`. Guard against zero by treating zeros as a reset (start a new window after a zero).
- **Maximum/minimum element** – maintain a monotonic deque of indices; the deque itself replaces `state` for the validity test.
- **Bitmask optimisation** – for small alphabets (e.g., lowercase letters) store a 26‑bit integer and update with bitwise OR/XOR; validity is a simple popcount test.

## Complexity
- **Time:** O(n). Each element is added to the window once when `right` advances and removed once when `left` advances. All updates to `state` are O(1) average, so the total work scales linearly with the input length.
- **Space:** O(m) where *m* is the size of the auxiliary structure. For pure numeric aggregates (sum, product) the space is O(1). For frequency‑based windows the space is O(distinct) ≤ O(n) in the worst case, but typically bounded by the constraint (e.g., at most M distinct values).

## Classic problems
1. **Maximum sum sub‑array with length ≤ K** – expand the window, keep a running sum, shrink when the window length exceeds K, and track the largest sum encountered.  
2. **Longest substring without repeating characters** – use a hashmap of last‑seen indices; when a duplicate appears, move `left` to one position after the previous occurrence, guaranteeing uniqueness inside the window.  
3. **Minimum size sub‑array with sum ≥ S** – expand until the cumulative sum reaches S, then shrink from the left while the sum stays ≥ S, updating the smallest length found.  
4. **Longest sub‑array with at most M distinct integers** – maintain a frequency map; while the distinct count exceeds M, shrink the window, recording the longest valid length.  
5. **Maximum number of vowels in any substring of length K** – fixed‑size window; update a vowel counter by adding the new character and subtracting the leaving one, keeping the maximum.  
6. **Shortest sub‑array with product less than X** – keep a running product; when product ≥ X, divide out `seq[left]` and advance `left` until the product falls below X, then record the window size.  
7. **Longest well‑formed parentheses substring** – treat '(' as +1 and ')' as –1; perform two passes (left‑to‑right and right‑to‑left) with counters, resetting when the balance becomes negative, and record the longest balanced span.  
8. **Maximum consecutive ones after flipping at most K zeros** – treat zeros as a cost; expand until the zero count exceeds K, then shrink while reducing the cost, tracking the longest window of effective ones.

## Common bugs
- **Off‑by‑one errors** – mixing inclusive (`right`) and exclusive (`right+1`) window definitions leads to mis‑counted lengths. Stick to a single convention (e.g., half‑open `[left, right)` and compute length as `right - left`).
- **Empty‑window return** – if the constraint is never satisfied, `best` may stay at its initial sentinel value. Guard by returning a problem‑specific default (e.g., 0 or -1) after the loop.
- **State not updated symmetrically** – forgetting to decrement a frequency count or divide the product when `left` moves creates stale data and incorrect validity checks.
- **Infinite shrink loop** – using `while not is_valid(state, left, right):` without guaranteeing that moving `left` will eventually make the window valid (e.g., when the constraint cannot be satisfied) leads to an endless loop. Add a break when `left > right`.
- **Mutable default arguments** – defining `state={}` as a default parameter in the function signature shares the same dictionary across calls; always initialise inside the function body.
- **Overflow with product windows** – Python’s built‑in integers have arbitrary precision, so overflow does not occur. Overflow only becomes an issue when using fixed‑size numeric types (e.g., NumPy int32) or external libraries; in those cases use logarithms or early termination when the product surpasses the threshold.

## Frequently asked questions

### When should I prefer a deque over a hashmap?
A deque is optimal when the problem asks for the **maximum or minimum value** inside the current window (e.g., sliding‑window maximum). The deque maintains a monotonic sequence of candidate indices, allowing O(1) amortised updates. A hashmap tracks frequencies but does not give order information, so it cannot answer min/max queries efficiently.

### How do I handle multiple simultaneous constraints?
Combine them into a single predicate passed to `is_valid`. Inside the shrink loop, update every piece of state (sum, distinct count, zero cost, etc.) before re‑evaluating the combined condition. The loop will continue until **all** constraints are satisfied, preserving linear complexity because each pointer still moves at most n steps.

### Can the sliding window be applied to non‑numeric data like characters or objects?
Absolutely. The state can be any structure that supports O(1) incremental updates: a `set` for uniqueness, a `Counter` for frequencies, a bitmask for fixed alphabets, or even a custom object that tracks hash collisions. The core invariant remains unchanged.

### What adjustments are needed for a singly‑linked list input?
Replace index arithmetic with node references. Keep two pointers, `left_node` and `right_node`, and move `right_node` forward in the outer loop. When shrinking, advance `left_node` and update the state accordingly. Because each node is visited at most twice, the time stays O(n) and the space stays O(1) apart from the auxiliary state.

### How does this procedural pattern relate to SQL window functions?
Both compute aggregates over a moving frame of rows. In SQL you would express the same logic with a **window frame clause** (e.g., `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`). The sliding‑window algorithm is the imperative counterpart, and the two share similar step‑wise behavior when the frame moves one row at a time, although actual SQL implementations may have different underlying complexities.

### Is the sliding window pattern useful for problems that are not strictly “contiguous”?
If the problem can be reformulated so that the optimal solution always lies in a contiguous segment, the pattern applies. For many “subsequence” problems the optimal answer may be non‑contiguous, in which case a different technique (dynamic programming, greedy selection) is required. The key test is whether the constraint is **prefix‑monotone** with respect to adding or removing the most recent element.
