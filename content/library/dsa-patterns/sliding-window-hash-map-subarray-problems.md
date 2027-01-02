---
title: Sliding window with hash map for subarray problems
description: Master the sliding‑window‑with‑hash‑map technique for subarray and substring challenges, learn to spot it, apply a robust template, and avoid typical mistakes.
track: dsa
updated: 2027-01-01
review: passed
---
The sliding‑window‑with‑hash‑map pattern merges a moving window over a linear structure with a frequency map (or set) that records how many times each element appears inside the window. By expanding the right edge until the required condition is broken and then shrinking the left edge while updating the map, a naïve O(n²) enumeration of all subarrays collapses to an O(n) linear‑time solution that works for arrays and strings alike.

## How to recognise it
- The task asks for the *longest* or *shortest* **contiguous** subarray/substring that satisfies a count‑based rule (e.g., “no repeats”, “≤ k distinct”, “frequency of any element ≤ m”).  
- Input size is on the order of 10⁵ – 10⁶, making quadratic enumeration infeasible.  
- The constraint can be expressed purely in terms of element frequencies inside the window (e.g., `freq[x] ≤ 1` or `distinct ≤ K`).  
- Keywords such as “window”, “subarray”, “substring”, “contiguous”, “segment”, or “range” appear in the statement.  
- Often the problem mentions “minimum/maximum length” or “smallest/largest window”.

## The core idea
Maintain two indices, `left` and `right`, that delimit the current window `[left, right]` (right inclusive in the template). A hash map `cnt` stores the frequency of each element that lies inside the window. The invariant is:

> **Invariant** – While the window satisfies the problem’s condition, `cnt` exactly reflects the frequencies of the elements in the window, and the window length is a candidate answer. If the condition becomes false, move `left` forward, decrementing the corresponding counts, until the invariant holds again.

Because each element is added to the map once when `right` advances and removed once when `left` advances, the total number of map operations is at most `2 · n`. This amortised constant work per element yields linear time.

## Template
```python
def longest_subarray(arr, condition):
    """
    Generic sliding‑window‑with‑hash‑map skeleton.
    `condition(cnt, window_len)` must return True iff the current window is valid.
    Returns the length of the longest valid window.
    """
    from collections import defaultdict

    cnt = defaultdict(int)   # frequency map for the current window
    left = 0                  # left boundary of the window
    best = 0                  # best length seen so far

    for right, val in enumerate(arr):
        cnt[val] += 1                     # expand window to include arr[right]

        # shrink window until the invariant (condition) is restored
        while not condition(cnt, right - left + 1):
            left_val = arr[left]
            cnt[left_val] -= 1
            if cnt[left_val] == 0:        # keep the map tidy
                del cnt[left_val]
            left += 1

        # at this point the window [left, right] is valid
        best = max(best, right - left + 1)

    return best
```

**Variant shortcuts**

| Variant | Condition lambda (or small wrapper) | Typical use |
|--------|--------------------------------------|-------------|
| All elements unique | `lambda cnt, _: max(cnt.values(), default=0) <= 1` or `len(cnt) == window_len` | “no repeats” problems |
| At most K distinct | `lambda cnt, _: len(cnt) <= K` | “≤ K different numbers” |
| Exactly K distinct | `lambda cnt, _: len(cnt) == K` | “contain exactly K types” |
| Max frequency ≤ M | `lambda cnt, _: max(cnt.values()) <= M` | “no element appears more than M times” |
| Sum ≤ S (numeric) | maintain `curr_sum` instead of `cnt`; condition `curr_sum <= S` | “subarray sum bounded” |
| Product < P | maintain `curr_prod`; shrink while `curr_prod >= P` | “product constraint” |
| Minimum window covering a target multiset | start with `required` map; condition checks `all(cnt[c] >= required[c] for c in required)` | “smallest covering window” |

## Complexity
- **Time**: O(n). Each element is processed a constant number of times: once when `right` includes it, and at most once when `left` excludes it. All map operations (`cnt[x] += 1`, `cnt[x] -= 1`, deletion) are O(1) on average.
- **Space**: O(min(n, U)) where U is the number of distinct values that can appear in any valid window. In the worst case (e.g., all elements distinct and the whole array is valid) the map holds O(n) entries; for bounded alphabets it is O(AlphabetSize).

The linear bound follows directly from the two‑pointer invariant: pointers never move backward, so the total number of pointer increments is at most `2 · n`.

## Classic problems
1. **Longest substring without repeating characters** – keep the last index of each character; when a duplicate appears, move `left` to `last_index + 1`. The map stores the most recent position, not just a count.  
2. **Longest subarray with at most K distinct integers** – `len(cnt) <= K` drives the shrink step; the answer is the maximum window length observed.  
3. **Shortest subarray with sum ≥ S** – maintain a running sum, expand `right` until the sum reaches S, then contract `left` while the sum stays ≥ S, updating the minimal length.  
4. **Longest subarray where the most frequent element appears at most M times** – track `max(cnt.values())` and shrink when it exceeds M. This is useful for “replace at most M characters to make all equal”.  
5. **Maximum length binary subarray with equal numbers of 0s and 1s** – treat 0 as –1, keep a prefix‑sum map from sum to earliest index; the distance between current index and earliest occurrence of the same sum yields a valid window.  
6. **Longest subarray with product less than K** – keep `curr_prod`; while `curr_prod >= K` divide by `arr[left]` and move `left`. Works only for positive numbers.  
7. **Smallest window containing all characters of a target string** – initialise a `required` frequency map for the target, expand until every required character count is met, then shrink to discard unnecessary leading characters.  
8. **Longest subarray where the number of distinct prime factors ≤ P** – factor each incoming element on the fly, update a map of prime → total exponent, and enforce the distinct‑prime bound with `len(prime_map) <= P`.

## Common bugs
- **Off‑by‑one in length calculation** – the loop uses an inclusive `right` index, so the window length is `right - left + 1`. Forgetting the `+1` yields a result that is one too short.  
- **Stale zero‑count entries** – if a key is not deleted when its count drops to zero, `len(cnt)` counts it erroneously, causing premature shrinking.  
- **Mutable default arguments** in a helper `condition` (e.g., `def cond(cnt, length, limit=[]): …`). Use `None` and create the container inside the function instead.  
- **Overflow in product‑based variants** – multiplying many large integers can exceed Python’s memory or time budget. Switch to logarithms (`log_prod += log(val)`) or break early when the product surpasses the threshold.  
- **Neglecting empty input** – the template returns `0`; callers that expect `None` or raise an exception must handle this edge case explicitly.  
- **Incorrect handling of non‑hashable elements** – the pattern assumes elements can be dictionary keys. For mutable objects, convert to an immutable representation (e.g., tuple) before using them as keys.

## Frequently asked questions

### How does this differ from the plain sliding‑window pattern?
The plain sliding‑window pattern tracks a single aggregate (sum, product, max) that can be updated in O(1) when the window moves. Adding a hash map lets the condition depend on the *distribution* of values (frequency, distinct count, max frequency), which a single aggregate cannot capture.

### When should I prefer an array over a hash map for counting?
If the universe of possible values is small, dense, and known in advance (e.g., lowercase English letters, digits 0‑9), a fixed‑size list or `collections.Counter`‑like array is faster and avoids hash overhead. The algorithmic steps stay the same; only the data‑structure changes.

### What if the condition involves the maximum frequency, not just the number of distinct elements?
Maintain an auxiliary variable `max_freq` that stores the current maximum count. Update it on insertion (`max_freq = max(max_freq, cnt[val])`). When shrinking, recompute `max_freq` only if the removed element’s count was equal to `max_freq`; otherwise leave it unchanged. This keeps the amortised cost O(1).

### Can this pattern be applied to circular arrays or strings (wrap‑around)?
Yes, by duplicating the array (`arr * 2`) and limiting the window length to the original size, you can simulate wrap‑around. Ensure the shrink loop never lets the window exceed the original length, otherwise you may count the same element twice.

### How does this relate to the “hash map counting patterns” page?
Both rely on frequency maps, but the counting‑pattern page typically processes the whole collection in one pass to compute global statistics. The sliding‑window variant updates the map incrementally as the window slides, turning a potentially quadratic scan into a linear one.

### Is it safe to use this approach when the input contains negative numbers?
For sum‑based variants, negative numbers break the monotonicity that guarantees the shrink loop will eventually satisfy the condition; you may need a different algorithm (e.g., prefix‑sum + binary search). Frequency‑based variants (distinctness, max frequency) are unaffected by sign.

---  

For a deeper dive into pure sliding‑window mechanics see the [Sliding window pattern](/library/dsa-patterns/sliding-window/). The [Two‑pointer technique for array problems](/library/dsa-patterns/two-pointer-technique-array-problems/) explains the pointer movement in detail, and the [Hash map counting patterns](/library/dsa-patterns/hash-map-counting-patterns/) page lists common tricks for maintaining frequency maps that complement this approach.
