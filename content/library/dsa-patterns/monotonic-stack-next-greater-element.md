---
title: Monotonic stack for next greater element
description: Learn how a decreasing‑order monotonic stack turns brute‑force next‑greater element queries into linear‑time solutions, with template code and common pitfalls.
track: dsa
updated: 2026-12-31
review: passed
---
## How to recognise it
- The problem asks for, for each index, the first element to the left/right that is **greater** or **smaller**.
- Input is a one‑dimensional array (or list) of numbers, heights, temperatures, stock prices, etc.
- A naïve solution mentions “scan left/right until condition holds” → **O(n²)** hint.
- Constraints allow **O(n)** or **O(n log n)** but not **O(n²)**; typical **n ≥ 10⁵**.
- Often the answer is required as an index or distance, not the value itself.

## The core idea
Maintain a stack of indices whose corresponding values form a **strictly decreasing** sequence from bottom to top.  
When processing element `i` from left to right:

1. While the stack is non‑empty **and** `arr[i]` is **greater** than `arr[stack.top]`, `i` is the next greater element for `stack.top`. Pop and record the answer.
2. Push `i` onto the stack.

The invariant—values in the stack are decreasing—guarantees that any element popped sees `i` as the *first* greater element to its right, because all indices between the popped index and `i` have values ≤ the popped value and therefore cannot be the answer.

For **previous‑greater** (nearest greater to the left) you can either:
- Scan the array **right‑to‑left** using the same `>` comparison as above, or  
- Scan **left‑to‑right** while maintaining a decreasing stack, pop while `arr[stack[-1]] <= arr[i]`, and after the pops the current top (if any) is the previous greater for `i`.

## Template
```python
def next_greater(arr):
    """
    Returns a list `ans` where ans[i] is the index of the first element
    to the right of i that is greater than arr[i]; -1 if none exists.
    """
    n = len(arr)
    ans = [-1] * n               # default when no greater element
    stack = []                    # stores indices with decreasing values

    for i, val in enumerate(arr):
        # Resolve all positions that see `val` as their next greater
        while stack and val > arr[stack[-1]]:
            idx = stack.pop()
            ans[idx] = i
        stack.append(i)          # maintain decreasing order

    return ans
```
*Variants*:  
- **Previous greater** – either iterate `i` from `n‑1` down to `0` using the same `>` comparison, or scan left‑to‑right, pop while `arr[stack[-1]] <= arr[i]`, and set `ans[i] = stack[-1]` if the stack is non‑empty.  
- **Next smaller / previous smaller** – replace `>` with `<` (and adjust the pop condition accordingly).  
- **Return distance** – store `i - idx` instead of `i`.  
- **Handle equal values** – decide whether “greater or equal” is allowed; adjust comparison to `>=` or `>` accordingly.

## Complexity
- **Time**: **O(n)**. Each index is pushed once and popped at most once, so the total number of stack operations is linear.
- **Space**: **O(n)** in the worst case (strictly decreasing input leaves all indices on the stack). The answer array also uses **O(n)**.

## Classic problems
1. **Next Greater Element I** – For each element of array `A`, find the first greater element in array `B` (where `B` is a permutation of `A`). The monotonic stack solves the `B`‑side in **O(n)** and then maps results back to `A`.
2. **Daily Temperatures** – Given daily temperatures, compute how many days until a warmer temperature. The stack stores indices of days with decreasing temperatures; the distance `i - idx` is the answer.
3. **Largest Rectangle in Histogram** – While scanning bars, a stack of **increasing** heights yields the nearest smaller bar on left/right, enabling **O(n)** area computation.
4. **Trapping Rain Water** – The “two‑pointer” variant exists, but a monotonic stack can also locate left/right boundaries of water pockets by tracking decreasing heights.
5. **Maximum Width Ramp** – Find the widest pair `(i, j)` with `i < j` and `arr[i] <= arr[j]`. Build a decreasing stack of candidate left indices, then scan from the right to expand the ramp.
6. **Stock Span Problem** – For each day, determine how many consecutive previous days have price ≤ today’s price. The stack holds indices of decreasing prices; popping yields the span.
7. **Circular Next Greater** – Extend the array twice (or use modulo indexing) and apply the same monotonic‑stack logic to handle wrap‑around queries.
8. **Find the number of subarrays where the minimum equals a given value** – Use two monotonic stacks (one for previous smaller, one for next smaller) to compute each element’s contribution.

## Common bugs
- **Off‑by‑one on default value** – forgetting to initialise answer with `-1` (or `n`) leads to stray indices.
- **Incorrect comparison direction** – mixing up `>` vs `<` when switching between greater and smaller variants.
- **Mutating the input while iterating** – never alter `arr` inside the loop; it breaks the invariant.
- **Handling equal elements** – decide early whether equal values should be considered “greater”. Inconsistent handling yields wrong nearest‑greater indices.
- **Forgetting to clear the stack** – after the main loop, remaining indices correctly keep `-1` (or appropriate sentinel). Accidentally popping them later corrupts the answer.

## Frequently asked questions

### Why does the stack stay decreasing?
Because whenever a larger value appears, all smaller values to its left can no longer be candidates for any future greater element; they are resolved and removed. The remaining indices therefore still form a decreasing sequence.

### Can I use the same pattern for “next greater element on the left”?
Yes. Scan the array **left‑to‑right**, and while the stack is non‑empty and `arr[stack[-1]] <= arr[i]` pop. After the pops, if the stack is non‑empty, its top index is the nearest greater element **to the left** of `i`. Set `ans[i] = stack[-1]` (or `i - stack[-1]` for distance). This uses the same decreasing‑stack invariant.

### How does this relate to the two‑pointer technique?
Both aim for linear time, but the monotonic stack explicitly stores “pending” indices, whereas two pointers move synchronously without extra storage. For many next‑greater problems a stack is more natural; see the [two‑pointer technique for array problems](/library/dsa-patterns/two-pointer-technique-array-problems/) for alternatives.

### What if the array is huge and I need **O(1)** extra space?
In some special cases (e.g., when only the distance is needed and the array can be overwritten) you can reuse the input array as a stack, but generally the **O(n)** auxiliary stack is unavoidable for the full set of answers.

### Does the monotonic‑stack pattern work on linked lists?
Only if you can traverse the list in the required direction and have **O(1)** random access to previous nodes (e.g., by storing indices or pointers). Otherwise, converting to an array first is usually simpler.  

---  

By mastering the decreasing‑order monotonic stack, you can turn a family of “first‑greater/first‑smaller” queries from quadratic brute force into clean linear solutions, a staple in any senior‑level DSA interview.
