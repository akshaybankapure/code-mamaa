---
title: Two-pointer technique for array problems
description: Learn the two‑pointer technique, recognise its patterns, and apply it to subarray‑sum, palindrome, and pair problems in O(n) time.
track: dsa
updated: 2026-12-31
review: passed
---
The two‑pointer technique replaces nested loops with a single linear scan by maintaining two indices that move through a sorted array or a string. By adjusting the pointers according to a simple invariant, many O(n²) brute‑force solutions become O(n) and use O(1) extra space.

## How to recognise it
- Input is a **sorted array**, a **contiguous subarray**, or a **string/array that can be traversed from both ends**.  
- The problem asks for **pairs**, **subarrays**, or **palindromic substrings** that satisfy a monotonic condition (e.g., sum ≤ target, characters match, length constraint).  
- Desired output is often **count**, **existence**, **minimum/maximum length**, or **the actual indices**.  
- Brute‑force description mentions “check every pair” or “try every start‑end combination”.  

## The core idea
Maintain two indices `left` and `right` that delimit the current window. The **invariant** is that the window always satisfies a monotone property that can be updated in O(1) when either pointer moves.  
- For **pair‑sum** problems the invariant is `arr[left] + arr[right]` compared to the target; moving the smaller value up or the larger value down preserves sorted order.  
- For **subarray‑sum** with non‑negative numbers the invariant is `current_sum ≤ target`; expanding `right` increases the sum, shrinking `left` decreases it.  
- For **palindrome** checks the invariant is “characters at `left` and `right` are equal”; moving both pointers inward preserves the palindrome property.  

When the invariant is broken, advance the pointer that can only improve the condition because the underlying order is monotonic.

## Template
```python
def two_pointer(arr, condition):
    """
    Generic two‑pointer scaffold.
    arr       : list or string, must support indexing
    condition : callable(left_val, right_val, state) -> int
                returns -1 if we need to move left,
                         1 if we need to move right,
                         0 if current window satisfies the goal
    """
    left, right = 0, len(arr) - 1
    state = None                     # optional extra data (e.g., running sum)

    while left < right:
        # evaluate the current window
        verdict = condition(arr[left], arr[right], state)

        if verdict == 0:             # found a solution (or count it)
            # handle success here, e.g. return indices or update count
            # decide whether to break, continue, or adjust pointers
            # Example: break out of the loop
            break

        if verdict < 0:              # need a larger left value / smaller window
            left += 1
        else:                        # need a smaller right value / larger window
            right -= 1

    # optional post‑processing
    return None
```
*Variants*  
- **Fixed‑size window**: initialise `right = left + k` and move both pointers together.  
- **Expanding window for non‑negative sums**: keep `right` moving forward, shrink `left` while `sum > target`.  
- **Bidirectional palindrome check**: start with `left = i`, `right = i+1` (even) or `i-1,i+1` (odd) and expand outward while characters match.  

## Complexity
- **Time**: O(n) because each pointer advances at most `n` steps; the inner work is constant‑time.  
- **Space**: O(1) extra besides the input, as only a few indices and optional scalar state are stored.  

## Classic problems
1. **Two‑sum in a sorted array** – find any pair whose sum equals a target. The invariant compares the sum with the target and moves the smaller or larger element accordingly.  
2. **Count pairs with sum ≤ K** – while `arr[left] + arr[right] > K` decrement `right`; otherwise all pairs between `left` and `right` are valid, add `right‑left` to the count and increment `left`.  
3. **Minimum size subarray with sum ≥ S** (non‑negative numbers) – expand `right` to increase the sum, then contract `left` while the sum stays ≥ S, tracking the smallest window length.  
4. **Longest subarray with sum ≤ K** – similar to the minimum‑size variant but update the maximum length instead of the minimum.  
5. **Check if a string is a palindrome** – set `left=0`, `right=n‑1`; move both inward while characters match; any mismatch returns false.  
6. **Longest palindromic substring (center expansion)** – for each centre, expand two pointers outward; overall O(n²) worst case but each expansion is O(1) per step, and the pattern of moving two pointers remains the same.  
7. **Container with most water** – given heights, move the shorter side inward to potentially increase area; the invariant is that area is bounded by the shorter pointer.  
8. **Sort colors (Dutch national flag) with three pointers** – a slight extension where a third pointer partitions <, =, > pivot values.  

## Common bugs
- **Off‑by‑one**: forgetting that `right` starts at `len(arr)‑1` and that the loop condition is `left < right` (or `<=` for inclusive windows).  
- **Missing termination**: when the condition never changes (e.g., all elements equal the target), ensure the pointers move to avoid infinite loops.  
- **Neglecting non‑negative assumption**: the expanding‑window sum technique fails with negative numbers; either use a prefix‑sum + hashmap approach or verify the constraint.  
- **Mutating the input**: altering the array while pointers run can break the invariant; work on a copy if modification is required.  
- **Incorrect handling of duplicates**: counting pairs may double‑count; adjust the algorithm to skip equal values after counting.  

## Frequently asked questions

### How does two‑pointer differ from sliding window?
Both use two indices, but a **sliding window** maintains a **contiguous** region that typically expands by moving the right end forward and contracts by moving the left end forward. The window’s shape is always a single continuous subarray. A **two‑pointer** pattern may keep the two pointers independent (e.g., one at the start and one at the end) and does not require the region between them to be treated as a sliding “window” that only moves forward. See the [sliding window pattern](/library/dsa-patterns/sliding-window/) for cases where only forward movement is needed.

### Can the technique be applied to unsorted arrays?
Only if you can impose an order (e.g., sort first, which adds O(n log n) cost) or if the problem’s condition is monotone with respect to index rather than value. Otherwise a hash‑map counting pattern is usually preferable.

### What if the array contains negative numbers for subarray‑sum problems?
The expanding‑window invariant `sum ≤ target` no longer holds because adding a negative element can reduce the sum arbitrarily. In that case use prefix sums with a balanced BST or hashmap, which runs in O(n log n) or O(n) average time.

### How do I adapt the template for “find all unique pairs”?
After recording a valid pair, move both pointers past any duplicates:
```python
# after counting a pair at (left, right)
left += 1
right -= 1
while left < right and arr[left] == arr[left - 1]:
    left += 1
while left < right and arr[right] == arr[right + 1]:
    right -= 1
```
This ensures each distinct value combination is reported once.

### Is it safe to use two pointers on linked lists?
Yes, but you need two separate iterators (slow and fast) because random access is O(1) only for arrays. The same invariant applies; just advance the nodes instead of indices.  

### When should I prefer binary search on answer space over two pointers?
If the condition is **monotonic with respect to a numeric answer** (e.g., “minimum capacity to ship packages within D days”), binary search on the answer gives O(n log M) where M is the search range. Two pointers solve problems where the monotonicity is **between two elements** rather than across the whole answer domain. See [binary search on answer space](/library/dsa-patterns/binary-search-on-answer-space/).
