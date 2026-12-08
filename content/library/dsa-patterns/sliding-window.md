---
title: Sliding window pattern
description: Master the sliding window pattern to solve array and string problems in O(n) time. Learn the invariant, templates for fixed and variable windows, and common pitfalls.
track: dsa
updated: 2026-12-08
review: passed
---
The sliding window pattern solves problems where you need to find a contiguous subarray or substring that satisfies a specific condition. Instead of checking every possible start and end index pair, which results in O(n^2) or O(n^3) complexity, you maintain a window that expands and contracts based on the current state. This technique is particularly effective for problems involving "at most," "at least," or "exactly" constraints on contiguous elements.

## How to recognise it
Look for these signals in the problem statement:
*   The problem asks for a contiguous subarray, substring, or subsequence.
*   Keywords like "maximum length," "minimum length," "number of subarrays," or "longest substring."
*   Constraints on the sum of elements, count of distinct characters, or frequency of specific values.
*   The brute-force approach involves nested loops where the inner loop starts from the current outer loop index.
*   The property being checked is "monotonic" or can be updated incrementally (e.g., adding an element changes the sum, but removing one only subtracts it).

## The core idea
The pattern relies on two pointers, `left` and `right`, that define the current window `[left, right]`. The `right` pointer always moves forward to expand the window. The `left` pointer only moves forward to shrink the window when a condition is violated or satisfied.

The correctness of the algorithm depends on a specific **invariant**. For a "maximum length" problem with an "at most" constraint, the invariant is that the window `[left, right]` always satisfies the constraint. You expand `right` until the constraint is violated, then shrink `left` until the constraint is satisfied again. For a "minimum length" problem with an "at least" constraint, the invariant is that the window `[left, right]` always satisfies the constraint. You expand `right` until the constraint is met, then shrink `left` to find the smallest valid window.

The key insight is that because `left` only moves forward, each element is added to the window at most once and removed at most once. This ensures linear time complexity.

## Template

```python
def sliding_window_fixed_size(arr, k):
    """
    Template for fixed-size windows.
    Use when the window size is constant (e.g., max sum of k consecutive elements).
    """
    n = len(arr)
    if n < k:
        return 0 # or handle edge case

    # Initialize window sum with first k elements
    window_sum = sum(arr[:k])
    max_sum = window_sum

    # Slide the window: remove leftmost, add new rightmost
    for i in range(k, n):
        window_sum += arr[i] - arr[i - k]
        max_sum = max(max_sum, window_sum)

    return max_sum

def sliding_window_variable_size(arr, target):
    """
    Template for variable-size windows.
    Use for 'minimum length subarray with sum >= target'.
    """
    n = len(arr)
    left = 0
    current_sum = 0
    min_length = float('inf')

    for right in range(n):
        # Expand window
        current_sum += arr[right]

        # Shrink window while condition is met
        while current_sum >= target:
            min_length = min(min_length, right - left + 1)
            current_sum -= arr[left]
            left += 1

    return 0 if min_length == float('inf') else min_length
```

**Fixed-size variant:** Use when the window length is constant. You simply slide the window one step at a time, updating the aggregate value (sum, product, etc.) in O(1) time.

**Variable-size "at most" variant:** Use for problems like "longest substring without repeating characters." The window is valid as long as the constraint holds. You expand `right` until the constraint breaks, then shrink `left` until it holds again. Track the maximum window size.

**Variable-size "at least" variant:** Use for problems like "minimum size subarray sum." The window is invalid until the constraint is met. You expand `right` until the constraint is met, then shrink `left` to minimize the window size. Track the minimum window size.

## Complexity
*   **Time Complexity:** O(n), where n is the length of the array or string. Each element is visited by the `right` pointer exactly once and by the `left` pointer at most once. The total number of operations is proportional to 2n.
*   **Space Complexity:** O(1) if you only track a single aggregate value (like a sum). O(k) if you need to store frequencies of elements in the window (e.g., using a hash map), where k is the number of distinct elements.

## Classic problems
1.  **Maximum Sum of K Consecutive Elements:** Find the largest sum of any subarray of length K. The key insight is to calculate the sum of the first K elements, then slide the window by subtracting the outgoing element and adding the incoming one.
2.  **Longest Substring Without Repeating Characters:** Find the longest substring with all unique characters. Use a hash map to store the last seen index of each character. When a duplicate is found, jump `left` to the position after the previous occurrence.
3.  **Minimum Size Subarray Sum:** Find the shortest subarray with a sum greater than or equal to a target. Use the "at least" variable window template. Expand until the sum is sufficient, then shrink to find the minimum length.
4.  **Permutation in String:** Check if one string is a permutation of a substring in another string. Use a fixed-size window equal to the length of the first string. Compare frequency counts of characters in the window with the target frequency count.
5.  **Fruit Into Baskets:** Find the longest contiguous subarray with at most two distinct elements. Use a hash map to track frequencies. Shrink the window from the left until the number of distinct elements is less than or equal to two.
6.  **Longest Repeating Character Replacement:** Find the longest substring that can be made into all same characters with at most K replacements. Use a fixed-size window logic but track the maximum frequency of any character in the current window. The valid window size is `max_freq + K`.
7.  **Binary Subarrays With Sum:** Count the number of binary subarrays with a sum equal to S. This is often solved using a prefix sum approach or a sliding window variant that counts subarrays with sum <= S and subtracts subarrays with sum <= S-1.
8.  **Max Consecutive Ones III:** Find the longest subarray of 1s if you can flip at most K zeros. Use a variable window that tracks the number of zeros. Shrink the window when the zero count exceeds K.

## Common bugs
*   **Off-by-one errors:** Ensure the window length is calculated correctly as `right - left + 1`. When shrinking, update the aggregate value *before* or *after* moving `left` consistently.
*   **Incorrect shrink condition:** For "at most" problems, shrink *after* the constraint is violated. For "at least" problems, shrink *while* the constraint is met. Mixing these up leads to incorrect results.
*   **Forgetting to update aggregate on shrink:** When moving `left` forward, you must subtract the element leaving the window from your running sum or decrement its frequency in the hash map.
*   **Edge cases:** Handle cases where the array is empty, the window size is larger than the array, or no valid window exists (return 0 or -1 as appropriate).
*   **Integer overflow:** In languages like C++ or Java, ensure the sum variable is large enough to hold the maximum possible sum. In Python, this is rarely an issue due to arbitrary precision integers.

## Frequently asked questions

### Can I use a sliding window for non-contiguous subarrays?
No, the standard sliding window pattern only works for contiguous subarrays or substrings. For non-contiguous subarrays, you typically need dynamic programming or prefix sums, as the order and contiguity constraints are different.

### How do I handle negative numbers in the window?
If the array contains negative numbers, the "monotonic" property of the sum may break. For example, adding a negative number decreases the sum, so the window might need to expand even if the sum is already above a target. In such cases, a simple sliding window may not work, and you might need a prefix sum with a monotonic queue or dynamic programming.

### What if the window size is not fixed but the constraint is complex?
If the constraint is complex (e.g., "at most K distinct elements"), use a hash map to track the state of the window. The shrink condition is based on the state (e.g., number of distinct keys) rather than a simple sum. Ensure that updating the hash map is O(1) on average.

### Why is the time complexity O(n) and not O(n^2)?
Although there are two pointers, the `left` pointer never moves backward. In the worst case, `right` moves n times and `left` moves n times, resulting in 2n operations. This is linear in n. In contrast, a brute-force nested loop would check O(n^2) pairs of indices.

### Can I use this pattern for 2D arrays?
Yes, but it becomes more complex. You can apply the sliding window pattern to rows or columns, or use a 2D prefix sum. For problems like "maximum sum submatrix of size KxK," you can first compute row-wise sliding window sums to reduce the problem to a 1D sliding window over the resulting column sums.

### How does this compare to the two-pointer technique?
Sliding window is a specific application of the two-pointer technique where the pointers define a contiguous range. The general two-pointer technique can also be used for problems where pointers move from both ends toward the center (e.g., two sum in a sorted array). Sliding window specifically exploits the contiguity and incremental update properties.
