---
title: Binary search on answer space
description: Learn how to turn optimisation‑type problems into O(log range · n) solutions using binary search on the answer space, with templates, pitfalls and classic...
track: dsa
updated: 2026-12-31
review: passed
---
Binary search on the answer space replaces an exponential or linear‑time brute‑force scan with a logarithmic search over a monotonic predicate, yielding fast solutions for many optimisation problems.

## How to recognise it
- The problem asks for the **minimum** or **maximum** feasible value of a numeric quantity (e.g., smallest capacity, largest distance, kth smallest element).  
- A decision function can be written that, given a candidate value `X`, tells whether `X` satisfies the constraints in **O(n)** or **O(m log n)** time.  
- The feasible set is **monotonic**: if `X` works, every larger (or smaller) value also works.  
- Direct enumeration of all possible values would be too large (often up to 10⁹ or more).  
- Input size is moderate (≤ 10⁵) so an O(n log range) algorithm fits the time limit.

## The core idea
Define a predicate `possible(v)` that returns `True` iff a solution exists with the target value ≤ `v` (or ≥ `v` depending on the optimisation direction). Because feasibility is monotonic, the set of `v` where `possible(v)` is true forms a contiguous interval. Binary search on the numeric interval `[low, high]` maintains the invariant:

```
Invariant:  all values < low are infeasible, all values >= high are feasible
```

or the opposite orientation, depending on the problem. At each step we test the midpoint `mid`. If `possible(mid)` is true we move the high bound inward; otherwise we raise the low bound. When `low == high` the invariant guarantees that this value is the optimal answer.

## Template
```python
def binary_search_answer(nums, low, high, feasible):
    """
    Generic binary search on answer space.

    Parameters
    ----------
    nums : list[int] or other input needed by feasible
        Problem‑specific data.
    low, high : int
        Inclusive search interval that definitely contains the answer.
    feasible : Callable[[int], bool]
        Returns True if the candidate value satisfies the problem constraints.

    Returns
    -------
    int
        The optimal value (minimum feasible or maximum feasible depending on
        how low/high are initialised and how feasible is defined).
    """
    while low < high:
        mid = (low + high) // 2          # floor division keeps interval closed
        if feasible(mid):                # mid works → shrink upper bound
            high = mid
        else:                            # mid fails → raise lower bound
            low = mid + 1
    return low                           # low == high, the optimal answer


# ----------------------------------------------------------------------
# Variant: searching for maximum feasible value
def binary_search_max(nums, low, high, feasible):
    while low < high:
        mid = (low + high + 1) // 2      # bias upward to avoid infinite loop
        if feasible(mid):
            low = mid
        else:
            high = mid - 1
    return low
```

*Variants*:  
- Use `mid = (low + high) // 2` for minimum‑feasible search, `mid = (low + high + 1) // 2` for maximum‑feasible.  
- If the answer space is real numbers, replace integer division with `mid = (low + high) / 2` and stop when `high - low < eps`.  

## Complexity
- **Time**: `O(T · log(range))`, where `T` is the cost of `feasible`. In most interview problems `feasible` scans the input once, so total time is `O(n log range)`.  
- **Space**: `O(1)` extra besides the input, because the algorithm only stores a few integer variables.  

The logarithmic factor comes from halving the search interval each iteration; the monotonic predicate guarantees that no extra work is needed beyond evaluating `feasible`.

## Classic problems
1. **Minimise the maximum load** – given `m` workers and `n` tasks with durations, find the smallest possible maximum workload per worker. `feasible(limit)` checks whether tasks can be partitioned into ≤ `m` groups each ≤ `limit`.  
2. **Allocate minimum capacity** – place `k` routers along a line of houses so that the farthest house to its nearest router is as small as possible. The predicate counts how many routers are needed for a candidate radius.  
3. **Kth smallest pair distance** – for an array, the distance between any two elements forms a sorted multiset; binary search on distance `d` and count pairs with distance ≤ `d` to decide if the kth distance is ≤ `d`.  
4. **Split array largest sum** – divide an array into `m` contiguous subarrays; minimise the largest subarray sum. `feasible(max_sum)` greedily forms subarrays while staying ≤ `max_sum`.  
5. **Aggressive cows / placing items** – given stall positions, maximise the minimum distance between any two placed cows. `feasible(dist)` tries to place cows greedily with at least `dist` separation.  
6. **Find smallest divisor with sum constraint** – for an array, choose the smallest divisor `d` such that the sum of `ceil(num/d)` over all elements does not exceed a threshold. Predicate computes the sum and checks the bound.  
7. **Paint houses with limited brushes** – given `n` houses and `k` brushes, each brush paints a contiguous segment; minimise the time (max segment length). Feasibility tests whether `k` brushes suffice for a candidate time.  
8. **Maximum median after at most `k` increments** – binary search the median value; `feasible(med)` computes the minimal increments needed to raise all elements below `med` up to `med` and checks against `k`.  

Each problem reduces to a monotonic feasibility test, enabling the binary‑search‑on‑answer pattern.

## Common bugs
- **Off‑by‑one in bounds**: forgetting to include the upper bound or using the wrong mid bias can cause infinite loops or missing the optimal value.  
- **Incorrect monotonicity**: the predicate must be truly monotonic; a subtle bug (e.g., using `>` instead of `>=`) flips the direction and breaks the invariant.  
- **Overflow when computing `mid`**: in languages with fixed‑width integers, `low + high` may overflow; Python is safe but the pattern is worth noting.  
- **Mutating shared state inside `feasible`**: if `feasible` modifies the input array, later calls see corrupted data. Use a copy or work on read‑only structures.  
- **Edge case where answer equals `low` or `high` initially**: initialise the interval tightly (e.g., `low = min_possible`, `high = max_possible`) to avoid missing the extreme answer.  

## Frequently asked questions

### How do I choose the initial `low` and `high`?
Pick values that are guaranteed to bound the answer. For minimisation problems, `low` can be the smallest feasible value (often `max(nums)` or `0`) and `high` the largest possible (e.g., `sum(nums)` or `10⁹`). For maximisation, swap the roles.

### Can the predicate be non‑linear or involve another binary search?
Yes. As long as each call to `feasible` runs in at most `O(n log n)` (or similar) the outer binary search still yields `O(log range)` outer iterations. Nested binary searches are acceptable but increase the constant factor.

### What if the answer space is continuous?
Replace integer division with floating‑point midpoints and stop when `high - low` is below a tolerance `eps`. The predicate must be tolerant to rounding errors; often you can multiply all quantities by a factor to work with integers.

### When should I prefer a direct greedy or DP solution over this pattern?
If the feasible predicate can be evaluated in sub‑linear time (e.g., using a segment tree) and the answer space is small, a direct DP may be simpler. Binary search on answer space shines when the predicate is linear‑time but the range of possible answers is huge.

### How does this relate to the two‑pointer technique?
Many feasibility checks are themselves linear scans using two pointers (e.g., counting pairs with distance ≤ `mid`). Combining the two‑pointer pattern with binary search on answer space yields `O(n log range)` solutions, as seen in the kth pair distance problem.  

### Is it ever useful to binary search on a non‑numeric domain?
Conceptually yes—if you can map the domain to an ordered set (e.g., strings sorted lexicographically) and define a monotonic predicate, the same invariant applies. In interviews, the domain is usually numeric for simplicity.
