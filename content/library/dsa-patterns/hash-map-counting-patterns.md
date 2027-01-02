---
title: Hash map counting patterns
description: Master the hash‑map counting pattern for subarray sums, two‑sum, duplicate detection and related problems, with recognition cues, invariant, template...
track: dsa
updated: 2026-12-31
review: passed
---
The hash‑map counting pattern replaces nested loops with a constant‑time lookup table that records how often each key (often a prefix sum or complement) has appeared. By maintaining this frequency map while iterating once, problems that naïvely require O(n²) become O(n) with linear space, making them tractable for interview‑scale inputs.

## How to recognise it
- The task asks for **counts** of pairs, subarrays, or elements that satisfy a simple arithmetic relation (e.g., sum equals a target, difference equals a value, duplicate existence).
- Input is a **single array or list**; no explicit graph or tree structure is involved.
- Desired answer is a **number** (count) or a **boolean** (exists) rather than the actual sub‑structures.
- Constraints hint that an O(n²) solution would time out (n ≈ 10⁵ or more).
- The relation can be expressed as `current_value ± something = target` or `prefix_sum – target = previous_prefix`.
- Often the statement mentions “how many subarrays …”, “find if any two numbers …”, or “detect duplicates”, which are classic signals.

## The core idea
Maintain a hash map `freq` that stores how many times each relevant key has been seen so far. While scanning the array, compute the key that would complete the required relation with the current element (or prefix). The number of completions equals `freq[required_key]`. Update `freq` with the current key **after** the lookup. The invariant is:

> At each iteration `i`, `freq` contains exact counts of keys derived from all positions `< i`. Therefore any lookup yields the number of valid earlier positions that together with position `i` satisfy the problem condition.

Because the map is updated only after the lookup, each pair or subarray is counted exactly once, avoiding double‑counting and ensuring correctness for both ordered and unordered variants.

## Template
```python
def count_using_hash_map(arr, target):
    """
    Generic template for counting problems where we need pairs/subarrays
    whose relation involves a target value.
    """
    from collections import defaultdict

    freq = defaultdict(int)   # key -> occurrence count
    ans = 0

    # For prefix‑aggregate problems (e.g., subarray‑sum) initialise the neutral element.
    # For other problems (e.g., two‑sum) this line should be omitted.
    # freq[0] = 1  # uncomment when needed

    running = 0                # could be prefix sum, running xor, etc.

    for x in arr:
        # Update the running aggregate according to the problem definition.
        running += x          # sum‑based subarray problems
        # running ^= x          # xor‑based subarray problems

        # Compute the complementary key that would satisfy the relation.
        need = running - target   # adjust sign/operation per problem

        # All earlier positions that have this key form a valid solution.
        ans += freq.get(need, 0)

        # Record the current aggregate for future iterations.
        freq[running] += 1

    return ans
```
- **Two‑sum (unordered array, count pairs)** – replace `need = target - x` and update `freq[x]` after the lookup.  
- **Duplicate detection** – keep `freq[x]` and return `True` as soon as `freq[x] > 0`.  
- **Subarray sum equals K** – exactly the template above with `running` as prefix sum.  
- **Subarray xor equals K** – replace the `+=` with `^=` and compute `need = running ^ target`.  
- **Longest subarray with sum ≤ K** – store the earliest index for each prefix sum; later prefixes can be examined via binary search on the sorted keys (see [binary search on answer space](/library/dsa-patterns/binary-search-on-answer-space/)).  

## Complexity
- **Time:** O(n) – each element triggers a constant‑time hashmap lookup and an update. No nested loops or recursion are introduced.  
- **Space:** O(n) in the worst case, when all keys are distinct (e.g., all prefix sums differ). The map holds at most one entry per distinct aggregate value.  
The linear cost is justified because any algorithm that must distinguish all possible aggregates cannot use less than linear additional memory in the worst case.

## Classic problems
1. **Two‑sum (array, return count)** – count unordered pairs whose values add to a given target. The complement lookup yields the pair count in one pass.  
2. **Subarray sum equals K** – number of contiguous sub‑arrays whose sum is K; prefix‑sum map tracks how many earlier sums equal `current‑K`.  
3. **Subarray xor equals K** – same idea as above but with XOR; useful when values are up to 10⁹ and K is given.  
4. **Number of subarrays with equal number of 0s and 1s** – map transformed values (`0 → -1, 1 → +1`) and count zero‑sum prefixes; the hash map counts how many times each balance has occurred.  
5. **Detect any duplicate in an array** – a simple frequency map; return true on first repeat.  
6. **Count good pairs where \|a[i]‑a[j]\| ≤ t** – this inequality cannot be handled with a simple hashmap. A common solution sorts the array and uses a two‑pointer technique or a balanced BST, achieving O(n log n) time.  
7. **Find if a subarray of length ≥ L has sum ≥ S** – maintain a sliding window of prefix sums together with a hashmap of minimal indices; this hybrid appears in the [sliding window with hash map for subarray problems](/library/dsa-patterns/sliding-window-hash-map-subarray-problems/).  
8. **Longest subarray with sum ≤ K** – store earliest index for each prefix sum; when the current prefix exceeds `K`, binary search on the sorted keys gives the farthest left index that keeps the sum within the bound, linking to the [binary search on answer space](/library/dsa-patterns/binary-search-on-answer-space/) pattern.

## Common bugs
- **Off‑by‑one in initialisation:** forgetting to seed `freq[0] = 1` for prefix‑sum problems omits subarrays that start at index 0.  
- **Updating before lookup:** inserting the current key first counts pairs where both indices are the same, inflating the answer.  
- **Mutable default‑dict misuse:** using `defaultdict(list)` and appending instead of counting can cause uncontrolled memory growth and incorrect results.  
- **Integer overflow (non‑Python languages):** large sums may exceed 32‑bit limits; use 64‑bit integers or Python’s arbitrary precision.  
- **Neglecting negative numbers:** the hashmap works for any integer key, but test cases with large negative values may expose bugs in the complement calculation if sign errors are made.  
- **Window‑size forgetting:** when combining with a sliding window, you must decrement the frequency of the element leaving the window; otherwise the map retains stale counts and over‑counts.

## Frequently asked questions

### How does this differ from the two‑pointer technique?
Two‑pointer requires a sorted array and works by moving pointers inward, yielding O(n) time with O(1) extra space. The hash‑map pattern works on unsorted data and handles arbitrary target relations, at the cost of O(n) space. See the [two-pointer technique for array problems](/library/dsa-patterns/two-pointer-technique-array-problems/) for a comparison.

### Can I use this pattern for non‑numeric keys?
Yes. Any hashable object (strings, tuples, custom objects with `__hash__`) can serve as the map key as long as the relation can be expressed as a deterministic function that produces a complementary key. For example, counting anagrams uses the sorted‑character tuple as the key.

### What if the target is not fixed but we need the *maximum* subarray sum ≤ K?
Combine the prefix‑sum map with a balanced binary search tree (or Python’s `bisect` on a sorted list) to find the smallest prefix ≥ `current‑K`. This extends the basic pattern to O(n log n) time while preserving the linear‑space property.

### Does the order of updates matter for counting unordered pairs?
For unordered pair counting, update the map **after** the lookup so each pair is counted exactly once. Reversing the order would double‑count each pair because both `(i, j)` and `(j, i)` would be recorded.

### How does this pattern interact with sliding windows?
When the window size is fixed, you can decrement the frequency of the element leaving the window and increment the entering element, keeping the map up‑to‑date in O(1). This hybrid appears in the [sliding window with hash map for subarray problems](/library/dsa-patterns/sliding-window-hash-map-subarray-problems/). It lets you answer “how many … in each window?” without recomputing the whole map.

### Is it safe to use Python’s built‑in `dict` for very large inputs?
Yes, Python’s hash table grows dynamically and maintains amortised O(1) operations. However, be aware of memory overhead: each entry stores the key, the integer count, and hash metadata, so for n ≈ 10⁶ distinct keys you may approach several hundred megabytes. In memory‑constrained environments, consider a custom compact hash or a probabilistic sketch if an exact count is not required.
