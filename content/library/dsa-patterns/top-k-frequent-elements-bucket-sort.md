---
title: Top‑K frequent elements with bucket sort
description: Master the bucket‑sort pattern for top‑K frequent elements, learn to spot suitable problems, implement a linear‑time Python solution and avoid typical mistakes.
track: dsa
updated: 2027-01-02
review: passed
---
The bucket‑sort pattern turns a naïve counting‑then‑sorting solution for “most frequent k items” into a linear‑time algorithm by counting frequencies, placing elements into frequency‑indexed buckets, and then scanning buckets from high to low. It replaces O(n log n) sorting or O(n log k) heap approaches with O(n) work and O(n) extra space.

## How to recognise it
- **Problem asks for the k most frequent / most common items** (words, numbers, characters, error codes, etc.).  
- **Value domain is bounded** or can be mapped to a small integer range, or the input size `n` itself provides a natural bound on frequencies.  
- Statement mentions “linear time”, “O(n)”, or “without sorting”.  
- Brute‑force description includes “sort by count” or “use a priority queue”.  
- Often appears together with a counting step (hash map, array) before the final selection.  

## The core idea
1. **Count** each distinct element: `freq[x] = number of occurrences of x`.  
2. **Bucket** elements by their count: create an array `buckets` where `buckets[c]` holds all elements whose frequency equals `c`.  
3. **Iterate** `buckets` from the highest possible count (`n`) down to `1`, collecting elements until `k` have been gathered.

**Invariant** – after step 2, for every element `x` we have `x ∈ buckets[freq[x]]`. Consequently, traversing buckets in decreasing order yields elements in non‑increasing frequency order, guaranteeing that the first `k` collected are exactly the top‑k frequent items.

## Template
```python
from collections import defaultdict
from typing import List, Any

def top_k_frequent(nums: List[Any], k: int) -> List[Any]:
    """
    Linear‑time top‑k frequent element extraction using bucket sort.
    Works for any hashable element type.
    """
    # 1️⃣ Count frequencies
    freq = defaultdict(int)
    for x in nums:
        freq[x] += 1

    # 2️⃣ Build frequency buckets; index = count (0..n)
    n = len(nums)
    buckets: List[List[Any]] = [[] for _ in range(n + 1)]
    for val, cnt in freq.items():
        buckets[cnt].append(val)

    # 3️⃣ Collect results from high frequency to low
    result: List[Any] = []
    for cur_cnt in range(n, 0, -1):          # highest possible count first
        for val in buckets[cur_cnt]:
            result.append(val)
            if len(result) == k:            # stop as soon as we have k items
                return result
    return result  # when k > number of distinct elements
```

**Variant notes**

- *Array counting*: if all values are non‑negative integers `< M` and `M` is small, replace `defaultdict` with a list of length `M` for faster O(1) updates.  
- *Stable ordering*: store the first index of each value while counting; when iterating a bucket, sort its contents by that stored index to preserve original order.  
- *Streaming / sliding window*: maintain a rolling frequency map and rebuild buckets only when the window slides; see the [sliding window pattern](/library/dsa-patterns/sliding-window/).  
- *Multiple queries*: if many top‑k queries are issued on the same static array, compute the buckets once and reuse them; each query then costs O(k).  

## Complexity
- **Time**: `O(n)` – one pass to build `freq`, one pass to distribute into buckets, and a final pass that stops after `k` elements have been collected. The worst‑case scan of all buckets is still `O(n)` because the total number of bucket slots equals `n+1`.  
- **Space**: `O(n)` – `freq` holds at most `n` distinct keys; `buckets` holds `n+1` lists whose combined length is exactly the number of distinct keys (≤ `n`). No additional logarithmic structures are allocated.  

## Classic problems
1. **Top‑K frequent words in a document** – count each word, bucket by count, then output the `k` most common. The insight is that word frequencies are bounded by the total word count.  
2. **Mode of an array** – a special case with `k = 1`; the highest non‑empty bucket directly gives the mode.  
3. **Frequency‑sorted characters** – given a string, output its characters ordered by decreasing frequency; buckets hold characters for each count.  
4. **Rearrange string to avoid adjacent duplicates** – after counting, place the most frequent characters in even indices; bucket order tells which character to place next.  
5. **Most common error codes in server logs** – treat each log line’s error code as an element; bucket sort yields the top‑k codes without a heap.  
6. **Histogram equalisation in image processing** – count pixel intensities, bucket by frequency, then compute cumulative distribution; the bucket step is identical to the top‑k pattern.  
7. **K‑most frequent queries in a sliding window** – maintain a sliding window frequency map, rebuild buckets when the window moves; each window’s answer is obtained in O(k).  
8. **Finding the top‑k most accessed URLs in a web‑traffic dump** – count URL occurrences, bucket, and extract; the pattern scales linearly with the number of log entries.  

## Common bugs
- **Off‑by‑one bucket size** – forgetting that an element can appear `n` times leads to an index error; allocate `n+1` slots.  
- **Assuming `k` ≤ distinct count** – when `k` exceeds the number of unique elements, the loop must return all elements rather than truncating prematurely.  
- **Mutating the input while counting** – modifying `nums` inside the counting loop corrupts the frequency map; always iterate over a read‑only view.  
- **Using a list for counts with non‑integer keys** – hashable but non‑numeric keys (e.g., strings) require a dictionary; a plain list would raise a `TypeError`.  
- **Neglecting empty buckets** – iterating over every bucket is fine, but performing inner work on empty lists wastes time; a simple `if not bucket: continue` guard keeps the constant factor low.  
- **Incorrect handling of ties** – when multiple elements share the same frequency, the order of appearance may be unspecified; decide whether any order is acceptable or enforce stability.  

## Frequently asked questions

### Why is a heap not always the best choice?
A min‑heap of size `k` gives `O(n log k)` time, which is asymptotically slower than the linear bucket method when `k` grows proportionally to `n`. Moreover, heap code incurs extra pointer manipulation and does not provide deterministic ordering for equal frequencies, whereas bucket sort yields a clear high‑to‑low order.

### Does the algorithm require the values to be integers?
No. The counting step works with any hashable type (strings, tuples, custom objects with `__hash__`). Only the bucket index—frequency—must be an integer, and frequencies are naturally bounded by `n`.

### How does this relate to the [hash map counting patterns](/library/dsa-patterns/hash-map-counting-patterns/) page?
Both start by building a frequency map. The bucket‑sort pattern extends the counting pattern by translating the map into an array indexed by count, enabling O(1) access to all elements with a given frequency and thus linear extraction of the top‑k.

### Can the pattern be combined with the two‑pointer technique?
Yes. After bucketising, you may need to partition the original array into “high‑frequency” and “low‑frequency” regions. A two‑pointer sweep can place all elements from the top‑k buckets at the front of the array in-place, useful when you must return the original list reordered rather than a new list.

### What if the input size is huge and memory is constrained?
When `n` is too large for an auxiliary `O(n)` bucket array, consider a **count‑min sketch** to approximate frequencies, then extract the top‑k candidates using a small heap. This sacrifices exactness but retains sub‑linear memory.  

### How would you adapt the algorithm for a streaming scenario where the data never ends?
Maintain a running frequency dictionary and periodically rebuild the bucket structure (e.g., every `B` new items). For real‑time top‑k queries, you can keep a min‑heap of size `k` alongside the dictionary; the heap is updated only when a frequency crosses the current kth threshold, keeping amortised cost low while still using the bucket idea for batch recomputation.  

---  

*Related patterns*: The bucket‑sort approach pairs naturally with the [binary search on answer space](/library/dsa-patterns/binary-search-on-answer-space/) technique when you need to find the smallest frequency `f` such that at least `k` elements have frequency ≥ `f`. It also complements the [heap priority queue tricks](/library/dsa-patterns/heap-priority-queue-tricks/) page for hybrid solutions where exact linear time is impossible due to external constraints.
