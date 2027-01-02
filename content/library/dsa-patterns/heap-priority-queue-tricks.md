---
title: Heap priority queue tricks
description: Learn how to apply heap‑based priority‑queue patterns for k‑th largest, merging k sorted lists and related problems, with templates, complexity analysis and...
track: dsa
updated: 2026-12-31
review: passed
---
Heap‑based priority‑queue patterns turn naïve O(n · k) or O(n log n) solutions into O(n log k) or O(n log n) by keeping only the most relevant elements in a min‑ or max‑heap. This section shows how to recognise the pattern, the invariant that guarantees correctness, and reusable code for common variants.

## How to recognise it
- The problem asks for the *k*‑th largest/smallest element, top *k* items, or “merge k sorted streams”.
- Input size is large (≥10⁵) and a full sort would be O(n log n) but only a subset of elements matters.
- Constraints mention “online” or “streaming” data where you cannot store everything.
- The statement includes “maintain a running list of best/worst values” or “output in sorted order while reading”.
- Typical phrasing: “Find the median after each insertion”, “Return the smallest range covering at least one element from each list”.

## The core idea
Maintain a heap that stores at most *k* elements satisfying the problem’s ordering.  
**Invariant:** after processing the first *i* items, the heap contains exactly the *k* most extreme elements (largest for a min‑heap, smallest for a max‑heap) among those *i* items, and its root is the current answer (k‑th extreme). For merging k sorted lists, the heap holds the smallest un‑output element from each list, guaranteeing the next global minimum at the root.

Because the heap size never exceeds *k*, each insertion or extraction costs O(log k). The invariant ensures that discarding any element beyond the heap would never affect the final answer.

## Template
```python
import heapq
from typing import List, Iterable, Tuple

def heap_top_k(iterable: Iterable[int], k: int, *, largest: bool = False) -> List[int]:
    """
    Return the k largest (largest=True) or k smallest (largest=False) elements
    from an iterable using a heap of size at most k.
    """
    if k <= 0:
        return []

    heap: List[int] = []

    if largest:
        # Min‑heap that keeps the k largest elements; root is the k‑th largest.
        for x in iterable:
            if len(heap) < k:
                heapq.heappush(heap, x)
            else:
                if x > heap[0]:
                    heapq.heapreplace(heap, x)
        # Return in descending order for consistency with “largest”.
        result = sorted(heap, reverse=True)
    else:
        # Max‑heap (implemented with negated values) that keeps the k smallest elements.
        for x in iterable:
            if len(heap) < k:
                heapq.heappush(heap, -x)
            else:
                # heap[0] is the most negative value → the largest among the k smallest.
                if -x > heap[0]:          # i.e., x < -heap[0]
                    heapq.heapreplace(heap, -x)
        result = sorted([-v for v in heap])   # ascending order for “smallest”
    return result

def merge_k_sorted(lists: List[List[int]]) -> List[int]:
    """
    Merge k sorted lists into a single sorted list using a min‑heap.
    Each heap entry is (value, list_index, element_index).
    """
    heap: List[Tuple[int, int, int]] = []
    for i, lst in enumerate(lists):
        if lst:                     # ignore empty lists
            heapq.heappush(heap, (lst[0], i, 0))

    merged: List[int] = []
    while heap:
        val, li, ei = heapq.heappop(heap)
        merged.append(val)
        if ei + 1 < len(lists[li]):
            heapq.heappush(heap, (lists[li][ei + 1], li, ei + 1))
    return merged
```
*Variants*:  
- **k‑th largest in a stream** – return `heap[0]` after each insertion.  
- **Running median** – keep two heaps (max‑heap for lower half, min‑heap for upper half).  
- **Smallest range covering elements from each list** – heap stores current heads and tracks max value seen.

## Complexity
- **Top‑k selection**: O(n log k) time, O(k) extra space. Each of the n items triggers at most one push and possibly one pop, both O(log k).  
- **Merging k sorted lists**: O(N log k) time, where N is the total number of elements across all lists, and O(k) space for the heap plus O(N) for the output array. The heap never holds more than one element per list.

The logarithmic factor stems from maintaining the heap property; the linear factor comes from scanning the input exactly once.

## Classic problems
1. **Find the k‑th largest element** – Use a min‑heap of size k; the root after processing all numbers is the answer.  
2. **Top k frequent words** – First count frequencies with a hash map, then keep a min‑heap of size k ordered by (frequency, word).  
3. **Merging k sorted arrays** – Initialise the heap with the first element of each array; repeatedly extract the minimum and push the next element from the same array.  
4. **Smallest range covering at least one element from each of k lists** – Similar to merge, but track the current maximum and update the best range when the heap’s minimum moves.  
5. **Running median of a data stream** – Maintain a max‑heap for the lower half and a min‑heap for the upper half; the median is either the root of one heap or the average of both roots.  
6. **K closest points to the origin** – Use a max‑heap of size k storing squared distances; discard points farther than the current farthest in the heap.  
7. **Find the minimum cost to connect ropes** – Repeatedly pop the two smallest lengths from a min‑heap, sum them, push the result back; total cost is the sum of all intermediate sums.  
8. **Sliding window maximum** – Although often solved with a deque, a max‑heap with lazy deletion also works; each window slide inserts a new element and marks the outgoing one as invalid.  

## Common bugs
- **Off‑by‑one in heap size** – forgetting to handle the case when `k` equals the number of processed elements; the heap should still contain exactly k items.  
- **Negating values for a max‑heap** – failing to convert back when returning results, leading to sign errors.  
- **Empty input lists in merge** – pushing `lists[i][0]` without checking emptiness raises `IndexError`.  
- **Stale entries in the sliding‑window‑heap variant** – not discarding elements that have left the window causes the root to be outdated.  
- **Mutating the original list while iterating** – modifying the source array inside the loop can break the invariant.

## Frequently asked questions

### How does a heap differ from sorting the whole array?
Sorting costs O(n log n) regardless of k, while a heap keeps only the k most relevant items, giving O(n log k). When k ≪ n, the heap approach is asymptotically faster and uses less memory.

### When should I use a min‑heap versus a max‑heap?
Use a **min‑heap** when you need the *k* smallest elements or when merging sorted ascending lists. Use a **max‑heap** (or a min‑heap with negated keys) for the *k* largest elements or for the running median’s lower half.

### Can I replace the heap with a balanced BST?
A balanced binary search tree also offers O(log k) insert/delete, but the constant factor is higher and code is more verbose. Heaps are preferred when only the extreme element (root) is needed.

### How do I handle duplicate values?
The heap stores each occurrence separately, so duplicates are naturally handled. For problems that require unique results (e.g., top k distinct numbers), combine the heap with a `set` to filter duplicates before insertion.

### Is the heap approach online?
Yes. Because each element is processed once and the heap size is bounded, you can answer queries after any prefix of the input, which is essential for streaming or real‑time interview questions.

### How does this pattern interact with other patterns like sliding window or two‑pointer?
When a problem asks for the maximum in each sliding window, the heap variant can be combined with the [sliding window pattern](/library/dsa-patterns/sliding-window/). However, a deque often yields O(n) time, while a heap gives O(n log k). Similarly, the two‑pointer technique may pre‑filter candidates before they enter the heap, reducing the effective n.
