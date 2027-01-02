---
title: Union‑find (disjoint set) template
description: Master the Union‑Find (disjoint set) pattern with path compression, union by rank, and see detailed examples such as dynamic connectivity and Kruskal’s MST.
track: dsa
updated: 2026-12-31
review: passed
---
Union‑Find maintains a collection of disjoint sets and supports two primitive operations—**find** (return the representative of the set containing an element) and **union** (merge two sets). By replacing naïve graph traversals with these near‑constant‑time amortised operations, problems that would otherwise require repeated BFS/DFS become linear‑or‑near‑linear and scale to millions of elements.

## How to recognise it
- The statement talks about *components*, *clusters*, *friend circles*, or *connected groups* that evolve as edges are added.  
- You are asked to answer many queries of the form “are *x* and *y* in the same group?” after a sequence of *merge* operations.  
- The input size is large (≥ 10⁵) and a naïve per‑query DFS/BFS would be `O(n+m)` each, which is too slow.  
- The problem may involve detecting cycles while edges are added, or building a structure (e.g., MST) where you must avoid connecting vertices already in the same component.  
- Often the graph is undirected and edges are processed **offline** (all known before queries) or **online** (queries interleaved with unions).  

## The core idea
Represent each set as a rooted tree. Every node stores a pointer to its parent; the root points to itself and serves as the canonical identifier for the set.

- **Invariant**: For any element `v`, following `parent` pointers repeatedly reaches a unique root `r`. All elements whose root is `r` belong to the same set, and no element belongs to two different roots.  
- **Find** walks up the parent chain until the root is reached. While unwinding, it rewires each visited node directly to the root – this is *path compression*. It does not change the set partition, only the shape of the tree.  
- **Union** first finds the two roots `rx` and `ry`. If they are equal the elements are already connected; otherwise it attaches the shallower tree under the deeper one. *Union by rank* (or size) stores an auxiliary value (`rank` ≈ tree height) and always makes the lower‑rank root a child of the higher‑rank root, guaranteeing that the height grows at most logarithmically.  

Together these heuristics give an amortised cost of `α(n)` per operation, where `α` is the inverse Ackermann function—practically a constant for any input that fits in memory.

## Template
```python
class UnionFind:
    """Disjoint‑set union with path compression and union by rank."""
    def __init__(self, n: int):
        # parent[i] = i initially, rank[i] = 0 (tree height estimate)
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        """Return the root of x, applying path compression."""
        # Recursive version – concise and easy to verify
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])   # compress on the way back
        return self.parent[x]

    def union(self, x: int, y: int) -> bool:
        """Merge the sets containing x and y.
        Returns True if a merge happened, False if already in the same set."""
        xr, yr = self.find(x), self.find(y)
        if xr == yr:
            return False                     # already connected
        # Attach lower‑rank tree under higher‑rank tree
        if self.rank[xr] < self.rank[yr]:
            self.parent[xr] = yr
        elif self.rank[xr] > self.rank[yr]:
            self.parent[yr] = xr
        else:
            self.parent[yr] = xr
            self.rank[xr] += 1               # height increases only on tie
        return True
```

*One‑line variants*  
- **Union by size**: replace `rank` with `size` (initialised to 1) and attach the **smaller** size to the **larger**; update `size[root] += size[child]`.  
- **Iterative find**: use a while‑loop to locate the root, then a second pass to compress; avoids recursion depth limits.  
- **Weighted quick‑union**: store the **size** of each component and always attach the **smaller** tree to the **larger** one; this yields the same amortised bound as rank‑based union.  

## Complexity
- **Time**: Each `find` or `union` runs in `O(α(n))` amortised, where `α` grows slower than any practical function (α(10⁹) ≈ 4). The total for *m* operations is `O(m α(n))`.  
- **Space**: Two integer arrays of length *n* (`parent` and `rank`/`size`) → `O(n)` auxiliary memory.  
Path compression guarantees that after a `find`, every node on the traversed path points directly to the root, dramatically reducing future costs. Union by rank ensures that the tree height never exceeds `log₂ n`, which bounds the number of pointers examined before compression can take effect.

## Classic problems
1. **Dynamic connectivity** – a stream of edge insertions and connectivity queries; Union‑Find answers each query in almost constant time after each insertion.  
2. **Kruskal’s minimum spanning tree** – sort edges by weight, then iterate; `union` skips edges that would create a cycle, guaranteeing the selected edges form the MST.  
3. **Number of islands** – treat each land cell as a node; union with its four neighbours when it becomes land, then count distinct roots to obtain the island count.  
4. **Redundant connection** – in a graph that is a tree plus one extra edge, the extra edge connects two vertices already sharing a root; detecting this edge solves the problem.  
5. **Friend circles / provinces** – each friendship pair is an edge; after processing all pairs, the number of unique roots equals the number of circles.  
6. **Percolation threshold** – open sites on an *n × n* grid, union adjacent open sites, and maintain two virtual nodes (top and bottom). Percolation occurs when the two virtual nodes share a root.  
7. **Equations possible** – given statements like “a = b” and “a ≠ b”, union all equalities, then verify that no inequality pair has the same root.  
8. **Graph clustering with a weight limit** – binary search on a weight threshold (see [/library/dsa-patterns/binary-search-on-answer-space/](/library/dsa-patterns/binary-search-on-answer-space/)), and for each candidate threshold run Union‑Find on edges ≤ threshold; the number of components tells whether the threshold satisfies the clustering requirement.  

## Common bugs
- **Incorrect initialisation**: forgetting to set `self.parent = list(range(n))` (or an equivalent identity mapping) makes all entries point to the same default value (e.g., 0), causing every element to appear in the same set and breaking all unions.  
- **Path‑compression typo**: writing `self.parent[x] == self.find(self.parent[x])` (comparison) instead of assignment leaves the tree unchanged.  
- **Off‑by‑one indexing**: many interview inputs are 1‑based; allocating `n+1` slots or subtracting 1 from each index prevents out‑of‑range errors.  
- **Returning the wrong boolean**: `union` must return `False` when the two roots are equal; otherwise callers may decrement a component counter incorrectly.  
- **Mutating rank incorrectly**: incrementing `rank` for both roots or for the child root destroys the height invariant and can degrade performance to linear time.  
- **Recursion depth overflow**: a pathological sequence of unions without compression can create a deep chain; switch to the iterative `find` version for `n` > 10⁵.  

## Frequently asked questions

### How does path compression differ from full tree flattening?
Path compression only rewires nodes that lie on the search path of a particular `find` call, making them direct children of the root. Full flattening would require visiting every node in the tree after each union, which is unnecessary and would increase the per‑operation cost.

### When should I use union by size instead of union by rank?
Both achieve the same amortised bound. Union by size is often clearer because the auxiliary array stores the exact number of elements in each subtree, which can be useful if you later need component sizes. Union by rank stores an upper bound on height and may use slightly less memory when component size is not required.

### Can Union‑Find handle deletions of edges or nodes?
The classic structure is *incremental*: it only supports adding edges. Deleting an edge may split a component, which Union‑Find cannot detect. Dynamic connectivity with deletions requires more sophisticated data structures such as link‑cut trees, Euler‑tour trees, or fully dynamic connectivity algorithms.

### Is recursion safe for `find` in production code?
Python’s default recursion limit (~1000) can be hit if a chain of unions creates a deep tree before any compression occurs. Although path compression quickly flattens the tree, the first few `find` calls on a worst‑case input may exceed the limit. An iterative implementation avoids this risk and is recommended for production‑grade solutions.

### How does Union‑Find relate to BFS/DFS traversals?
BFS/DFS explore a component locally each time you need connectivity information, costing `O(|V|+|E|)` per query. Union‑Find maintains a global partition that can be queried in `O(α(n))`. When the same connectivity queries appear many times, Union‑Find is dramatically faster, while BFS/DFS remain useful for problems that require the actual path or distance information.

### Can Union‑Find be combined with other patterns such as binary search on answer space?
Absolutely. For problems that ask for the minimal weight that makes a graph fully connected, you can binary‑search the weight value and, for each candidate, run Union‑Find on all edges ≤ candidate. The check runs in `O(n + m)` (ignoring the near‑constant α factor) per iteration, leading to `O((n+m) log W)` overall, where `W` is the range of possible weights. This composition is a common interview technique.
