---
title: Tree dynamic programming for weighted problems
description: Learn tree DP patterns for weighted independent set, path, and subtree queries, with recognition cues, core idea, template, complexity, classic problems and...
track: dsa
updated: 2027-01-02
review: passed
---
Tree dynamic programming solves optimisation problems on rooted trees by replacing exponential‑time brute force with a single post‑order traversal that aggregates optimal sub‑solutions. It is especially powerful for weighted independent set, longest weighted path, and queries that depend on subtree aggregates.

## How to recognise it
- The input is a **tree** (explicit edges or parent array) and each node carries a **weight** or value.  
- The question asks for a **global optimum** (maximum sum, minimum cost, count) that respects a **local constraint** such as “no two adjacent nodes selected” or “path must be simple”.  
- Brute‑force would enumerate subsets or paths, leading to 2^N or N! complexity.  
- The problem statement mentions **subtree**, **ancestor**, **descendant**, or **path between two nodes** as the unit of decision.  
- Often the answer can be expressed as a function of the answers of the children (or of the parent).

## The core idea
Define a DP state for each node that captures the best achievable value for the subtree rooted at that node under a small set of mutually exclusive conditions.  
The invariant: after processing a node’s children, the DP values stored at the node are optimal for the whole subtree given the condition. Because a tree has no cycles, combining child states once yields the global optimum when the root is processed.

Typical binary states for weighted independent set:  
- `dp0[u]` – best sum in subtree u when u is **not** taken.  
- `dp1[u]` – best sum when u **is** taken (therefore children cannot be taken).  

For longest weighted path you keep the best downward path ending at u and the best overall path seen so far.

## Template
```python
from collections import defaultdict
import sys
sys.setrecursionlimit(10**6)

def tree_dp(n, edges, weight):
    """
    n      : number of nodes (1‑based)
    edges  : list of (u, v) pairs
    weight : list of length n+1, weight[0] unused, weight[i] = weight of node i
    """
    # build adjacency list
    g = defaultdict(list)
    for u, v in edges:
        g[u].append(v)
        g[v].append(u)

    dp0 = [0] * (n + 1)   # u not selected
    dp1 = [0] * (n + 1)   # u selected

    def dfs(u, parent):
        # base: leaf -> dp0 = 0, dp1 = weight[u]
        dp1[u] = weight[u]
        for v in g[u]:
            if v == parent:
                continue
            dfs(v, u)
            dp0[u] += max(dp0[v], dp1[v])   # child may be taken or not
            dp1[u] += dp0[v]                # child cannot be taken
        # example variant: longest weighted path
        # keep two best child contributions to update global answer
        # ...

    dfs(1, 0)                     # assume 1‑based indexing, root at 1
    return max(dp0[1], dp1[1])    # answer for weighted independent set
```
*Variants*:  
- **Weighted longest path** – store `best_down[u]` and update a global `ans` with the sum of the two largest child `best_down` values plus `weight[u]`.  
- **Subtree sum queries** – after the first DFS fill `sub_sum[u] = weight[u] + Σ sub_sum[child]`; answer any subtree query in O(1).  
- **K‑selected nodes** – extend DP dimension to `dp[u][k]` for k selections in the subtree, merging child tables with convolution‑style loops.  

## Complexity
- **Time**: O(N + E) = O(N) for a single DFS; each edge is visited twice. Variants that add a small constant‑size DP per node keep linear time; adding a dimension K yields O(N·K²) (naïve merging) or O(N·K) with optimized transitions.  
- **Space**: O(N) for adjacency list and DP arrays; recursion stack adds O(tree height) ≤ O(N) in worst case, but can be converted to an explicit stack.

## Classic problems
1. **Maximum weight independent set on a tree** – choose a subset of nodes with no two adjacent, maximise total weight. Key insight: a node’s inclusion forces all children to be excluded.  
2. **Tree diameter with node weights** – longest weighted simple path in a tree. Key insight: the optimal path either lies entirely in a child subtree or passes through the current node joining two best downward paths.  
3. **Subtree sum / subtree maximum** – answer queries like “sum of values in the subtree of x”. Key insight: a single post‑order accumulation stores the exact aggregate for every node.  
4. **Tree knapsack** – each node has a cost and profit, select any subset of nodes with total cost ≤ C maximising profit. Key insight: DP over the cost dimension per node, merging child tables like a knapsack.  
5. **Vertex cover on a tree** – minimum number of vertices covering all edges. Key insight: similar to independent set but with opposite selection rule; DP states `cover` vs `not cover`.  
6. **Tree path with exactly K edges** – count or maximise weight of paths of length K. Key insight: maintain for each node the best value for each possible depth up to K and combine children.  
7. **Maximum sum of values on a simple path that must include the root** – variant of longest path where one endpoint is fixed. Key insight: only need the best downward path from each child.  
8. **Parity constrained subtree selection** – select nodes so that each subtree has even/odd count of selected nodes. Key insight: DP state includes parity, combine children with XOR‑like rule.

## Common bugs
- **Off‑by‑one in indexing** – tree nodes often 1‑based; allocate arrays of size `n+1`.  
- **Forgetting to exclude parent** – in an undirected adjacency list, failing to skip `parent` creates infinite recursion.  
- **Mutating shared lists** – reusing a list for child DP results leads to incorrect accumulation; always create a fresh list per node.  
- **Stack overflow on deep trees** – recursion depth may exceed Python limit; either raise the limit or use an explicit stack.  
- **Incorrect base case for leaves** – forgetting to initialise `dp1[u]` with `weight[u]` yields zero when node is taken.

## Frequently asked questions

### How does tree DP differ from standard DP on arrays?
Tree DP processes a hierarchical structure rather than a linear order, so the recurrence combines results from *multiple* children instead of a single predecessor. The invariant is defined per subtree, not per prefix.

### Can I apply this pattern to a forest (multiple trees)?
Yes. Run the DFS on each connected component and combine the results, e.g., sum the independent‑set values of each tree or take the maximum across components for a global optimum.

### When should I use iterative DFS instead of recursion?
If the tree depth can be O(N) (e.g., a line), recursion may hit the Python recursion limit. An explicit stack avoids this and gives the same O(N) time and space.

### Is memoisation necessary if I already store DP values in arrays?
No. The DP values are computed exactly once during the post‑order traversal, so additional memoisation adds overhead without benefit.

### How do I extend the template to handle edge‑weighted trees?
Treat edge weights as part of the transition: when moving from parent u to child v, add the edge weight to the child's contribution before merging into the parent’s DP state.

### Can I combine tree DP with other patterns like binary search on answer space?
Often yes. For problems that ask “minimum X such that a feasible selection exists”, binary‑search X and run a feasibility check using tree DP in O(N log range).  

---  

For related traversal techniques see the [depth‑first search traversal patterns](/library/dsa-patterns/depth-first-search-traversal-patterns/).
