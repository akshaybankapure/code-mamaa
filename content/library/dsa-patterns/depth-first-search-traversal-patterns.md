---
title: Depth-first search traversal patterns
description: Learn recursive and iterative depth‑first search, backtracking techniques, and how to apply them to tree and graph path problems efficiently.
track: dsa
updated: 2026-12-31
review: passed
---
Depth‑first search (DFS) explores a structure by following one branch as far as possible before backtracking.  
When a problem asks for all paths, connectivity, or combinatorial configurations, DFS turns an exponential‑time brute force into a systematic, often linear‑time traversal.

## How to recognise it
- The statement talks about **paths**, **components**, **cycles**, or **all possible configurations** in a tree or graph.  
- Constraints allow O(V + E) or O(N) time, ruling out naïve enumeration of subsets.  
- The required output is a collection of sequences (e.g., all root‑to‑leaf paths, all simple cycles).  
- The graph may be implicit (e.g., a maze) or explicit adjacency list/matrix.  
- The problem mentions “no shortest‑path guarantee” or “any valid solution is acceptable”, which fits DFS’s depth‑first guarantee rather than BFS’s level order.

## The core idea
DFS maintains the invariant *“the current recursion stack (or explicit stack) always represents a simple path from the start node to the node on top of the stack”*.  
When we move to a neighbour, we extend the path; when we backtrack, we remove the last vertex, restoring the invariant.  
For backtracking problems the invariant is extended to *“the partial solution stored on the stack satisfies all constraints so far”*; every time we add a choice we check feasibility, and on return we undo the choice.

## Template
```python
def dfs(start, graph):
    """
    Generic DFS template.
    graph: dict {node: [neighbour, ...]}
    Returns list of visited nodes in discovery order.
    """
    visited = set()
    order = []

    def _dfs(u):
        visited.add(u)                # enter node, invariant holds
        order.append(u)
        for v in graph.get(u, []):
            if v not in visited:      # avoid cycles / repeated work
                _dfs(v)               # recurse, path extended by v
        # leaving u: backtrack automatically when function returns

    _dfs(start)
    return order
```

*Iterative version*: replace the inner function with a stack `stack = [(start, iter(graph[start]))]` and manage backtracking manually.  
*Path‑recording*: keep a list `path` that is appended before the recursive call and popped after it returns.  
*Backtracking with state*: pass a mutable `state` object (e.g., a list of chosen numbers) and undo the last modification after each recursive branch.  

## Complexity
- **Time**: O(V + E) for a graph with V vertices and E edges; each edge is examined once in an undirected graph (twice overall) and each vertex is entered once.  
- **Space**: O(V) for the recursion stack or explicit stack plus the `visited` set. In a tree the depth equals the height, so space is O(h) where h ≤ V.  

The linear time comes from the invariant that we never revisit a visited node; the linear space follows from the maximum depth of recursion being bounded by the longest simple path.

## Classic problems
1. **All root‑to‑leaf paths in a binary tree** – DFS builds each path while descending; when a leaf is reached the current path is recorded.  
2. **Detect a cycle in a directed graph** – DFS tracks recursion stack; encountering a node already on the stack indicates a back edge and thus a cycle.  
3. **Word search on a board** – Treat the board as a graph of cells; backtracking DFS tries each direction, marking cells temporarily to avoid reuse.  
4. **Number of islands** – Each unvisited land cell starts a DFS that floods the whole island, counting one component per start.  
5. **Topological sort** – Post‑order DFS appends nodes after exploring all outgoing edges; reversing the list yields a valid ordering.  
6. **All permutations of a list** – Backtracking DFS swaps elements in place, recursing on the suffix, and swaps back on return.  
7. **Maze solving (any path)** – Implicit graph of open cells; DFS returns the first found path, which is not guaranteed to be shortest.  
8. **Longest path in a DAG** – Combine DFS with DP memoisation; each node’s longest distance is the max of its successors plus edge weight.

## Common bugs
- **Off‑by‑one in adjacency iteration** – forgetting to skip the parent in an undirected graph leads to immediate back‑edges and infinite recursion.  
- **Mutating shared structures** – appending to a global `path` without popping on backtrack produces duplicated entries.  
- **Incorrect resetting of visited for separate components** – when counting islands, re‑initialising `visited` for each component would cause over‑counting; instead, maintain a single global `visited` set across all components.  
- **Stack overflow on deep recursion** – very deep trees (e.g., a linked‑list shaped graph) may exceed Python’s recursion limit; switch to iterative stack.  
- **Incorrect handling of duplicate neighbours** – if the adjacency list contains parallel edges, the visited check must be before recursing, not after.

## Frequently asked questions

### When should I prefer iterative DFS over recursive DFS?
Iterative DFS avoids Python’s recursion depth limit and gives explicit control over the stack, which is useful for graphs with >10⁴ depth or when you need to store additional per‑node information alongside the stack frame.

### How does DFS differ from backtracking?
DFS is a traversal technique; backtracking adds a feasibility check at each step and undoes decisions when a branch fails. All backtracking algorithms are DFS‑like, but not all DFS traversals perform constraint pruning.

### Can DFS be used to find the shortest path?
No. DFS explores depth first and may return a longer path before the shortest one. For unweighted shortest paths use BFS ([Breadth‑first search for shortest path](/library/dsa-patterns/breadth-first-search-shortest-path/)). Weighted shortest paths require Dijkstra or Bellman‑Ford.

### How do I handle graphs with parallel edges or self‑loops?
Self‑loops should be ignored in the visited check because they do not advance the path. Parallel edges are safe if you keep the visited set; the first edge will mark the neighbour as visited, subsequent parallel edges will be skipped.

### Is it safe to modify the input graph during DFS?
Generally avoid mutating the original adjacency structure; it can corrupt later traversals. If you need to mark edges as “used”, keep a separate `used` set or work on a copy.

### How does DFS relate to other patterns like two‑pointer or sliding window?
DFS solves connectivity and combinatorial enumeration, while two‑pointer and sliding‑window patterns target linear‑order constraints on arrays. When a problem mixes ordering with graph structure, you may first use DFS to extract a sequence and then apply a sliding‑window or two‑pointer technique on that sequence.
