---
title: Graph cycle detection algorithms
description: Learn to detect cycles in graphs using DFS, Union‑Find, and Kahn's algorithm, understand their invariants, templates, complexities, and typical interview...
track: dsa
updated: 2027-01-02
review: passed
---
Graph cycle detection is a recurring interview pattern that turns naïve exponential checks into linear‑time solutions.  
By exploiting traversal order or component merging, you can decide whether a directed or undirected graph contains a cycle in O(V + E).

## How to recognise it
- The problem asks whether a given graph (directed or undirected) is **acyclic** or asks to “detect a loop”, “find a deadlock”, or “validate a prerequisite ordering”.
- Input size is up to 10⁵ – 10⁶ edges, ruling out brute‑force enumeration of all paths.
- Constraints mention “no cycles”, “must be a DAG”, or “return true/false if a cycle exists”.
- The graph is presented as adjacency lists, edge list, or parent‑child pairs rather than a matrix.

## The core idea
All three algorithms maintain an **invariant** that a visited structure never contradicts the definition of a cycle:

*DFS (undirected)* – during depth‑first search, an edge to a visited vertex that is **not** the immediate parent indicates a back‑edge, i.e. a cycle.  
*DFS (directed)* – a back‑edge to a vertex currently on the recursion stack signals a cycle. The invariant: vertices on the stack form a simple path with no repeats.  

*Union‑Find* – each edge connects two vertices; if they already belong to the same set, adding the edge would create a cycle. The invariant: each set represents a forest (acyclic component).  

*Kahn's algorithm* – repeatedly remove vertices with indegree 0. If after processing all vertices some remain, those vertices belong to a directed cycle. The invariant: all removed vertices are guaranteed to be outside any cycle.

## Template
```python
from collections import defaultdict, deque

def has_cycle_undirected(n, edges):
    """DFS cycle detection for an undirected graph."""
    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)

    visited = [False] * n

    def dfs(u, parent):
        visited[u] = True
        for v in graph[u]:
            if not visited[v]:
                if dfs(v, u):
                    return True
            elif v != parent:          # back‑edge to a visited node ≠ parent
                return True
        return False

    for i in range(n):
        if not visited[i] and dfs(i, -1):
            return True
    return False


def has_cycle_directed_dfs(n, edges):
    """DFS with recursion stack for a directed graph."""
    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)

    visited = [0] * n          # 0=unvisited, 1=visiting, 2=visited

    def dfs(u):
        visited[u] = 1
        for v in graph[u]:
            if visited[v] == 0:
                if dfs(v):
                    return True
            elif visited[v] == 1:   # back‑edge to node on stack
                return True
        visited[u] = 2
        return False

    for i in range(n):
        if visited[i] == 0 and dfs(i):
            return True
    return False


def has_cycle_union_find(n, edges):
    """Union‑Find (Disjoint Set) for an undirected graph."""
    parent = list(range(n))
    rank = [0] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]   # path compression
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx == ry:
            return False          # cycle detected
        if rank[rx] < rank[ry]:
            parent[rx] = ry
        elif rank[rx] > rank[ry]:
            parent[ry] = rx
        else:
            parent[ry] = rx
            rank[rx] += 1
        return True

    for u, v in edges:
        if not union(u, v):
            return True
    return False


def has_cycle_kahn(n, edges):
    """Kahn's topological sort for a directed graph."""
    graph = defaultdict(list)
    indeg = [0] * n
    for u, v in edges:
        graph[u].append(v)
        indeg[v] += 1

    q = deque([i for i in range(n) if indeg[i] == 0])
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in graph[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    return visited != n   # leftover vertices belong to a cycle
```
*Variants*:  
- Use an explicit stack instead of recursion to avoid Python recursion limits.  
- For weighted graphs, the same detection works; edge weights are irrelevant.  
- In Kahn’s algorithm, you can also build the topological order while checking for cycles.

## Complexity
| Algorithm | Time | Space |
|-----------|------|-------|
| DFS (undirected / directed) | O(V + E) – each vertex/edge visited once | O(V) recursion stack + adjacency |
| Union‑Find | O(E α(V)) ≈ O(E) – α is inverse Ackermann, practically constant | O(V) for parent/rank arrays |
| Kahn’s algorithm | O(V + E) – each edge processed when indegree is decremented | O(V + E) for adjacency and indegree array |

All three achieve linear time, which is optimal because any algorithm must inspect every edge in the worst case.

## Classic problems
1. **Course schedule / prerequisite validation** – given pairs (a, b) meaning *a* must precede *b*, decide if all courses can be completed. Kahn’s algorithm yields a topological order; a missing order means a cycle.  
2. **Detect deadlock in resource allocation graph** – vertices are processes/resources, directed edges are requests/allocations. A cycle indicates a deadlock; use DFS or Kahn.  
3. **Redundant connection** – an undirected tree receives one extra edge; the edge that creates a cycle must be removed. Union‑Find finds the first edge whose endpoints are already connected.  
4. **Friend circle consistency** – given “A is friend of B” statements, detect contradictory relationships that would form a cycle in a bipartite model; Union‑Find with parity can be extended.  
5. **Word ladder with forbidden loops** – when building transformation graphs, ensure the BFS search does not revisit a node already on the current path; a simple visited set (DFS invariant) prevents cycles.  
6. **Electrical circuit validation** – in a schematic of wires (undirected), a short circuit corresponds to a cycle connecting two voltage sources; Union‑Find detects it efficiently.  
7. **Package manager dependency resolution** – packages depend on others; a cycle makes installation impossible. Kahn’s algorithm is the standard check.  
8. **Network routing loop detection** – routers exchange next‑hop information; a directed graph of routes must be acyclic; DFS on the routing table reveals loops.

## Common bugs
- **Off‑by‑one in parent check** for undirected DFS – forgetting to ignore the immediate parent leads to false positives.  
- **Recursion depth** – Python’s default recursion limit (~1000) may be exceeded for deep graphs; switch to an explicit stack.  
- **Incorrect indegree initialization** – forgetting to count multiple incoming edges yields a wrong Kahn result.  
- **Union‑Find without path compression** – leads to near‑linear per‑operation cost, turning the algorithm into O(E · V).  
- **Mutating the adjacency list while iterating** – e.g., removing edges during DFS breaks the loop. Use a copy or iterate over a static list.

## Frequently asked questions

### How do I choose between DFS and Union‑Find for an undirected graph?
DFS is straightforward when you already have an adjacency list and need to explore connectivity for other reasons. Union‑Find shines when edges arrive online or when you only need to know *whether* a cycle exists without traversing the whole structure.

### Can Kahn’s algorithm be used on undirected graphs?
No. Kahn relies on indegree 0 vertices, a concept defined for directed edges. For undirected graphs you must use DFS or Union‑Find.

### What if the graph is not connected?
All three algorithms handle disconnected components: DFS loops over every vertex, Union‑Find processes each edge regardless of component, and Kahn starts with all indegree‑0 vertices, which includes isolated nodes.

### How does the recursion‑stack invariant differ from the visited‑set invariant?
The visited‑set only records that a node was seen at some point. The recursion‑stack (or colour 1) records that a node is *currently* on the path being explored; a back‑edge to a node on the stack proves a cycle, while an edge to a fully visited node does not.

### Is it safe to reuse the same adjacency structure for both DFS and Kahn?
Yes, but Kahn mutates indegree counts, not the adjacency list. If you need the original graph later, copy the indegree array before running Kahn.

### How do I adapt these algorithms for weighted graphs with parallel edges?
Cycle detection ignores weights; parallel edges are treated as separate edges. In an undirected graph, two parallel edges between the same vertices form a 2‑cycle, which Union‑Find will flag on the second insertion. In directed graphs, parallel edges do not affect the DFS invariant.
