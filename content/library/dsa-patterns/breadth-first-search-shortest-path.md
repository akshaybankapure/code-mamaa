---
title: Breadth-first search for shortest path
description: Master BFS for shortest paths in unweighted graphs and grids, learn to spot the pattern, use a robust Python template, and sidestep typical bugs.
track: dsa
updated: 2026-12-31
review: passed
---
Breadth‑first search (BFS) expands a graph level by level. In unweighted graphs this traversal yields the minimum number of edges from a source to every reachable vertex, turning exponential brute‑force search into linear time.

## How to recognise it
- The problem asks for the *shortest* number of steps/edges in an unweighted graph, maze, or grid.  
- Input is a set of vertices with adjacency lists, or an `m × n` matrix with 4‑directional moves.  
- Constraints allow `O(V+E)` or `O(m·n)` solutions but not `O(2^V)` exhaustive search.  
- Typical phrasing: “minimum moves”, “fewest hops”, “level order traversal”, “distance from start to target”, “time until all cells are infected”.  
- Often mentions “each move costs the same” or “all edges have weight 1”.  

## The core idea
BFS maintains a queue of frontier vertices. The invariant: **all nodes dequeued at depth `d` are exactly those at distance `d` from the source**. When a node is first visited we record its distance; any later discovery would be longer, so we can ignore it. Because the queue processes vertices in FIFO order, the first time we encounter the target we have the optimal path length. The invariant also guarantees that every vertex is visited at most once, giving linear complexity.

## Template
```python
from collections import deque
from typing import Callable, Deque, Iterable, Tuple, Set, Any

def bfs_shortest_path(
    start: Any,
    is_target: Callable[[Any], bool],
    neighbours: Callable[[Any], Iterable[Any]],
) -> int:
    """
    Generic BFS returning the distance to the first target node.
    Parameters
    ----------
    start : hashable
        Starting vertex or coordinate.
    is_target : function
        Returns True for the goal vertex.
    neighbours : function
        Yields adjacent vertices for a given node.
    Returns
    -------
    int
        Minimum number of edges from start to a target,
        or -1 if the target cannot be reached.
    """
    # Queue holds (node, distance_from_start)
    q: Deque[Tuple[Any, int]] = deque()
    q.append((start, 0))

    visited: Set[Any] = {start}

    while q:
        node, dist = q.popleft()
        if is_target(node):
            return dist
        for nb in neighbours(node):
            if nb not in visited:
                visited.add(nb)          # mark before enqueuing to avoid repeats
                q.append((nb, dist + 1))
    return -1
```

**Variant notes**

* **Grid BFS** – `neighbours` checks four directions, validates `0 ≤ x < rows` and `0 ≤ y < cols`, and skips cells marked as walls (`grid[x][y] == 1`).  
* **Multi‑source BFS** – initialise `q` with all sources at distance 0 and `visited` with the same set; useful for “nearest exit” or “rotting oranges”.  
* **Path reconstruction** – keep a `parent: dict[Any, Any]` mapping each discovered node to its predecessor; after reaching the target backtrack to build the full route.  
* **Bidirectional BFS** – run two simultaneous BFS fronts from start and target; stop when the fronts intersect. This reduces explored nodes roughly to `O(b^{d/2})` where `b` is branching factor and `d` is distance.  
* **Weighted unit‑cost graph** – if every edge weight equals 1, BFS is equivalent to Dijkstra with a bucket queue; no priority queue needed.  

## Complexity
- **Time**: `O(V + E)` for a generic adjacency‑list graph, because each vertex is dequeued once and each edge examined once. In an `m × n` grid this becomes `O(m·n)` as each cell has at most four edges.  
- **Space**: `O(V)` for the `visited` set and the queue. In the worst case the queue may hold up to all vertices; for an `m × n` grid the frontier size is at most `O(m + n)` (the perimeter of the explored region), which is still linear in the number of vertices `O(m·n)`.  

The linear bounds stem directly from the invariant: no vertex is processed more than once, and each edge contributes a constant amount of work when its incident vertex is expanded.

## Classic problems
1. **Shortest path in a maze** – find the minimum number of steps from entrance to exit in a 2‑D array of walls (`1`) and open cells (`0`). BFS expands outward until the exit is reached, guaranteeing the fewest moves.  
2. **Knight’s minimum moves** – on an `8 × 8` chessboard compute the fewest knight jumps from a start square to a target. Each board square is a vertex; the eight L‑shaped moves are edges of equal cost.  
3. **Word ladder** – transform a start word into an end word by changing one letter at a time, each intermediate word must exist in a dictionary. Treat each word as a vertex; edges connect words differing by one character. BFS yields the shortest transformation sequence.  
4. **Rotting oranges** – each minute, fresh oranges adjacent to a rotten one become rotten. Initialise BFS with all rotten cells; the distance value at the last fresh orange equals the total minutes required.  
5. **Nearest exit in a labyrinth** – given multiple exits, compute for every cell the distance to the closest exit. Multi‑source BFS from all exits fills the distance map in a single pass.  
6. **Minimum number of jumps in a 1‑D array** – position `i` can jump up to `arr[i]` steps forward. Model each index as a vertex; edges go to all reachable forward indices. BFS finds the fewest jumps to reach the last index.  
7. **Network delay time (uniform delay)** – a signal propagates across edges that all take one unit of time. BFS from the source computes the time when the farthest node receives the signal.  
8. **Island perimeter via water expansion** – start BFS from a virtual water cell outside the map, count how many times a water cell touches land; each such contact contributes one unit to the perimeter, avoiding double counting.  

## Common bugs
- **Off‑by‑one in neighbour generation** – forgetting to test `x < rows` or `y < cols`, or accidentally including diagonal neighbours when only orthogonal moves are allowed.  
- **Re‑adding visited nodes** – marking a node as visited *after* dequeuing rather than before enqueuing can cause the same node to enter the queue multiple times, turning linear time into exponential.  
- **Mutable default arguments** – defining `def bfs(..., visited=set()):` reuses the same set across calls, leading to incorrect results on subsequent invocations.  
- **Target check order** – performing the `is_target` test after expanding neighbours may return a longer path; the check must happen immediately after popping from the queue.  
- **Empty input or start‑equals‑target** – the algorithm should return `0` without entering the loop; forgetting this edge case yields `-1` incorrectly.  
- **Incorrect handling of obstacles** – in grid problems, treating a wall cell as traversable or forgetting to skip it leads to paths that cross forbidden areas.  

## Frequently asked questions

### How does BFS differ from Dijkstra’s algorithm?
BFS assumes every edge has the same weight (typically 1). The FIFO queue therefore processes vertices in non‑decreasing distance order, making the first visit optimal. Dijkstra uses a priority queue to handle arbitrary non‑negative weights; BFS can be viewed as Dijkstra with a bucket queue of size 1.

### Can BFS be used on weighted graphs if I only need the number of edges?
Yes. If the metric of interest is hop count rather than total weight, BFS ignores the actual edge costs and returns the minimum number of edges. The result may not be optimal for weighted distance but is correct for edge count.

### When should I prefer a `deque` over a list for the queue?
`collections.deque` provides `O(1)` `popleft` and `append` operations. A Python list requires `O(n)` time to pop from the front because all remaining elements must be shifted. For any non‑trivial graph, the deque is essential to keep the overall complexity linear.

### How do I reconstruct the actual shortest path after BFS finishes?
Maintain a dictionary `parent` where `parent[nb] = node` at the moment you enqueue `nb`. When the target is dequeued, follow `parent` links backwards from the target to the start, then reverse the list. This adds only `O(V)` extra memory.

### Is it safe to store the whole visited set for very large sparse graphs?
For interview‑scale inputs a hash set is fine. If the graph is too large for memory, alternatives include a Bloom filter for probabilistic membership (accepting false positives) or external‑memory BFS that processes the graph in chunks. In practice, interview problems keep `V` within a few hundred thousand.

### When is bidirectional BFS worth the extra code complexity?
Bidirectional BFS is advantageous when the branching factor is high and the distance between start and target is large. By expanding from both ends, the explored frontier size drops from `O(b^d)` to roughly `O(b^{d/2})`. Use it when `V` is up to 10⁵ and the graph is undirected or the edge set is symmetric.

---  

Related patterns that often appear together: [Depth-first search traversal patterns](/library/dsa-patterns/depth-first-search-traversal-patterns/), [Two-pointer technique for array problems](/library/dsa-patterns/two-pointer-technique-array-problems/), and [Heap priority queue tricks](/library/dsa-patterns/heap-priority-queue-tricks/).
