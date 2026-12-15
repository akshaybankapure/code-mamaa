---
title: SQL for graph‑based feature generation
description: Learn how to compute node centrality, PageRank, and subgraph counts with recursive CTEs for graph‑neural‑network inputs, including formulas, examples, and...
track: sql-data
updated: 2026-12-15
review: passed
---
Graph‑based feature generation with SQL uses recursive CTEs to traverse adjacency data and aggregate structural statistics such as degree, betweenness, PageRank, and motif counts. These features feed into graph‑neural‑network models as node attributes or edge weights, enabling relational reasoning without external graph libraries.  

## Explanation  
Recursive CTEs expand a graph by repeatedly joining the current frontier to the adjacency table. For a node *v*, the degree is `SELECT COUNT(*) FROM edges WHERE src = v`. Betweenness centrality can be approximated by counting shortest paths that pass through *v*; a simple recursive approach enumerates paths up to a fixed length and tallies occurrences. PageRank iteratively distributes rank from neighbours: `rank_new(v) = (1‑d)/N + d * Σ_{u→v} rank_old(u)/outdeg(u)`. Each iteration is a recursive CTE that joins the current rank table to the edges table and aggregates the incoming contributions. Subgraph counts (e.g., triangles) are obtained by joining the adjacency table twice and filtering for closed triplets, often using a self‑join on the CTE that holds two‑hop neighbours.  

## Example  
```sql
-- Triangle count for each node
WITH RECURSIVE
  two_hop AS (
    SELECT src, dst AS mid, NULL AS dst
    FROM edges
    UNION ALL
    SELECT e.src, t.mid, e.dst
    FROM edges e
    JOIN two_hop t ON e.src = t.mid
  ),
  triangles AS (
    SELECT t.src, t.mid, t.dst
    FROM two_hop t
    JOIN edges e ON e.src = t.dst AND e.dst = t.mid
  )
SELECT src,
       COUNT(*) AS triangle_count
FROM triangles
GROUP BY src;
```
This query counts triangles per node using a two‑hop recursion and a final self‑join to close the loop.  

## Why it matters in interviews  
Interviewers often ask how to extract graph metrics from relational data without specialised graph engines. Demonstrating recursive CTEs shows mastery of SQL recursion, set‑based logic, and the ability to engineer features that feed into GNNs. It also reveals understanding of algorithmic complexity and optimisation strategies such as limiting recursion depth or using materialised views.  

## Related terms  
- **Recursive CTEs** – SQL constructs that enable iterative graph traversal.  
- **PageRank** – Eigenvector centrality measure computed via iterative rank redistribution.  
- **Betweenness Centrality** – Frequency of a node on shortest paths between other nodes.  
- **Motif Counting** – Enumeration of small subgraph patterns like triangles or stars.  
- **Graph‑Neural‑Network (GNN)** – Neural models that operate on graph‑structured data.  

## Frequently asked questions  
### How do I control recursion depth in a CTE?  
Add a `WHERE depth < N` clause to the recursive part, or use `MAXRECURSION` if supported.  

### Can I compute PageRank in a single query?  
No; PageRank requires multiple iterations. Use a loop in a stored procedure or multiple CTE layers, each representing one iteration.  

### What if the graph is too large for recursion?  
Materialise intermediate results, use partitioning or sharding, or switch to a dedicated graph database. Refer to [SQL Partitioning and Sharding for Large‑Scale Training](/library/concepts/sql-partitioning-sharding/).
