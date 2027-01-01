---
title: Trie data structure for prefix search
description: Learn how to use a Trie for fast prefix insertion, search and autocomplete, with space‑optimised implementations and common interview pitfalls.
track: dsa
updated: 2027-01-01
review: passed
---
A Trie (prefix tree) stores strings character by character, turning naïve linear scans into logarithmic‑ish look‑ups. It is the go‑to structure for problems that require prefix queries, word completion or dictionary‑style matching.

## How to recognise it
- The problem talks about **prefix**, **autocomplete**, **word search**, or “find all strings that start with …”.
- Input size is large (10⁴‑10⁶ words) and a naïve scan would be *O(N·L)* per query, where *L* is average word length.
- You need to support **dynamic insertion** and **fast lookup** (often *O(k)* where *k* is the query length).
- Memory constraints are mentioned, hinting at a need for **space optimisation** (e.g., compressing nodes or using arrays instead of dicts).

## The core idea
A Trie is a rooted tree where each edge represents a character. Every node stores:
1. A flag `is_word` indicating whether the path from the root to this node forms a complete word.
2. A collection of child links for the next character.

The invariant: *All strings sharing a common prefix share the same path from the root to the node representing that prefix.*  
Because each character is examined exactly once, searching for a prefix of length *k* visits at most *k* nodes, guaranteeing the desired time bound. Space optimisation is achieved by:
- Using a fixed-size array (`[None]*ALPHABET`) when the alphabet is small (e.g., lowercase English).
- Collapsing single‑child chains into a **compact Trie** (also called a radix tree) to reduce node count.
- Storing children in a dictionary only when the branching factor is high.

## Template
```python
class TrieNode:
    __slots__ = ('is_word', 'children')
    def __init__(self):
        self.is_word = False
        # For a small fixed alphabet (a‑z) use a list of length 26.
        # For a large or sparse alphabet use a dict.
        self.children = {}          # type: dict[int, TrieNode]

class Trie:
    def __init__(self):
        self.root = TrieNode()

    def _char_index(self, ch: str) -> int:
        """Map character to integer index. Adjust for custom alphabets."""
        return ord(ch) - ord('a')   # assumes 'a'‑'z'

    def insert(self, word: str) -> None:
        node = self.root
        for ch in word:
            idx = self._char_index(ch)
            if idx not in node.children:
                node.children[idx] = TrieNode()
            node = node.children[idx]
        node.is_word = True

    def search(self, word: str) -> bool:
        """Exact match."""
        node = self._find_node(word)
        return node.is_word if node else False

    def starts_with(self, prefix: str) -> bool:
        """True if any word begins with the given prefix."""
        return self._find_node(prefix) is not None

    def autocomplete(self, prefix: str, limit: int = 10) -> list[str]:
        """Return up to `limit` words that share the prefix, in lexical order."""
        node = self._find_node(prefix)
        if not node:
            return []
        results = []

        def dfs(cur: TrieNode, path: list[str]):
            if len(results) >= limit:
                return
            if cur.is_word:
                results.append(''.join(path))
            for idx in sorted(cur.children):          # lexical order
                path.append(chr(idx + ord('a')))
                dfs(cur.children[idx], path)
                path.pop()

        dfs(node, list(prefix))
        return results

    def _find_node(self, s: str) -> TrieNode | None:
        node = self.root
        for ch in s:
            idx = self._char_index(ch)
            if idx not in node.children:
                return None
            node = node.children[idx]
        return node
```
*Variants*:  
- Replace the dict with a fixed list of size 26 for maximal speed when the alphabet is known.  
- Implement a **compact Trie** by storing the remaining suffix string at a node with a single child.  
- Add a `count` field to each node to support “how many words share this prefix” queries, useful for ranking.

## Complexity
| Operation | Time | Space |
|-----------|------|-------|
| `insert`  | O(k) where *k* = length of word | O(k) new nodes in worst case |
| `search` / `starts_with` | O(k) | – |
| `autocomplete` (limit = m) | O(k + m·L) where *L* is average word length of returned words | – |
| Overall memory | O(total characters) in the set of words; compact Trie can reduce this by up to a factor of the average branch factor. |

The time bound follows directly from the invariant: each character is processed once. Space is linear in the total number of characters because each character creates at most one edge; sharing prefixes eliminates duplication.

## Classic problems
1. **Dictionary word search** – Given a list of words and many query strings, determine which queries exist in the dictionary. A Trie turns each query into O(k) work instead of scanning the whole list.
2. **Autocomplete / search‑suggest** – Return the first *m* dictionary entries that start with a user‑typed prefix. The DFS from the prefix node yields results in lexical order.
3. **Longest common prefix of many strings** – Build a Trie and walk down while each node has exactly one child and `is_word` is false; the walked path is the LCP.
4. **Word break / segmentation** – While performing DP over a string, use a Trie to test all dictionary substrings that start at a given index in O(k) rather than O(N) per position.
5. **Maximum XOR pair with binary strings** – Treat each binary string as a path in a binary Trie (alphabet {0,1}) and query the opposite bits to maximise XOR in O(bit‑length).
6. **Spell‑checker with one‑edit distance** – Traverse the Trie while allowing at most one mismatch, insertion or deletion; pruning keeps the search exponential in the edit budget, not the dictionary size.
7. **Prefix counting** – Store a `subtree_cnt` at each node; queries like “how many words start with ‘pre’?” become O(k).
8. **File system simulation** – Model directories as Trie nodes where each edge is a folder name; operations like `mkdir`, `ls`, and `find` map directly to insert and traversal.

## Common bugs
- **Off‑by‑one in character indexing** – forgetting that `ord('a')` maps to 0; using `idx = ord(ch) - ord('a') + 1` will create a gap and break look‑ups.
- **Mutating the path list during DFS** – forgetting to `pop()` after recursive call leads to corrupted prefixes.
- **Assuming all input is lowercase** – mixed‑case strings cause negative indices; either normalise input or expand the alphabet mapping.
- **Memory blow‑up with dict children** – inserting millions of short strings with a dense alphabet can allocate many small dict objects; switch to a list or a compact representation.
- **Returning mutable internal structures** – `autocomplete` must copy strings; returning the same list object across calls can cause callers to unintentionally modify cached results.

## Frequently asked questions

### How does a Trie compare to a hash set for exact word lookup?
A hash set offers O(1) average lookup but provides no prefix information. A Trie adds O(k) prefix queries and can share storage for common prefixes, which a hash set cannot.

### When should I prefer a compact (radix) Trie over a regular Trie?
If the dataset contains many long strings with few branching points, a radix Trie reduces node count dramatically, lowering memory and cache misses. The trade‑off is slightly more complex insertion logic.

### Can I use a Trie for numeric ranges or IP addresses?
Yes. Treat each digit or bit as a character and build a binary or decimal Trie. For IP prefix matching, a binary Trie (also called a Patricia trie) is standard.

### How does autocomplete ordering work without sorting the whole dictionary?
During DFS we iterate children in sorted order (`sorted(cur.children)`). Because the traversal follows lexical order, the first *m* words encountered are already the smallest lexicographically, avoiding a global sort.

### Is it safe to store the Trie as a global singleton in a multi‑threaded server?
Read‑only queries (`search`, `starts_with`, `autocomplete`) are thread‑safe. Insertions mutate the structure; you need a lock or a copy‑on‑write strategy if inserts occur concurrently.

### How does the Trie relate to other patterns like BFS or DFS?
Finding the shortest word with a given prefix is a BFS from the prefix node, while collecting all completions is a DFS. Understanding these traversal patterns helps you choose the right algorithm for the required output.
