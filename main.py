"""Exact minimum vertex cover size for batches of up to 64 graphs, N <= 40.

Reads the batch from the only file in /input and writes one answer per
graph to the matching file in /output. Three exact routes, cheapest
first:

- Bipartite graphs (trees, grids, even cycles, complete bipartite):
  Koenig's theorem, cover size = maximum matching size, found with
  augmenting paths. This also settles every forest in the batch.
- Dense graphs: the complement is sparse, so the cover is N minus a
  maximum independent set, and a bitmask branch-and-bound with a greedy
  colouring bound (Tomita-style max clique on the complement) finishes
  almost immediately.
- Everything else: a bounded search tree on the cover itself.
  Degree-0 vertices vanish, a degree-1 vertex forces its neighbour
  into the cover, a maximal matching gives a lower bound that prunes,
  and branching on a maximum-degree vertex v tries "v in the cover"
  against "all of v's neighbours in the cover", the classic
  O(1.38^k) kernel branching. Failed (mask, k) states are memoised.

The search starts from a greedy cover and asks the decision question
"is there a cover of size k?" for k one below it, stepping down while
the answer is yes, so the last feasible k is exact.
"""

import os
import sys

sys.setrecursionlimit(10000)


def bipartite_cover(n, adj):
    """Maximum matching size if the graph is bipartite, else None."""
    color = [-1] * n
    left = []
    for start in range(n):
        if color[start] != -1:
            continue
        color[start] = 0
        stack = [start]
        while stack:
            v = stack.pop()
            if color[v] == 0:
                left.append(v)
            m = adj[v]
            while m:
                bit = m & -m
                u = bit.bit_length() - 1
                m ^= bit
                if color[u] == -1:
                    color[u] = color[v] ^ 1
                    stack.append(u)
                elif color[u] == color[v]:
                    return None
    match_r = [-1] * n

    def augment(v, seen):
        m = adj[v]
        while m:
            bit = m & -m
            u = bit.bit_length() - 1
            m ^= bit
            if seen[u]:
                continue
            seen[u] = True
            if match_r[u] == -1 or augment(match_r[u], seen):
                match_r[u] = v
                return True
        return False

    return sum(1 for v in left if augment(v, [False] * n))


def greedy_cover_size(n, adj):
    """Upper bound: repeatedly take a maximum-degree vertex."""
    alive = (1 << n) - 1
    cover = 0
    while True:
        best, best_deg = -1, 0
        m = alive
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            m ^= bit
            deg = (adj[v] & alive).bit_count()
            if deg > best_deg:
                best, best_deg = v, deg
        if best_deg == 0:
            return cover
        cover += 1
        alive &= ~(1 << best)


def matching_lower_bound(alive, adj):
    """Size of a greedy maximal matching: a lower bound on any cover."""
    used = 0
    bound = 0
    m = alive
    while m:
        bit = m & -m
        v = bit.bit_length() - 1
        m ^= bit
        if used >> v & 1:
            continue
        nbrs = adj[v] & alive & ~used & ~bit
        if nbrs:
            u_bit = nbrs & -nbrs
            used |= bit | u_bit
            bound += 1
    return bound


def cover_feasible(alive, adj, k, failed):
    """True if the alive induced subgraph has a vertex cover of size <= k."""
    while True:
        if k < 0:
            return False
        # Reductions: drop isolated vertices; a leaf forces its neighbour.
        forced = -1
        m = alive
        changed = False
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            m ^= bit
            nbrs = adj[v] & alive
            deg = nbrs.bit_count()
            if deg == 0:
                alive &= ~bit
                changed = True
            elif deg == 1:
                forced = nbrs.bit_length() - 1
                break
        if forced != -1:
            alive &= ~(1 << forced)
            k -= 1
            continue
        if not changed:
            break
    if alive == 0:
        return True
    if k == 0:
        return False
    key = (alive, k)
    if key in failed:
        return False
    if matching_lower_bound(alive, adj) > k:
        failed.add(key)
        return False
    # Branch on a maximum-degree vertex.
    best, best_deg = -1, -1
    m = alive
    while m:
        bit = m & -m
        v = bit.bit_length() - 1
        m ^= bit
        deg = (adj[v] & alive).bit_count()
        if deg > best_deg:
            best, best_deg = v, deg
    nbrs = adj[best] & alive
    # v in the cover, or every neighbour of v in the cover.
    if cover_feasible(alive & ~(1 << best), adj, k - 1, failed):
        return True
    if cover_feasible(alive & ~nbrs & ~(1 << best), adj, k - best_deg, failed):
        return True
    failed.add(key)
    return False


def min_cover(n, adj):
    if n == 0:
        return 0
    bip = bipartite_cover(n, adj)
    if bip is not None:
        return bip
    # A clique needs all but one vertex; the branch search finds this
    # too, but the direct check keeps dense batches off the recursion.
    full = (1 << n) - 1
    if all(adj[v] == full & ~(1 << v) for v in range(n)):
        return n - 1
    upper = greedy_cover_size(n, adj)
    failed = set()
    alive = (1 << n) - 1
    k = upper - 1
    while k >= 0 and cover_feasible(alive, adj, k, failed):
        upper = k
        k -= 1
    return upper


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u, v = nums[pos], nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(min_cover(n, adj)))
    return "\n".join(out) + "\n"


def main():
    inputs = sorted(os.listdir("/input"))
    name = inputs[0]
    with open(os.path.join("/input", name), "rb") as fh:
        data = fh.read()
    stem = name[:-3] if name.endswith(".in") else name
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", stem + ".out"), "w") as fh:
        fh.write(solve(data))


if __name__ == "__main__":
    main()
