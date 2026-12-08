"""Recursive tree construction for the worst-case objective (range sum, M = N).

For a budget W the tree has diameter <= W (worst query) and cutwidth <= W
(worst update).  G(d, b) = largest subtree block of depth <= d whose parent
lies outside the block, when b other edges pass over the whole block.
Prints the largest N reachable for each W and checks the constructions.
"""
import sys
from functools import lru_cache

sys.path.insert(0, ".")
from scripts.theory import stats  # noqa: E402
from alphastructure.structures import fenwick  # noqa: E402
from scripts.theory import edges_of  # noqa: E402


def make(W):
    @lru_cache(None)
    def G(d, b):
        if b > W - 1:
            return 0
        if d == 0:
            return 1
        return (1 + sum(G(d - 1, b + i - 1) for i in range(1, W - b + 1))
                + sum(G(d - 1, b + j) for j in range(1, W - b)))

    def block(d, b, parent_right):
        """Ordered node list (local ids) and edges of one block."""
        nodes, edges = ["r"], []
        if d > 0:
            far = [block(d - 1, b + i - 1, True) for i in range(1, W - b + 1)]       # toward the far side
            near = [block(d - 1, b + j, False) for j in range(1, W - b)]            # toward the parent
            seq = []
            for blk in far:                     # farthest first
                seq.append(blk)
            seq.append(None)
            for blk in reversed(near):          # nearest to r first ... farthest to parent side last
                seq.append(blk)
            nodes, edges = [], []
            for blk in seq:
                if blk is None:
                    nodes.append("r")
                    continue
                off = len(nodes)
                sub_nodes, sub_edges, sub_root = blk
                nodes += [(off, x) for x in sub_nodes]
                edges.append(("r", (off, sub_root)))
                edges += [((off, u), (off, v)) for u, v in sub_edges]
            # flatten ids to integers
        ids = {}
        flat = []
        for x in nodes:
            ids[x] = len(flat)
            flat.append(x)
        e = [(ids[u], ids[v]) for u, v in edges]
        root = ids["r"]
        if not parent_right:                    # mirror the block
            n = len(flat)
            e = [(n - 1 - u, n - 1 - v) for u, v in e]
            root = n - 1 - root
        return list(range(len(flat))), e, root

    def tree():
        h = W // 2
        if W % 2 == 0:                          # one centre, depth h, nothing passes over children
            left = [block(h - 1, i - 1, True) for i in range(1, W + 1)]
            right = [block(h - 1, j - 1, False) for j in range(1, W + 1)]
            parts = left + [None] + list(reversed(right))
            roots = []
        else:                                   # two centres joined by an edge
            a, bb = block(h, 0, True), block(h, 0, False)
            parts = [a, bb]
        edges, pos, rootpos, centre = [], 0, [], None
        for p in parts:
            if p is None:
                centre = pos
                pos += 1
                continue
            nodes, e, r = p
            edges += [(pos + u, pos + v) for u, v in e]
            rootpos.append(pos + r)
            pos += len(nodes)
        if centre is not None:
            edges += [(centre, r) for r in rootpos]
        else:
            edges.append(tuple(rootpos))
        return pos - 1, sorted((min(u, v), max(u, v)) for u, v in edges)

    return G, tree


if __name__ == "__main__":
    for W in range(2, 13):
        G, tree = make(W)
        h = W // 2
        n_vert = 1 + 2 * sum(G(h - 1, i) for i in range(W)) if W % 2 == 0 else 2 * G(h, 0)
        line = f"W={W}: N_max(construction) = {n_vert - 1}"
        if n_vert <= 800:
            N, e = tree()
            assert N == n_vert - 1 and len(e) == N
            s = stats(N, e)
            fw = stats(N, edges_of(fenwick(N)))
            line += f"  check diam={s['diam']} cutwidth={s['maxU']} | Fenwick at this N: update {fw['maxU']}, query {fw['diam']}"
            if W in (4, 6):
                line += f"\n   edges: {e if N < 50 else str(e[:20]) + '...'}"
        print(line, flush=True)
