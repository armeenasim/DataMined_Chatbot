"""Stretch goals: PageRank with teleports (Week 13-14) + sliding-window trending (Week 7)."""
from collections import deque, Counter
import numpy as np


def pagerank(edges, n_nodes, beta=0.85, iters=60):
    """edges: (i,j,w) undirected co-purchase. Power iteration: r = beta*M r + (1-beta)/n.
    Dead end (outgoing nahi) ka mass sab me barabar baant dete hain (teleport)."""
    out = np.zeros(n_nodes)
    for i, j, w in edges:
        out[i] += w; out[j] += w
    r = np.full(n_nodes, 1 / n_nodes)
    src = np.array([e[0] for e in edges] + [e[1] for e in edges])
    dst = np.array([e[1] for e in edges] + [e[0] for e in edges])
    w = np.array([e[2] for e in edges] * 2, dtype=float)
    for _ in range(iters):
        new = np.zeros(n_nodes)
        np.add.at(new, dst, beta * r[src] * w / np.maximum(out[src], 1e-12))
        dead = r[out == 0].sum() * beta
        new += dead / n_nodes + (1 - beta) / n_nodes
        r = new / new.sum()
    return r


class Trending:
    """Replay orders like a stream; only count last `window` orders."""
    def __init__(self, window=2000):
        self.q, self.c, self.w = deque(), Counter(), window

    def push(self, basket):
        self.q.append(basket); self.c.update(basket)
        if len(self.q) > self.w:
            self.c.subtract(self.q.popleft())

    def top(self, k=10):
        return [(i, c) for i, c in self.c.most_common(k) if c > 0]


def directed_pagerank(edges, beta=0.85, tol=1e-9, max_iter=200):
    """edges: {(a,b): weight} add-to-cart sequence se. beta<1 = teleport; beta=1 = bina teleport.
    Dead end ka mass teleport ke sath sab me baanta jata hai. Returns nodes, ranks, iterations, mass."""
    nodes = sorted({x for e in edges for x in e})
    ix = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    src = np.array([ix[a] for a, _ in edges]); dst = np.array([ix[b] for _, b in edges])
    w = np.array(list(edges.values()), dtype=float)
    out = np.bincount(src, weights=w, minlength=n)
    r = np.full(n, 1 / n)
    for it in range(1, max_iter + 1):
        new = beta * np.bincount(dst, weights=r[src] * w / out[src], minlength=n)
        if beta < 1:
            new += (beta * r[out == 0].sum() + 1 - beta) / n
        done = np.abs(new - r).sum() < tol
        r = new
        if done:
            break
    return nodes, r, it, float(r.sum())


def pagerank_report(edges, names):
    import networkx as nx
    nodes, r, it, _ = directed_pagerank(edges)
    _, _, it0, mass0 = directed_pagerank(edges, beta=1.0)
    G = nx.DiGraph(); G.add_weighted_edges_from((a, b, w) for (a, b), w in edges.items())
    ref = nx.pagerank(G, alpha=0.85, weight="weight", tol=1e-12, max_iter=500)
    top = np.argsort(-r)[:10]
    ref_top = [k for k, _ in sorted(ref.items(), key=lambda kv: -kv[1])[:10]]
    rep = dict(nodes=len(nodes), edges=len(edges), iterations_with_teleport=it, iterations_without_teleport=it0,
               mass_left_without_teleport=round(mass0, 4), max_diff_vs_networkx=float(max(abs(r[i] - ref[v]) for i, v in enumerate(nodes))),
               top10_same_as_networkx=[nodes[i] for i in top] == ref_top,
               top=[dict(item=names.get(nodes[i], str(nodes[i])), score=round(float(r[i]), 5)) for i in top])
    return rep, {v: float(r[i]) for i, v in enumerate(nodes)}
