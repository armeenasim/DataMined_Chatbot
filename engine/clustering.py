"""Customer segmentation: k-means + hierarchical clustering from scratch (Week 11-12)."""
import numpy as np


def sqdist(X, C):
    return (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]


def kmeanspp(X, k, rng):
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = sqdist(X, np.array(C)).min(1).clip(0)
        C.append(X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[rng.integers(len(X))])
    return np.array(C)


def kmeans(X, k, n_init=5, max_iter=100, seed=0):
    """Lloyd: assign -> recompute means -> repeat. SSE = sum of squared distance to own centroid."""
    best = None
    for s in range(n_init):
        rng = np.random.default_rng(seed + s)
        C = kmeanspp(X, k, rng)
        for _ in range(max_iter):
            lab = sqdist(X, C).argmin(1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else X[rng.integers(len(X))] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        lab = sqdist(X, C).argmin(1)
        sse = float(((X - C[lab]) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, lab, C)
    return best[1], best[2], best[0]


def silhouette(X, lab, sample=2000, seed=0):
    """s(i) = (b-a)/max(a,b): a = avg dist own cluster, b = avg dist nearest other cluster."""
    rng = np.random.default_rng(seed)
    if len(X) > sample:
        idx = rng.choice(len(X), sample, replace=False); X, lab = X[idx], lab[idx]
    D = np.sqrt(sqdist(X, X).clip(0))
    ks = np.unique(lab)
    oh = (lab[:, None] == ks[None, :]).astype(float)
    sums = D @ oh
    cnt = oh.sum(0)
    own = oh.argmax(1)
    a = sums[np.arange(len(X)), own] / np.maximum(cnt[own] - 1, 1)
    means = sums / cnt[None, :]
    means[np.arange(len(X)), own] = np.inf
    b = means.min(1)
    s = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    s[cnt[own] == 1] = 0
    return float(s.mean())


def elbow(X, ks=range(2, 11), seed=0):
    rows = []
    for k in ks:
        lab, C, sse = kmeans(X, k, seed=seed)
        rows.append(dict(k=k, sse=round(sse, 4), silhouette=round(silhouette(X, lab), 4)))
    return rows


def pick_k(rows):
    """Elbow: where SSE drop 'bends' the most (2nd difference max); silhouette tie-break."""
    sse = np.array([r["sse"] for r in rows])
    if len(sse) < 3:
        return rows[0]["k"]
    d2 = sse[:-2] - 2 * sse[1:-1] + sse[2:]
    return rows[int(d2.argmax()) + 1]["k"]


def agglomerative(X, n_sample=300, seed=0):
    """Average-linkage hierarchical clustering, cosine distance, Lance-Williams update. On sample (O(n^3))."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_sample, len(X)), replace=False)
    Z = X[idx]
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    D = 1 - Zn @ Zn.T
    np.fill_diagonal(D, np.inf)
    n = len(Z); sz = np.ones(n); merges = []
    for _ in range(n - 1):
        i, j = np.unravel_index(D.argmin(), D.shape)
        i, j = (i, j) if i < j else (j, i)
        merges.append((int(i), int(j), float(D[i, j])))
        row = (sz[i] * D[i] + sz[j] * D[j]) / (sz[i] + sz[j])
        D[i, :] = row; D[:, i] = row; D[i, i] = np.inf
        D[j, :] = np.inf; D[:, j] = np.inf
        sz[i] += sz[j]
    return idx, merges


def hier_labels(merges, n, k):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j, _ in merges[:n - k]:
        parent[find(j)] = find(i)
    roots = {r: c for c, r in enumerate(sorted({find(x) for x in range(n)}))}
    return np.array([roots[find(x)] for x in range(n)])


def hier_suggest_k(merges, n, look=15):
    h = np.array([m[2] for m in merges])
    t0 = max(0, len(h) - look)
    gaps = h[t0 + 1:] - h[t0:-1]
    t = t0 + int(gaps.argmax())
    return int(n - (t + 1))
