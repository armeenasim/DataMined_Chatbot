"""M6 (scale): BFR (one scan, memory limit) aur CURE (representative points), k-means se compare."""
import numpy as np
from .clustering import kmeans, agglomerative, hier_labels, sqdist


class _Stat:
    """BFR summary: N, SUM, SUMSQ - discard points, keep only these."""
    def __init__(self, pts):
        self.N, self.S, self.Q = len(pts), pts.sum(0), (pts ** 2).sum(0)

    def add(self, p):
        self.N += 1; self.S += p; self.Q += p ** 2

    def merge(self, o):
        self.N += o.N; self.S += o.S; self.Q += o.Q

    c = property(lambda s: s.S / s.N)
    var = property(lambda s: np.maximum(s.Q / s.N - (s.S / s.N) ** 2, 1e-6))


def sse_of(X, C):
    return float(sqdist(X, C).min(1).clip(0).sum())


def bfr(X, k, buffer=1000, alpha=2.0, seed=0):
    order = np.random.default_rng(seed).permutation(len(X))
    first = X[order[:buffer]]
    lab, _, _ = kmeans(first, k, seed=seed)
    DS = [_Stat(first[lab == j]) for j in range(k) if (lab == j).any()]
    CS, RS, peak = [], np.empty((0, X.shape[1])), len(first)
    limit = alpha * np.sqrt(X.shape[1])
    for s in range(buffer, len(X), buffer):
        chunk = X[order[s:s + buffer]]
        peak = max(peak, len(chunk) + len(RS))
        C, V = np.array([d.c for d in DS]), np.array([d.var for d in DS])
        md = np.sqrt((((chunk[:, None, :] - C[None]) ** 2) / V[None]).sum(2))       # Mahalanobis
        near, dist = md.argmin(1), md.min(1)
        for p, j, d in zip(chunk, near, dist):
            if d < limit:
                DS[j].add(p)
            else:
                RS = np.vstack([RS, p])
        if len(RS) >= 4 * k:                       # RS par mini-clusters -> CS
            l2, _, _ = kmeans(RS, 3 * k, n_init=1, seed=seed)
            rest = []
            for j in range(3 * k):
                m = RS[l2 == j]
                if len(m) > 1:
                    CS.append(_Stat(m))
                elif len(m):
                    rest.append(m[0])
            RS = np.array(rest).reshape(-1, X.shape[1])
    for st in CS + [_Stat(p[None, :]) for p in RS]:          # end: CS/RS ko nazdeek DS me merge
        DS[int(((np.array([d.c for d in DS]) - st.c) ** 2).sum(1).argmin())].merge(st)
    C = np.array([d.c for d in DS])
    return C, dict(sse=round(sse_of(X, C), 4), max_points_in_memory=int(peak), compressed_sets=len(CS))


def cure(X, k, sample=600, n_rep=10, shrink=0.2, seed=0):
    """Sample -> hierarchical -> representatives from each cluster (far apart), shrink toward centroid -> assign all."""
    idx, merges = agglomerative(X, sample, seed)
    lab = hier_labels(merges, len(idx), k)
    S = X[idx]
    reps, owner = [], []
    for j in range(k):
        m = S[lab == j]
        if not len(m):
            continue
        cen = m.mean(0)
        chosen = [m[((m - cen) ** 2).sum(1).argmax()]]
        while len(chosen) < min(n_rep, len(m)):
            chosen.append(m[sqdist(m, np.array(chosen)).min(1).argmax()])
        for r in chosen:
            reps.append(r + shrink * (cen - r)); owner.append(j)
    final = np.array(owner)[sqdist(X, np.array(reps)).argmin(1)]
    C = np.array([X[final == j].mean(0) for j in np.unique(final)])
    return final, dict(sse=round(float(sum(((X[final == j] - X[final == j].mean(0)) ** 2).sum() for j in np.unique(final))), 4),
                       representatives=len(reps), sample=len(idx), clusters_found=len(C))
