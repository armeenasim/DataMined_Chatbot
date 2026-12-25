"""MinHash + LSH from scratch (Week 6).
MinHash: set ko chhoti signature me badlo, P(sig[i] same) = Jaccard(A,B).
LSH banding: signature ko b bands x r rows me todo; jo users kisi bhi band me same bucket me aayein = candidates.
P(candidate) = 1-(1-s^r)^b  (S-curve), threshold ~ (1/b)^(1/r)."""
import time
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix

P = 2147483647  # prime


class MinHasher:
    def __init__(self, n_hashes=100, seed=0):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, P, n_hashes, dtype=np.int64)
        self.b = rng.integers(0, P, n_hashes, dtype=np.int64)

    def signature(self, items):
        x = np.fromiter(items, dtype=np.int64)
        return ((self.a[:, None] * x[None, :] + self.b[:, None]) % P).min(axis=1)

    def signatures(self, sets):
        return np.vstack([self.signature(s) for s in sets])


class LSH:
    def __init__(self, sigs, bands, rows):
        self.b, self.r = bands, rows
        self.tables = [defaultdict(list) for _ in range(bands)]
        for u, sig in enumerate(sigs):
            for bi in range(bands):
                self.tables[bi][sig[bi * rows:(bi + 1) * rows].tobytes()].append(u)
        self.sigs = sigs

    def candidates(self, u):
        out = set()
        for bi in range(self.b):
            out.update(self.tables[bi][self.sigs[u][bi * self.r:(bi + 1) * self.r].tobytes()])
        out.discard(u)
        return out

    def candidate_pairs(self):
        pairs = set()
        for t in self.tables:
            for bucket in t.values():
                if len(bucket) > 1:
                    for i in range(len(bucket)):
                        for j in range(i + 1, len(bucket)):
                            pairs.add((bucket[i], bucket[j]))
        return pairs


def s_curve(s, b, r):
    return 1 - (1 - s ** r) ** b


def binary_matrix(sets, n_items=None):
    idx = {}
    rows, cols = [], []
    for u, s in enumerate(sets):
        for i in s:
            rows.append(u); cols.append(idx.setdefault(i, len(idx)))
    return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(sets), len(idx)))


def evaluate_lsh(sets, threshold=0.15, configs=((50, 2), (33, 3), (25, 4), (20, 5), (10, 10)), n_hashes=100, seed=0):
    """Exact pairwise Jaccard (baseline) vs LSH. Recall, FP/FN rate, query time, speed-up."""
    M = binary_matrix(sets)
    n = M.shape[0]
    t0 = time.perf_counter()
    inter = (M @ M.T).toarray()
    sz = np.asarray(M.sum(1)).ravel()
    J = inter / (sz[:, None] + sz[None, :] - inter + 1e-9)
    iu = np.triu_indices(n, 1)
    Ju = J[iu]
    if (Ju >= threshold).sum() < 100:                # real data me threshold kabhi bohat ooncha hota hai
        threshold = float(np.quantile(Ju, 0.999))
    true = set(zip(iu[0][Ju >= threshold].tolist(), iu[1][Ju >= threshold].tolist()))
    t_exact = time.perf_counter() - t0
    mh = MinHasher(n_hashes, seed)
    sigs = mh.signatures(sets)
    out = []
    for b, r in configs:
        t0 = time.perf_counter()
        lsh = LSH(sigs[:, :b * r], b, r)
        cand = lsh.candidate_pairs()
        verified = {p for p in cand if J[p] >= threshold}          # candidates ko exact check
        t_lsh = time.perf_counter() - t0
        tp = len(cand & true)
        out.append(dict(bands=b, rows=r, approx_threshold=round((1 / b) ** (1 / r), 3),
                        candidates=len(cand), recall=round(tp / max(len(true), 1), 4),
                        false_negative_rate=round(1 - tp / max(len(true), 1), 4),
                        false_positive_rate=round((len(cand) - tp) / max(len(cand), 1), 4),
                        time_s=round(t_lsh, 3), speedup_vs_exact=round(t_exact / max(t_lsh, 1e-9), 2)))
    return dict(users=n, true_pairs=len(true), jaccard_threshold=round(threshold, 4),
                exact_time_s=round(t_exact, 3), configs=out)
