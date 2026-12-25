"""Recommenders (Week 15): popularity baseline, item-item CF, user-user CF (LSH candidates), content-based.
All built on "user x item" binary sparse matrix M."""
import numpy as np
from scipy.sparse import csr_matrix, diags
from .minhash_lsh import MinHasher, LSH


class Space:
    """Assign 0..n indices to user/item and build M."""
    def __init__(self, user_hist, products, test):
        self.users = sorted(user_hist)
        self.uidx = {u: i for i, u in enumerate(self.users)}
        items = sorted({i for c in user_hist.values() for i in c})
        self.items = items
        self.iidx = {p: i for i, p in enumerate(items)}
        r, c = [], []
        for u in self.users:
            for it in user_hist[u]:
                r.append(self.uidx[u]); c.append(self.iidx[it])
        self.M = csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(self.users), len(items)))
        self.sets = [set(self.M.indices[self.M.indptr[i]:self.M.indptr[i + 1]]) for i in range(len(self.users))]
        self.pop = np.asarray(self.M.sum(0)).ravel()
        self.test = {self.uidx[u]: {self.iidx[i] for i in t if i in self.iidx} for u, t in test.items()}
        self.test = {u: t for u, t in self.test.items() if t}
        pr = products.set_index("product_id")
        self.aisle = np.array([pr.at[i, "aisle_id"] for i in items])
        self.dept = np.array([pr.at[i, "department_id"] for i in items])


def _top_k(scores, seen_mask, k, exclude_seen):
    s = scores.copy()
    if exclude_seen:
        s[seen_mask] = -np.inf
    idx = np.argpartition(-s, k)[:k]
    return idx[np.argsort(-s[idx])]


class Popularity:
    name = "most_popular"
    def __init__(self, sp): self.sp = sp
    def scores(self, u): return self.sp.pop.astype(float)


class ItemItemCF:
    name = "item_item_cf"
    def __init__(self, sp, min_co=2):
        self.sp = sp
        M = sp.M
        C = (M.T @ M).tocsr()
        C.setdiag(0); C.data[C.data < min_co] = 0; C.eliminate_zeros()
        n = np.asarray(M.sum(0)).ravel()
        inv = diags(1 / np.sqrt(np.maximum(n, 1)))
        self.S = (inv @ C @ inv).tocsr()                     # cosine similarity of items (co-purchase)
    def scores(self, u):
        return (self.sp.M[u] @ self.S).toarray().ravel()
    def neighbors(self, item_idx, k=10):
        row = self.S[item_idx].toarray().ravel()
        top = np.argsort(-row)[:k]
        return [(int(i), float(row[i])) for i in top if row[i] > 0]


class UserUserCF:
    name = "user_user_cf_lsh"
    def __init__(self, sp, n_hashes=100, bands=25, rows=4, K=30):
        self.sp, self.K = sp, K
        sigs = MinHasher(n_hashes).signatures(sp.sets)
        self.lsh = LSH(sigs[:, :bands * rows], bands, rows)
        self.size = np.asarray(sp.M.sum(1)).ravel()
    def scores(self, u):
        M = self.sp.M
        cand = list(self.lsh.candidates(u))
        if not cand:
            return self.sp.pop.astype(float) * 1e-6
        inter = np.asarray((M[cand] @ M[u].T).todense()).ravel()
        sim = inter / (self.size[cand] + self.size[u] - inter)           # exact Jaccard sirf candidates par
        top = np.argsort(-sim)[:self.K]
        w = sim[top]
        return np.asarray(M[np.array(cand)[top]].T @ w).ravel() if w.sum() > 0 else self.sp.pop * 1e-6


class ContentBased:
    name = "content_based"
    def __init__(self, sp):
        self.sp = sp
        a = np.unique(sp.aisle); d = np.unique(sp.dept)
        rows = np.arange(len(sp.items))
        F = np.zeros((len(sp.items), len(a) + len(d)), dtype=np.float32)
        F[rows, np.searchsorted(a, sp.aisle)] = 1
        F[rows, len(a) + np.searchsorted(d, sp.dept)] = 0.5
        self.F = F / np.linalg.norm(F, axis=1, keepdims=True)
    def scores(self, u):
        prof = np.asarray(self.sp.M[u] @ self.F).ravel()
        prof = prof / (np.linalg.norm(prof) + 1e-12)
        return self.F @ prof + 1e-6 * self.sp.pop / (self.sp.pop.max() + 1)   # tie-break: popularity


def evaluate(model, sp, k=10, exclude_seen=False, max_users=2000, seed=0):
    """Precision@k, hit-rate@k, recall@k on held-out order."""
    rng = np.random.default_rng(seed)
    users = list(sp.test)
    if len(users) > max_users:
        users = list(rng.choice(users, max_users, replace=False))
    P = H = R = 0.0
    for u in users:
        seen = np.zeros(len(sp.items), bool); seen[list(sp.sets[u])] = True
        rec = set(_top_k(model.scores(u), seen, k, exclude_seen).tolist())
        hit = len(rec & sp.test[u])
        P += hit / k; H += hit > 0; R += hit / len(sp.test[u])
    n = len(users)
    return dict(model=model.name, exclude_seen=exclude_seen, users=n,
                **{f"precision@{k}": round(P / n, 4), f"hit_rate@{k}": round(H / n, 4), f"recall@{k}": round(R / n, 4)})


def recommend_for(model, sp, user_id, k=10, exclude_seen=True):
    u = sp.uidx[user_id]
    seen = np.zeros(len(sp.items), bool); seen[list(sp.sets[u])] = True
    return [sp.items[i] for i in _top_k(model.scores(u), seen, k, exclude_seen)]
