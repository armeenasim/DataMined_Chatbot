"""PCY (Park-Chen-Yu) from scratch (Week 10).
Pass 1: along with item counts, hash every pair into a bucket. Pass 2: a pair is counted only
if (a) both items are frequent AND (b) its bucket is frequent (bitmap).
Benefit: pair-count table is smaller -> less memory."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from .apriori import extend_levels

_TRI = {}


def _tri(n):
    if n not in _TRI:
        _TRI[n] = np.triu_indices(n, 1)
    return _TRI[n]


def _h(x, y, nb):
    return (x * 1000003 + y) % nb


def pcy(baskets, min_count, max_k=3, n_buckets=1_000_003):
    stats = {"candidates": {}}
    ic = defaultdict(int)
    buckets = np.zeros(n_buckets, dtype=np.int32)
    for b in baskets:                              # ---- PASS 1
        for i in b:
            ic[i] += 1
        if len(b) > 1:
            arr = np.asarray(b, dtype=np.int64)
            ii, jj = _tri(len(arr))
            np.add.at(buckets, (arr[ii] * 1000003 + arr[jj]) % n_buckets, 1)
    L1 = {(i,): c for i, c in ic.items() if c >= min_count}
    fi = {i for (i,) in L1}
    bitmap = buckets >= min_count                   # between passes: counts -> bitmap (1 bit/bucket)
    stats["frequent_buckets"] = int(bitmap.sum())
    pc = defaultdict(int)
    for b in baskets:                              # ---- PASS 2
        t = [i for i in b if i in fi]
        for x, y in combinations(t, 2):
            if bitmap[_h(x, y, n_buckets)]:
                pc[(x, y)] += 1
    stats["candidates"][2] = len(pc)
    freq = dict(L1)
    L2 = {p: c for p, c in pc.items() if c >= min_count}
    freq.update(L2)
    if max_k >= 3:
        extend_levels(baskets, L2, min_count, max_k, freq, stats)
    return freq, stats


def _pass1(baskets, n_buckets):
    ic, buckets = defaultdict(int), np.zeros(n_buckets, dtype=np.int64)
    for b in baskets:
        for i in b:
            ic[i] += 1
        if len(b) > 1:
            arr = np.asarray(b, dtype=np.int64)
            ii, jj = _tri(len(arr))
            np.add.at(buckets, (arr[ii] * 1000003 + arr[jj]) % n_buckets, 1)
    return ic, buckets


def _finish(baskets, min_count, max_k, ic, passes, stats):
    """passes: [(hash_fn, bitmap)]. Count pair only if its bucket is frequent in every bitmap."""
    L1 = {(i,): c for i, c in ic.items() if c >= min_count}
    fi = {i for (i,) in L1}
    pc = defaultdict(int)
    for b in baskets:
        for x, y in combinations([i for i in b if i in fi], 2):
            if all(bm[h(x, y)] for h, bm in passes):
                pc[(x, y)] += 1
    stats["candidates"][2] = len(pc)
    freq = dict(L1)
    L2 = {p: c for p, c in pc.items() if c >= min_count}
    freq.update(L2)
    if max_k >= 3:
        extend_levels(baskets, L2, min_count, max_k, freq, stats)
    return freq, stats


def multistage(baskets, min_count, max_k=3, n_buckets=1_000_003):
    """3 passes: pass-2 hashes only pass-1 candidate pairs with SECOND hash to buckets again."""
    ic, b1 = _pass1(baskets, n_buckets)
    bm1 = b1 >= min_count
    h1 = lambda x, y: (x * 1000003 + y) % n_buckets
    n2 = n_buckets - 2
    h2 = lambda x, y: (x * 31337 + y * 7919) % n2
    fi = {i for i, c in ic.items() if c >= min_count}
    b2 = np.zeros(n2, dtype=np.int64)
    for b in baskets:
        for x, y in combinations([i for i in b if i in fi], 2):
            if bm1[h1(x, y)]:
                b2[h2(x, y)] += 1
    return _finish(baskets, min_count, max_k, ic, [(h1, bm1), (h2, b2 >= min_count)], {"candidates": {}})


def multihash(baskets, min_count, max_k=3, n_buckets=1_000_003):
    """Pass-1 memory split into two half-sized tables: two independent hash functions, both filter."""
    half = n_buckets // 2
    h1 = lambda x, y: (x * 1000003 + y) % half
    h2 = lambda x, y: (x * 31337 + y * 7919) % half
    ic = defaultdict(int)
    t1, t2 = np.zeros(half, dtype=np.int64), np.zeros(half, dtype=np.int64)
    for b in baskets:
        for i in b:
            ic[i] += 1
        for x, y in combinations(b, 2):
            t1[h1(x, y)] += 1
            t2[h2(x, y)] += 1
    return _finish(baskets, min_count, max_k, ic, [(h1, t1 >= min_count), (h2, t2 >= min_count)], {"candidates": {}})
