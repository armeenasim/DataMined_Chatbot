"""PCY (Park-Chen-Yu) from scratch (Week 10).
Pass 1 me item counts ke saath har pair ko hash bucket me daalte hain. Pass 2 me pair tabhi count
hota hai jab (a) dono items frequent hon AND (b) uska bucket frequent ho (bitmap).
Faida: pair-count table chhota -> memory kam."""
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
    return (x * 92821 + y) % nb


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
            np.add.at(buckets, _h(arr[ii], arr[jj], n_buckets), 1)
    L1 = {(i,): c for i, c in ic.items() if c >= min_count}
    fi = {i for (i,) in L1}
    bitmap = buckets >= min_count                   # between passes: counts -> True/False bitmap
    del buckets                                     # int32 counts ki memory free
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


def _h2(x, y, nb):
    return (x * 49999 + y * 65599) % nb


def pcy_multistage(baskets, min_count, max_k=3, n_buckets=1_000_003):
    """Multistage PCY: Pass 1 -> bitmap1, Pass 1.5 (sirf bitmap1 wale pairs) -> bitmap2,
    Pass 2 me dono bitmaps check -> aur kam candidates."""
    stats = {"candidates": {}, "variant": "multistage"}
    ic = defaultdict(int)
    buckets1 = np.zeros(n_buckets, dtype=np.int32)
    for b in baskets:
        for i in b:
            ic[i] += 1
        if len(b) > 1:
            arr = np.asarray(b, dtype=np.int64)
            ii, jj = _tri(len(arr))
            np.add.at(buckets1, _h(arr[ii], arr[jj], n_buckets), 1)
    L1 = {(i,): c for i, c in ic.items() if c >= min_count}
    fi = {i for (i,) in L1}
    bitmap1 = buckets1 >= min_count
    del buckets1
    stats["frequent_buckets_pass1"] = int(bitmap1.sum())

    buckets2 = np.zeros(n_buckets, dtype=np.int32)
    for b in baskets:
        t = [i for i in b if i in fi]
        for x, y in combinations(t, 2):
            if bitmap1[_h(x, y, n_buckets)]:
                buckets2[_h2(x, y, n_buckets)] += 1
    bitmap2 = buckets2 >= min_count
    del buckets2
    stats["frequent_buckets_pass2"] = int(bitmap2.sum())

    pc = defaultdict(int)
    for b in baskets:
        t = [i for i in b if i in fi]
        for x, y in combinations(t, 2):
            if bitmap1[_h(x, y, n_buckets)] and bitmap2[_h2(x, y, n_buckets)]:
                pc[(x, y)] += 1
    stats["candidates"][2] = len(pc)
    freq = dict(L1)
    L2 = {p: c for p, c in pc.items() if c >= min_count}
    freq.update(L2)
    if max_k >= 3:
        extend_levels(baskets, L2, min_count, max_k, freq, stats)
    return freq, stats


def pcy_multihash(baskets, min_count, max_k=3, n_buckets=500_009):
    """Multihash PCY: Pass 1 me DO hash tables ek saath bharte hain (chhoti, aadhi memory).
    Pass 2 me pair tabhi count hota hai jab DONO bitmaps me frequent ho."""
    stats = {"candidates": {}, "variant": "multihash"}
    ic = defaultdict(int)
    buckets1 = np.zeros(n_buckets, dtype=np.int32)
    buckets2 = np.zeros(n_buckets, dtype=np.int32)
    for b in baskets:
        for i in b:
            ic[i] += 1
        if len(b) > 1:
            arr = np.asarray(b, dtype=np.int64)
            ii, jj = _tri(len(arr))
            np.add.at(buckets1, _h(arr[ii], arr[jj], n_buckets), 1)
            np.add.at(buckets2, _h2(arr[ii], arr[jj], n_buckets), 1)
    L1 = {(i,): c for i, c in ic.items() if c >= min_count}
    fi = {i for (i,) in L1}
    bitmap1 = buckets1 >= min_count
    bitmap2 = buckets2 >= min_count
    del buckets1, buckets2
    stats["frequent_buckets_h1"] = int(bitmap1.sum())
    stats["frequent_buckets_h2"] = int(bitmap2.sum())

    pc = defaultdict(int)
    for b in baskets:
        t = [i for i in b if i in fi]
        for x, y in combinations(t, 2):
            if bitmap1[_h(x, y, n_buckets)] and bitmap2[_h2(x, y, n_buckets)]:
                pc[(x, y)] += 1
    stats["candidates"][2] = len(pc)
    freq = dict(L1)
    L2 = {p: c for p, c in pc.items() if c >= min_count}
    freq.update(L2)
    if max_k >= 3:
        extend_levels(baskets, L2, min_count, max_k, freq, stats)
    return freq, stats
