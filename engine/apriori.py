"""A-Priori from scratch (Week 9-10).
Idea: if itemset is frequent, then all its subsets must also be frequent (monotonicity).
So we proceed level-by-level: L1 -> candidates C2 -> L2 -> C3 -> L3 ...
Baskets: sorted tuples of int item ids. min_count: absolute count (support * n)."""
from collections import defaultdict
from itertools import combinations
import time, tracemalloc


def count_items(baskets):
    c = defaultdict(int)
    for b in baskets:
        for i in b:
            c[i] += 1
    return c


def gen_candidates(prev, k):
    """Join step: two (k-1)-itemsets with same prefix -> k-itemset. Prune: every (k-1)-subset must be frequent."""
    prev_sorted = sorted(prev)
    prev_set = set(prev_sorted)
    out = []
    for i, a in enumerate(prev_sorted):
        for b in prev_sorted[i + 1:]:
            if a[:-1] != b[:-1]:
                break
            c = a + (b[-1],)
            if all(c[:x] + c[x + 1:] in prev_set for x in range(len(c) - 2)):
                out.append(c)
    return out


def count_candidates(baskets, cands, k):
    cset = set(cands)
    in_c = {x for c in cands for x in c}
    counts = defaultdict(int)
    for b in baskets:
        t = [i for i in b if i in in_c]
        if len(t) < k:
            continue
        for combo in combinations(t, k):
            if combo in cset:
                counts[combo] += 1
    return counts


def extend_levels(baskets, L2, min_count, max_k, freq, stats):
    prev, k = L2, 3
    while prev and k <= max_k:
        cands = gen_candidates(list(prev), k)
        stats["candidates"][k] = len(cands)
        if not cands:
            break
        cnt = count_candidates(baskets, cands, k)
        prev = {c: v for c, v in cnt.items() if v >= min_count}
        freq.update(prev)
        k += 1


def apriori(baskets, min_count, max_k=3):
    stats = {"candidates": {}}
    ic = count_items(baskets)
    L1 = {(i,): c for i, c in ic.items() if c >= min_count}
    freq = dict(L1)
    fi = {i for (i,) in L1}
    pc = defaultdict(int)
    for b in baskets:
        t = [i for i in b if i in fi]
        for p in combinations(t, 2):      # pass 2: EVERY frequent-item pair is counted (memory heavy)
            pc[p] += 1
    stats["candidates"][2] = len(pc)
    L2 = {p: c for p, c in pc.items() if c >= min_count}
    freq.update(L2)
    if max_k >= 3:
        extend_levels(baskets, L2, min_count, max_k, freq, stats)
    return freq, stats


def measured(fn, *a, **kw):
    """Run with runtime + peak memory (tracemalloc)."""
    tracemalloc.start(); t0 = time.perf_counter()
    res = fn(*a, **kw)
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    return res, dt, peak / 1e6
