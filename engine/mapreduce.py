"""M1 (b): MapReduce from scratch: map -> combine -> partition -> shuffle -> reduce, with task retry.
comm_cost = (key, value) pairs that are shuffled."""
from collections import defaultdict


def partition(key, n):
    return hash(key) % n


def run(n_splits, read_split, mapper, reducer, combiner=None, partitioner=partition, n_reducers=4, on_map_start=None):
    buckets = [defaultdict(list) for _ in range(n_reducers)]
    stats = dict(map_tasks=n_splits, map_output=0, comm_cost=0, retries=0)
    for i in range(n_splits):
        if on_map_start:
            on_map_start(i)                              # failure injection happens here
        for attempt in range(3):
            try:
                lines = read_split(i)
                break
            except IOError:
                stats["retries"] += 1
                if attempt == 2:
                    raise
        local = defaultdict(list)
        for ln in lines:
            for k, v in mapper(ln):
                local[k].append(v); stats["map_output"] += 1
        for k, vs in local.items():
            if combiner:
                vs = [combiner(k, vs)]
            buckets[partitioner(k, n_reducers)][k].extend(vs)
            stats["comm_cost"] += len(vs)
    out = []
    for b in buckets:
        for k, vs in b.items():
            out.extend(reducer(k, vs))
    return out, stats


def natural_join(dfs, left, right, key_left, key_right):
    """Reduce-side natural join: group both files by join key, then cross product."""
    nl, nr = dfs.n_chunks(left), dfs.n_chunks(right)

    def read(i):
        side = "L" if i < nl else "R"
        name, j = (left, i) if i < nl else (right, i - nl)
        return [(side, ln) for ln in dfs.read_chunk(name, j)]

    def mapper(rec):
        side, ln = rec
        f = ln.split("\t")
        k = f.pop(key_left if side == "L" else key_right)
        yield k, (side, f)

    def reducer(k, vs):
        L = [f for s, f in vs if s == "L"]
        R = [f for s, f in vs if s == "R"]
        for a in L:
            for b in R:
                yield "\t".join([k] + a + b)

    return run(nl + nr, read, mapper, reducer)
