"""SON algorithm (Savasere-Omiecinski-Navathe) - MapReduce, 2 passes (Week 2-3, 10).
Pass 1: har partition par local A-Priori (threshold = s * partition_size) -> candidates (union).
         Koi bhi globally frequent itemset kisi na kisi partition me locally frequent zaroor hoga -> no false negatives.
Pass 2: candidates ki exact global counts (map: per-partition counts + combiner, reduce: sum) -> filter.
`son_local` same logic bina Spark ke (testing/fallback); `son_spark` PySpark local mode me."""
import os, sys, math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from .apriori import apriori


def local_candidates(part, support):
    part = list(part)
    if not part:
        return []
    mc = max(1, math.ceil(support * len(part)))
    freq, _ = apriori(part, mc, max_k=MAX_K[0])
    return list(freq.keys())


def count_in_partition(part, cands):
    cset = set(cands)
    sizes = sorted({len(c) for c in cands})
    in_c = {x for c in cands for x in c}
    counts = defaultdict(int)                       # <- combiner: partition-level local sum
    for b in part:
        t = [i for i in b if i in in_c]
        for k in sizes:
            if len(t) >= k:
                for combo in combinations(t, k):
                    if combo in cset:
                        counts[combo] += 1
    return counts


MAX_K = [3]


def son_local(baskets, support, n_parts=4, max_k=3):
    MAX_K[0] = max_k
    n = len(baskets)
    parts = [baskets[i::n_parts] for i in range(n_parts)]
    cands = set()
    for p in parts:
        cands.update(local_candidates(p, support))
    total, comm = defaultdict(int), 0
    for p in parts:
        loc = count_in_partition(p, cands)
        comm += len(loc)                            # (key,value) pairs jo shuffle hote
        for k, v in loc.items():
            total[k] += v
    mc = math.ceil(support * n)
    return {k: v for k, v in total.items() if v >= mc}, {"n_candidates": len(cands), "comm_pairs": comm}


def son_spark(baskets, support, n_parts=4, max_k=3):
    root = str(Path(__file__).resolve().parents[1])
    os.environ["PYTHONPATH"] = root + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master(f"local[{n_parts}]").appName("SON")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    sc = spark.sparkContext
    MAX_K[0] = max_k
    n = len(baskets)
    rdd = sc.parallelize(baskets, n_parts).cache()
    sup, mk = support, max_k

    def p1(it):
        MAX_K[0] = mk
        return iter(local_candidates(it, sup))
    cands = rdd.mapPartitions(p1).distinct().collect()          # PASS 1 (map + distinct)
    bc = sc.broadcast(cands)
    comm = sc.accumulator(0)

    def p2(it):
        loc = count_in_partition(it, bc.value)
        comm.add(len(loc))
        return iter(loc.items())
    counts = rdd.mapPartitions(p2).reduceByKey(lambda a, b: a + b).collect()   # PASS 2 (reduce)
    mc = math.ceil(support * n)
    res = {k: v for k, v in counts if v >= mc}
    spark.stop()
    return res, {"n_candidates": len(cands), "comm_pairs": comm.value}
