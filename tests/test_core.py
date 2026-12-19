"""Chalao: python -m tests.test_core  (ya pytest). Chhote hand-made data par correctness."""
import itertools, math, random
import numpy as np
from engine.apriori import apriori
from engine.pcy import pcy
from engine.son_spark import son_local
from engine.rules import make_rules
from engine.shingling import QueryMatcher
from engine.minhash_lsh import MinHasher
from engine.clustering import kmeans

random.seed(1)
B = [tuple(sorted(random.sample(range(1, 15), random.randint(2, 6)))) for _ in range(400)]


def brute(B, mc, max_k=3):
    out = {}
    for k in range(1, max_k + 1):
        cnt = {}
        for b in B:
            for c in itertools.combinations(b, k): cnt[c] = cnt.get(c, 0) + 1
        out.update({c: v for c, v in cnt.items() if v >= mc})
    return out


def test_apriori_pcy_son_equal_bruteforce():
    mc = 20
    ref = brute(B, mc)
    assert apriori(B, mc)[0] == ref
    assert pcy(B, mc, 3, 1009)[0] == ref
    assert son_local(B, mc / len(B), 4)[0] == ref


def test_rules_definitions():
    f = apriori(B, 20)[0]; n = len(B)
    r = make_rules(f, n, 0, 0)[0]
    assert math.isclose(r["confidence"], r["count"] / r["ant_count"])
    assert math.isclose(r["lift"], r["confidence"] / (r["cons_count"] / n))


def test_minhash_estimates_jaccard():
    a, b = set(range(0, 60)), set(range(30, 90))      # J = 30/90
    mh = MinHasher(400)
    est = (mh.signature(a) == mh.signature(b)).mean()
    assert abs(est - 1 / 3) < 0.07


def test_matcher_typo():
    qm = QueryMatcher([("Zinger Burger", 1), ("Chicken Biryani", 2)])
    assert qm.match("zingr burgar", 1)[0][0] == 1 and qm.match("biriyani", 1)[0][0] == 2


def test_kmeans_separates_blobs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, .1, (50, 2)), rng.normal(5, .1, (50, 2))])
    lab, _, _ = kmeans(X, 2)
    assert len(set(lab[:50])) == 1 and len(set(lab[50:])) == 1 and lab[0] != lab[-1]


def test_pcy_variants_match_basic():
    from engine.pcy import pcy_multistage, pcy_multihash
    mc = 20
    ref = brute(B, mc)
    assert pcy_multistage(B, mc, 3, 1009)[0] == ref
    assert pcy_multihash(B, mc, 3, 509)[0] == ref


def test_dfs_mapreduce_round_trip():
    from engine.dfs_mapreduce import SimulatedDFS, mapreduce, count_mapper, count_reducer, count_combiner
    dfs = SimulatedDFS(n_servers=4, replication=2, chunk_lines=100)
    rows = [(item,) for b in B for item in b]
    dfs.store_file("test", rows)
    counts, cost = mapreduce(dfs, "test", count_mapper, count_reducer, combiner=count_combiner)
    from collections import Counter
    exact = Counter(item for b in B for item in b)
    assert dict(counts) == dict(exact)


def test_dfs_failure_recovery():
    from engine.dfs_mapreduce import SimulatedDFS
    dfs = SimulatedDFS(n_servers=4, replication=2, chunk_lines=100)
    dfs.store_file("data", [[1, 2], [3, 4]])
    dfs.kill_server("cs_0")
    result = dfs.read_file("data")
    assert result == [[1, 2], [3, 4]]


def test_bloom_filter_no_false_negatives():
    from engine.streams import BloomFilter
    bf = BloomFilter(expected_n=200, fp_rate=0.01)
    items = list(range(200))
    for i in items:
        bf.add(i)
    for i in items:
        assert i in bf


def test_reservoir_sampler_size():
    from engine.streams import ReservoirSampler
    rs = ReservoirSampler(k=50)
    rs.observe_many(range(10000))
    assert len(rs.sample()) == 50


def test_bfr_produces_k_clusters():
    from engine.clustering import bfr
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(i * 5, 0.5, (30, 3)) for i in range(3)])
    lab, C, sse = bfr(X, 3, chunk_size=20, seed=0)
    assert len(set(lab)) == 3
    assert C.shape == (3, 3)


def test_cure_produces_k_clusters():
    from engine.clustering import cure
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(i * 5, 0.5, (30, 3)) for i in range(3)])
    lab, C, sse = cure(X, 3, seed=0)
    assert len(set(lab)) == 3


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"): v(); print("PASS", k)
