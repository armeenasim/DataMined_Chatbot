"""Phase 1 (30%) tests. Chalao: python -m tests.test_core  (ya pytest)."""
import itertools, math, random
from collections import Counter

from engine.apriori import apriori
from engine.pcy import pcy, pcy_multistage, pcy_multihash, _h, _h2
from engine.son_spark import son_local
from engine.rules import make_rules, bonferroni_filter
from engine.dfs_mapreduce import (SimulatedDFS, mapreduce, mapreduce_join,
                                  count_mapper, count_combiner, count_reducer)

random.seed(1)
B = [tuple(sorted(random.sample(range(1, 15), random.randint(2, 6)))) for _ in range(400)]
MC = 20


def brute(baskets, min_count, max_k=3):
    """Seedha saare combinations gino: ye sahi jawab (reference) hai."""
    cnt = Counter(c for b in baskets for k in range(1, max_k + 1)
                  for c in itertools.combinations(b, k))
    return {c: v for c, v in cnt.items() if v >= min_count}


# ---------- M3 ----------
def test_apriori_matches_bruteforce():
    assert apriori(B, MC)[0] == brute(B, MC)


def test_pcy_basic_matches_bruteforce():
    assert pcy(B, MC, 3, 1009)[0] == brute(B, MC)


def test_pcy_variants_match_bruteforce():
    assert pcy_multistage(B, MC, 3, 1009)[0] == brute(B, MC)
    assert pcy_multihash(B, MC, 3, 509)[0] == brute(B, MC)


def test_pcy_hash_uses_both_items():
    for h, nb in ((_h, 1_000_003), (_h, 500_009), (_h2, 500_009), (_h2, 1_000_003)):
        assert len({h(x, 777, nb) for x in range(1, 101)}) == 100


def test_son_matches_bruteforce():
    assert son_local(B, MC / len(B), 4)[0] == brute(B, MC)


# ---------- M2 ----------
def test_rules_definitions():
    n = len(B)
    r = make_rules(apriori(B, MC)[0], n, 0, 0)[0]
    assert math.isclose(r["confidence"], r["count"] / r["ant_count"])
    assert math.isclose(r["lift"], r["confidence"] / (r["cons_count"] / n))


def test_bonferroni_keeps_real_pattern_drops_chance():
    n = 1000
    real = dict(antecedent=(1,), consequent=(2,), count=200, ant_count=200, cons_count=200)
    chance = dict(antecedent=(3,), consequent=(4,), count=250, ant_count=500, cons_count=500)
    kept, _ = bonferroni_filter([real, chance], n, n_tests=10_000)
    assert kept == [real]


# ---------- M1 ----------
def test_mapreduce_count():
    dfs = SimulatedDFS(n_servers=4, replication=2, chunk_lines=100)
    dfs.store_file("items", [(i,) for b in B for i in b])
    counts, cost = mapreduce(dfs, "items", count_mapper, count_reducer, combiner=count_combiner)
    assert counts == dict(Counter(i for b in B for i in b))
    assert cost < sum(len(b) for b in B)          # combiner ne shuffle kam kiya


def test_mapreduce_natural_join():
    dfs = SimulatedDFS(n_servers=4, replication=2, chunk_lines=2)
    dfs.store_file("orders", [(1, "ali"), (2, "sara"), (3, "zain")])
    dfs.store_file("lines", [(1, "burger"), (1, "fries"), (2, "pizza")])
    joined, _ = mapreduce_join(dfs, "orders", "lines")
    assert sorted(joined) == [(1, "ali", "burger"), (1, "ali", "fries"), (2, "sara", "pizza")]


def test_dfs_failure_recovery():
    dfs = SimulatedDFS(n_servers=4, replication=2, chunk_lines=100)
    dfs.store_file("data", [[1, 2], [3, 4]])
    first, second = dfs.metadata["data_chunk_0"]
    dfs.kill_server(first)                        # wohi server jis par chunk hai
    assert dfs.read_file("data") == [[1, 2], [3, 4]]
    dfs.kill_server(second)                       # ab dono replicas down
    try:
        dfs.read_file("data")
    except IOError:
        return
    raise AssertionError("saare replicas down hon to read fail hona chahiye")


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"\n{len(tests)}/{len(tests)} tests passed")
