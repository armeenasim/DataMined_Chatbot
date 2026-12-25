"""Chalao: python -m tests.test_core  (ya pytest). Chhote hand-made data par correctness."""
import itertools, math, random
import numpy as np
from engine.apriori import apriori
from engine.streams import Bloom, Reservoir
from engine.dfs import DFS
from engine.pcy import pcy, multistage, multihash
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


def test_pcy_variants_equal_bruteforce():
    ref = brute(B, 20)
    assert multistage(B, 20, 3, 1009)[0] == ref and multihash(B, 20, 3, 2003)[0] == ref


def test_bloom_and_reservoir():
    bl = Bloom(1000, 0.01)
    for i in range(1000): bl.add(i)
    assert all(i in bl for i in range(1000))
    assert sum(i in bl for i in range(1000, 11000)) / 10000 < 0.03
    r = Reservoir(10)
    for i in range(100): r.push(i)
    assert len(r.sample) == 10


def test_dfs_survives_server_loss():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        d = DFS(t + "/d", chunk_lines=10); d.put("f", [str(i) for i in range(55)])
        d.kill("cs0"); d.kill("cs1")
        assert [x for i in range(d.n_chunks("f")) for x in d.read_chunk("f", i)] == [str(i) for i in range(55)]
        d.re_replicate()
        assert all(len(c["servers"]) == 3 for c in d.meta["f"])


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"): v(); print("PASS", k)
