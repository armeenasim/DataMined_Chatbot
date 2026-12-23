
"""
 python -m pytest tests -v        (sirf PASS/FAIL)
         python -m pytest tests -v -s     (tables bhi dikhao)

A. Haath se banaye 10 orders  -> har number copy par check ho sakta hai
B. Chhupa hua (planted) pattern -> algorithm usay dhoondta hai, random data par chup rehta hai
C. Poora run_all.py, temporary folder me (data/ aur results/ ko nahi chherta)
"""
import json, math, random, sys
from functools import partial

import pytest

import run_all
from engine import data_prep
from engine.apriori import apriori
from engine.dfs_mapreduce import demo_dfs_mapreduce
from engine.gen_demo_data import make
from engine.pcy import pcy, pcy_multistage, pcy_multihash
from engine.rules import make_rules, bonferroni_filter
from engine.son_spark import son_local

# ---------- A. Haath se banaye orders ----------
BURGER, FRIES, COLA, PIZZA, SALAD = 1, 2, 3, 4, 5
ORDERS = ([(BURGER, FRIES, COLA)] * 4 + [(BURGER, FRIES)] * 2
          + [(COLA, PIZZA)] + [(PIZZA,)] * 2 + [(COLA, SALAD)])
MIN_COUNT = 3          # 10 orders ka 30%
EXPECTED = {
    (BURGER,): 6, (FRIES,): 6, (COLA,): 6, (PIZZA,): 3,          # Salad (1) bahar
    (BURGER, FRIES): 6, (BURGER, COLA): 4, (FRIES, COLA): 4,     # Cola+Pizza (1) bahar
    (BURGER, FRIES, COLA): 4,
}

ALGORITHMS = {
    "A-Priori": lambda b, mc: apriori(b, mc),
    "PCY Basic": lambda b, mc: pcy(b, mc),
    "PCY Multistage": lambda b, mc: pcy_multistage(b, mc),
    "PCY Multihash": lambda b, mc: pcy_multihash(b, mc),
    "SON Local": lambda b, mc: son_local(b, mc / len(b), n_parts=2),
}


@pytest.mark.parametrize("name", ALGORITHMS)
def test_small_orders_give_hand_counted_answer(name):
    freq, _ = ALGORITHMS[name](ORDERS, MIN_COUNT)
    print(f"\n{name}: {freq}")
    assert freq == EXPECTED


def test_pcy_skips_a_pair_that_apriori_counts():
    # A-Priori 4 pairs ginta hai; PCY Cola+Pizza ko bucket se hi nikal deta hai
    assert apriori(ORDERS, MIN_COUNT)[1]["candidates"][2] == 4
    assert pcy(ORDERS, MIN_COUNT)[1]["candidates"][2] == 3


def test_rule_cola_to_burger_by_hand():
    rules = make_rules(EXPECTED, len(ORDERS), min_conf=0, min_lift=0)
    r = next(r for r in rules if r["antecedent"] == (COLA,) and r["consequent"] == (BURGER,))
    assert r["support"] == pytest.approx(4 / 10)
    assert r["confidence"] == pytest.approx(4 / 6)
    assert r["lift"] == pytest.approx((4 / 6) / (6 / 10))
    assert r["interest"] == pytest.approx(4 / 6 - 6 / 10)


def test_mapreduce_survives_server_failure():
    out = demo_dfs_mapreduce(ORDERS)
    assert out["count_match_pandas"] and out["recovery_after_failure"]
    assert out["join_rows"] == sum(len(b) for b in ORDERS)


# ---------- B. Planted pattern ----------
BUNDLE = (101, 102, 103)


def random_orders(n=3000, planted=False, seed=7):
    """100 items me se random 5; planted=True ho to ~10% orders me BUNDLE bhi daalo."""
    rng = random.Random(seed)
    orders = []
    for _ in range(n):
        items = set(rng.sample(range(1, 101), 5))
        if planted and rng.random() < 0.10:
            items |= set(BUNDLE)
        orders.append(tuple(sorted(items)))
    return orders


def significant_rules(orders, min_count):
    freq, stats = apriori(orders, min_count)
    rules = make_rules(freq, len(orders), min_conf=0, min_lift=1.0)
    kept, _ = bonferroni_filter(rules, len(orders), sum(stats["candidates"].values()))
    return freq, rules, kept


def test_planted_bundle_is_found():
    freq, rules, kept = significant_rules(random_orders(planted=True), min_count=5)
    top = max(kept, key=lambda r: r["lift"])
    print(f"\nRules {len(rules)} -> Bonferroni ke baad {len(kept)}; top lift {top['lift']:.1f}")
    assert BUNDLE in freq
    assert set(top["antecedent"] + top["consequent"]) <= set(BUNDLE)
    # har bachne wale rule me bundle ke kam az kam 2 items hain; baqi item sirf sath aa gaya
    # (jaise 101 + 7 -> 102), is liye rules zyada hain magar pattern ek hi hai
    assert all(len(set(r["antecedent"] + r["consequent"]) & set(BUNDLE)) >= 2 for r in kept)


def test_random_orders_give_no_significant_rules():
    _, rules, kept = significant_rules(random_orders(), min_count=5)
    print(f"\nRandom data: rules {len(rules)} -> Bonferroni ke baad {len(kept)}")
    assert len(rules) > 100      # filter se pehle bohat se "patterns" nazar aate hain
    assert kept == []            # filter ke baad koi nahi


def test_fewer_buckets_show_why_pcy_variants_exist():
    orders, mc = random_orders(planted=True), 20
    base, base_stats = apriori(orders, mc)
    got = {}
    for name, fn in (("basic", pcy), ("multistage", pcy_multistage), ("multihash", pcy_multihash)):
        freq, stats = fn(orders, mc, 3, 2003)
        assert freq == base      # collisions se jawab kabhi nahi badalta
        got[name] = stats["candidates"][2]
    print(f"\nCandidate pairs: apriori={base_stats['candidates'][2]} {got}")
    assert got["multistage"] < got["basic"] < base_stats["candidates"][2]
    assert got["multihash"] < got["basic"]


# ---------- C. Poora run_all.py ----------
def test_full_run(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    make(raw, n_users=200)       # Instacart-format CSVs, sirf is test ke liye
    monkeypatch.setattr(run_all, "RES", tmp_path)
    monkeypatch.setattr(data_prep, "prepare", partial(data_prep.prepare, out=tmp_path))
    monkeypatch.setattr(data_prep, "load", partial(data_prep.load, tmp_path / "data.pkl"))
    monkeypatch.setattr(sys, "argv", ["run_all.py", "--raw", str(raw), "--minsup", "0.01"])

    run_all.main()

    res = json.loads((tmp_path / "results.json").read_text())
    assert res["data"]["users"] == 200
    assert res["data"]["min_count"] == math.ceil(0.01 * res["data"]["baskets"])
    assert res["dfs_mapreduce"]["recovery_after_failure"]
    assert len(res["algorithms"]) == 5
    assert all(a["same_as_apriori"] for a in res["algorithms"])
    assert res["matches_mlxtend"] is True or "skipped" in str(res["matches_mlxtend"])
    assert 0 < res["rules"]["rules_after"] <= res["rules"]["rules_before"]
