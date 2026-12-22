"""Phase 1 (30%) pipeline: M1 DFS + MapReduce, M3 frequent itemsets, M2 rules + Bonferroni.

Usage:
    python run_all.py --raw data/raw --users 10000 --minsup 0.003
    python run_all.py --raw data/raw --users 10000 --minsup 0.003 --spark
Output: results/results.json
"""
import argparse, json, math, time
from pathlib import Path

from engine.config import RAW, RES
from engine import data_prep
from engine.dfs_mapreduce import demo_dfs_mapreduce
from engine.apriori import apriori, measured
from engine.pcy import pcy, pcy_multistage, pcy_multihash
from engine.son_spark import son_local, son_spark
from engine.rules import make_rules, expected_pairs_by_chance, bonferroni_filter


def step(msg):
    print(f"\n=== {msg}", flush=True)


def timed(fn, *args):
    """Sirf runtime (memory tracking ke baghair, taake time fair ho)."""
    t0 = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - t0


def benchmark(fn, *args):
    """Ek run time ke liye, doosra peak memory ke liye."""
    (freq, stats), seconds = timed(fn, *args)
    _, _, peak_mb = measured(fn, *args)
    return freq, stats, seconds, peak_mb


def check_with_mlxtend(baskets, freq, min_count):
    """Library sirf answer verify karne ke liye (FP-Growth: kam memory, same itemsets)."""
    try:
        import pandas as pd
        from mlxtend.frequent_patterns import fpgrowth as mlx
        from mlxtend.preprocessing import TransactionEncoder
    except ImportError:
        return "skipped (mlxtend install nahi)"
    # sirf frequent items rakho (memory bachti hai, jawab wohi rehta hai)
    items = sorted(k[0] for k in freq if len(k) == 1)
    pos = {item: j for j, item in enumerate(items)}
    rows = [[pos[i] for i in basket if i in pos] for basket in baskets]
    te = TransactionEncoder().fit(rows + [list(range(len(items)))])
    df = pd.DataFrame(te.transform(rows), columns=te.columns_)
    ref = mlx(df, min_support=min_count / len(baskets), max_len=3, use_colnames=True)
    return {tuple(sorted(items[j] for j in s)) for s in ref.itemsets} == set(freq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="Instacart CSV folder (default data/raw)")
    ap.add_argument("--users", type=int, default=10000)
    ap.add_argument("--minsup", type=float, default=0.003)
    ap.add_argument("--min-conf", type=float, default=0.2)
    ap.add_argument("--min-lift", type=float, default=1.2)
    ap.add_argument("--partitions", type=int, default=4, help="SON partitions")
    ap.add_argument("--spark", action="store_true", help="SON ko PySpark par bhi chalao")
    ap.add_argument("--skip-prep", action="store_true", help="pehle se bana data.pkl use karo")
    a = ap.parse_args()
    R = {"config": vars(a)}

    step("1. Data prep")
    if not a.skip_prep:
        data_prep.prepare(a.users, raw=Path(a.raw) if a.raw else RAW)
    data = data_prep.load()
    B = data["baskets"]
    n = len(B)
    min_count = math.ceil(a.minsup * n)
    names = {int(r.product_id): r.product_name for r in data["products"].itertuples()}
    R["data"] = dict(baskets=n, users=len(data["user_hist"]),
                     min_support=a.minsup, min_count=min_count)
    print(R["data"])

    step("2. M1: Distributed File System + MapReduce")
    R["dfs_mapreduce"] = demo_dfs_mapreduce(B)
    print(R["dfs_mapreduce"])

    step("3. M3: A-Priori, PCY (3 variants), SON")
    runs = [
        ("A-Priori", apriori, (B, min_count)),
        ("PCY Basic", pcy, (B, min_count, 3, 1_000_003)),
        ("PCY Multistage", pcy_multistage, (B, min_count, 3, 1_000_003)),
        ("PCY Multihash", pcy_multihash, (B, min_count, 3, 500_009)),
        ("SON Local", son_local, (B, a.minsup, a.partitions)),
    ]
    table, base, base_stats = [], None, None
    for name, fn, args in runs:
        freq, stats, seconds, peak_mb = benchmark(fn, *args)
        if base is None:                      # A-Priori = baseline
            base, base_stats = freq, stats
        pairs = stats.get("candidates", {}).get(2)
        table.append(dict(algorithm=name, seconds=round(seconds, 2), peak_mb=round(peak_mb, 1),
                          candidate_pairs=pairs, same_as_apriori=freq == base,
                          extra={k: v for k, v in stats.items() if k not in ("candidates", "variant")}))

    if a.spark:
        (freq, stats), seconds = timed(son_spark, B, a.minsup, a.partitions)
        table.append(dict(algorithm="SON Spark", seconds=round(seconds, 2), peak_mb=None,
                          candidate_pairs=None, same_as_apriori=freq == base, extra=stats))

    print(f"\n{'Algorithm':<16}{'Time(s)':>9}{'PeakMB':>9}{'CandPairs':>11}  Same?")
    for r in table:
        mb = "-" if r["peak_mb"] is None else r["peak_mb"]
        cp = "-" if r["candidate_pairs"] is None else r["candidate_pairs"]
        print(f"{r['algorithm']:<16}{r['seconds']:>9}{mb:>9}{cp:>11}  {r['same_as_apriori']}")
    R["algorithms"] = table
    R["matches_mlxtend"] = check_with_mlxtend(B, base, min_count)
    print("Matches mlxtend:", R["matches_mlxtend"])

    step("4. M2: Association rules + Bonferroni")
    rules = make_rules(base, n, min_conf=a.min_conf, min_lift=a.min_lift)
    item_counts = {k[0]: c for k, c in base.items() if len(k) == 1}
    n_tests = sum(base_stats["candidates"].values())
    expected = expected_pairs_by_chance(item_counts, n, min_count)
    kept, threshold = bonferroni_filter(rules, n, n_tests)
    top = sorted(kept, key=lambda r: -r["lift"])[:15]
    R["rules"] = dict(
        frequent_pairs=sum(1 for k in base if len(k) == 2),
        expected_pairs_by_chance=round(expected, 1),
        n_tests=n_tests, bonferroni_threshold=threshold,
        rules_before=len(rules), rules_after=len(kept),
        top_rules=[dict(antecedent=[names[i] for i in r["antecedent"]],
                        consequent=[names[i] for i in r["consequent"]],
                        support=round(r["support"], 4), confidence=round(r["confidence"], 3),
                        lift=round(r["lift"], 2), interest=round(r["interest"], 3)) for r in top])
    print({k: v for k, v in R["rules"].items() if k != "top_rules"})
    for r in R["rules"]["top_rules"][:5]:
        print(f"  {' + '.join(r['antecedent'])} -> {' + '.join(r['consequent'])}"
              f"  (conf {r['confidence']}, lift {r['lift']})")

    out = RES / "results.json"
    with open(out, "w") as f:
        json.dump(R, f, indent=1, default=str)
    print(f"\nDONE -> {out}")


if __name__ == "__main__":
    main()
