"""M1 demo + verification on the sampled Instacart orders:
DFS -> MapReduce natural join -> baskets -> item counts (combiner) -> Pandas se compare -> server failure recovery
-> add-to-cart order se directed item graph (M7 ke liye)."""
import time
from collections import Counter
import pandas as pd
from .config import RAW, PROC
from .dfs import DFS
from .mapreduce import run, natural_join


def _rows(path, keep, cols):
    for ch in pd.read_csv(path, usecols=cols, chunksize=1_000_000):
        ch = ch[ch.order_id.isin(keep)]
        yield ch[cols]


def run_m1(raw=RAW, data=None, max_orders=30_000):
    t0 = time.perf_counter()
    orders = pd.read_csv(raw / "orders.csv", usecols=["order_id", "user_id", "eval_set"])
    users = set(data["user_hist"])
    orders = orders[orders.user_id.isin(users) & (orders.eval_set == "prior")].head(max_orders)
    keep = set(orders.order_id)
    op = pd.concat(_rows(raw / "order_products__prior.csv", keep, ["order_id", "product_id", "add_to_cart_order"]))

    dfs = DFS(PROC / "dfs", chunk_lines=max(1000, len(op) // 8))
    dfs.put("order_products", (f"{o}\t{p}\t{a}" for o, p, a in op.itertuples(index=False)))
    dfs.put("orders", (f"{o}\t{u}" for o, u in orders[["order_id", "user_id"]].itertuples(index=False)))

    joined, js = natural_join(dfs, "order_products", "orders", 0, 0)        # (order, product, pos, user)
    dfs.put("joined", joined)

    def count(on_start=None):
        return run(dfs.n_chunks("joined"), lambda i: dfs.read_chunk("joined", i),
                   mapper=lambda ln: [(ln.split("\t")[1], 1)],
                   combiner=lambda k, v: sum(v),
                   reducer=lambda k, v: [(int(k), sum(v))], on_map_start=on_start)

    out, cs = count()
    mr_counts = dict(out)
    pd_counts = op.product_id.value_counts().to_dict()
    pd_join_rows = len(op.merge(orders, on="order_id"))

    # failure: job ke beech me ek chunk server mar jata hai
    before = dfs.failovers
    out2, _ = count(on_start=lambda i: dfs.kill("cs0") if i == 2 else None)
    failovers = dfs.failovers - before
    new_copies = dfs.re_replicate()

    # baskets + directed graph (add-to-cart order)
    def red(oid, vs):
        seq = [p for _, p in sorted(vs)]
        yield ("basket", oid, tuple(sorted(set(seq))))
        for a, b in zip(seq, seq[1:]):
            yield ("edge", a, b)
    res, _ = run(dfs.n_chunks("joined"), lambda i: dfs.read_chunk("joined", i),
                 mapper=lambda ln: (lambda f: [(f[0], (int(f[2]), int(f[1])))])(ln.split("\t")), reducer=red)
    edges, n_b = Counter(), 0
    for r in res:
        if r[0] == "edge":
            edges[(r[1], r[2])] += 1
        else:
            n_b += 1
    stats = dict(orders=len(orders), rows=len(op), join_rows=len(joined), join_matches_pandas=len(joined) == pd_join_rows,
                 counts_match_pandas=mr_counts == pd_counts, baskets=n_b, join_comm_cost=js["comm_cost"],
                 count_map_output=cs["map_output"], count_comm_cost_with_combiner=cs["comm_cost"],
                 recovered_after_server_failure=dict(out2) == pd_counts, replica_failovers=failovers,
                 re_replicated_chunks=new_copies, time_s=round(time.perf_counter() - t0, 2))
    return stats, edges
