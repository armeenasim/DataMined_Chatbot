"""Step 1: Instacart CSVs -> sample -> baskets (pickle).

Split (proposal Sect 7)ion: har user ka 'prior' history = mining/training data,
uska 'train' order = held-out test (Instacart ka apna split).
"""
import pickle, argparse
from collections import Counter
import numpy as np, pandas as pd
from .config import RAW, PROC


def _read_op(path, keep):
    parts = []
    for ch in pd.read_csv(path, usecols=["order_id", "product_id"], chunksize=2_000_000):
        parts.append(ch[ch.order_id.isin(keep)])
    return pd.concat(parts)


def prepare(n_users=10000, seed=42, raw=RAW, out=PROC):
    orders = pd.read_csv(raw / "orders.csv",
                         usecols=["order_id", "user_id", "eval_set", "order_number"])
    train_users = orders.loc[orders.eval_set == "train", "user_id"].unique()
    rng = np.random.default_rng(seed)
    users = rng.choice(train_users, size=min(n_users, len(train_users)), replace=False)
    orders = orders[orders.user_id.isin(users) & orders.eval_set.isin(["prior", "train"])]
    keep = set(orders.order_id)
    prior = _read_op(raw / "order_products__prior.csv", keep)
    train = _read_op(raw / "order_products__train.csv", keep)

    omap = orders.set_index("order_id")["user_id"]
    g = prior.groupby("order_id")["product_id"].apply(lambda s: tuple(sorted(set(int(x) for x in s))))
    baskets, b_user = [], []
    for oid, items in g.items():
        baskets.append(items)
        b_user.append(int(omap.at[oid]))
    user_hist = {}
    for items, u in zip(baskets, b_user):
        user_hist.setdefault(u, Counter()).update(items)
    user_norders = Counter(b_user)
    test = {}
    for oid, s in train.groupby("order_id")["product_id"]:
        test[int(omap.at[oid])] = frozenset(int(x) for x in s)
    test = {u: t for u, t in test.items() if u in user_hist}

    prods = pd.read_csv(raw / "products.csv")
    aisles = pd.read_csv(raw / "aisles.csv")
    deps = pd.read_csv(raw / "departments.csv")
    prods = prods.merge(aisles, on="aisle_id").merge(deps, on="department_id")
    data = dict(baskets=baskets, basket_user=b_user, user_hist=user_hist,
                user_norders=dict(user_norders), test=test, products=prods)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "data.pkl", "wb") as f:
        pickle.dump(data, f)
    print(f"users={len(user_hist)} baskets={len(baskets)} test_users={len(test)} "
          f"items={len(set(i for b in baskets for i in b))}")
    return data


def load(path=PROC / "data.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=10000)
    ap.add_argument("--raw", default=str(RAW))
    a = ap.parse_args()
    prepare(a.users, raw=Path(a.raw))
