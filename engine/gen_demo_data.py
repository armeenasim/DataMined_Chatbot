"""ONLY FOR SMOKE TEST: small Instacart-format fake dataset so the pipeline can run without Kaggle data.
Real mining/results must always be done on real Instacart data (proposal: no synthetic data)."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

AISLE_NOUNS = {
 "fresh fruits": ["Banana","Apple","Orange","Mango","Grapes"],
 "fresh vegetables": ["Onion","Tomato","Potato","Spinach","Carrot"],
 "milk": ["Whole Milk","Skim Milk","Oat Milk","Almond Milk","Soy Milk"],
 "yogurt": ["Plain Yogurt","Greek Yogurt","Fruit Yogurt","Raita","Lassi"],
 "bread": ["White Bread","Brown Bread","Naan","Paratha","Bun"],
 "eggs": ["Eggs Dozen","Eggs Half","Brown Eggs","Quail Eggs","Egg Whites"],
 "chips snacks": ["Salted Chips","Masala Chips","Nachos","Popcorn","Pretzels"],
 "cold drinks": ["Cola","Lemon Soda","Orange Soda","Energy Drink","Iced Tea"],
 "juice": ["Apple Juice","Mango Juice","Orange Juice","Guava Juice","Mixed Juice"],
 "tea coffee": ["Black Tea","Green Tea","Instant Coffee","Chai Mix","Cocoa"],
 "rice grains": ["Basmati Rice","Brown Rice","Oats","Lentils","Flour"],
 "spices": ["Salt","Red Chilli","Turmeric","Garam Masala","Black Pepper"],
 "frozen meals": ["Frozen Pizza","Frozen Nuggets","Frozen Fries","Frozen Samosa","Frozen Kebab"],
 "chicken": ["Chicken Breast","Chicken Legs","Chicken Mince","Chicken Wings","Chicken Boneless"],
 "beef mutton": ["Beef Mince","Beef Steak","Mutton Chops","Mutton Mince","Beef Cubes"],
 "cleaning": ["Dish Soap","Detergent","Floor Cleaner","Bleach","Sponge"],
 "personal care": ["Shampoo","Soap","Toothpaste","Face Wash","Lotion"],
 "baby": ["Diapers","Baby Wipes","Baby Milk","Baby Cereal","Baby Powder"],
 "sweets": ["Chocolate Bar","Biscuits","Cookies","Candy","Ice Cream"],
 "sauces": ["Ketchup","Mayo","Chilli Sauce","Mustard","Soy Sauce"]}
DEPT = {"produce":["fresh fruits","fresh vegetables"],"dairy eggs":["milk","yogurt","eggs"],
 "bakery":["bread"],"snacks":["chips snacks","sweets"],"beverages":["cold drinks","juice","tea coffee"],
 "pantry":["rice grains","spices","sauces"],"frozen":["frozen meals"],"meat":["chicken","beef mutton"],
 "household":["cleaning"],"personal care":["personal care"],"babies":["baby"]}
ADJ = ["Organic","Fresh","Classic","Premium"]


def make(out: Path, n_users=3000, seed=0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    a2d = {a: d for d, al in DEPT.items() for a in al}
    dnames = list(DEPT)
    aisles = list(AISLE_NOUNS)
    rows, pid = [], 1
    for ai, a in enumerate(aisles, 1):
        for adj in ADJ:
            for n in AISLE_NOUNS[a]:
                rows.append((pid, f"{adj} {n}", ai, dnames.index(a2d[a]) + 1)); pid += 1
    prods = pd.DataFrame(rows, columns=["product_id", "product_name", "aisle_id", "department_id"])
    pd.DataFrame({"aisle_id": range(1, len(aisles) + 1), "aisle": aisles}).to_csv(out / "aisles.csv", index=False)
    pd.DataFrame({"department_id": range(1, len(dnames) + 1), "department": dnames}).to_csv(out / "departments.csv", index=False)
    prods.to_csv(out / "products.csv", index=False)
    P = len(prods)
    pop = 1 / np.arange(1, P + 1) ** 0.8; rng.shuffle(pop)
    bundles = [rng.choice(P, 3, replace=False) + 1 for _ in range(25)]
    personas = [rng.choice(len(dnames), 2, replace=False) for _ in range(5)]
    dep_of = prods.department_id.values - 1
    orders, op_prior, op_train, oid = [], [], [], 1
    for u in range(1, n_users + 1):
        per = personas[u % 5]
        w = pop * np.where(np.isin(dep_of, per), 6.0, 1.0); w /= w.sum()
        fav = rng.choice(len(bundles), 3, replace=False)
        n_ord = int(rng.integers(5, 16))
        for k in range(1, n_ord + 1):
            items = set(int(x) for x in rng.choice(P, int(rng.integers(4, 14)), p=w) + 1)
            if rng.random() < 0.5: items |= set(int(x) for x in bundles[rng.choice(fav)])
            last = k == n_ord
            orders.append((oid, u, "train" if last else "prior", k, 0, 12, 7))
            (op_train if last else op_prior).extend((oid, i, pos, 0) for pos, i in enumerate(rng.permutation(sorted(items)).tolist(), 1))
            oid += 1
    pd.DataFrame(orders, columns=["order_id","user_id","eval_set","order_number","order_dow","order_hour_of_day","days_since_prior_order"]).to_csv(out / "orders.csv", index=False)
    cols = ["order_id","product_id","add_to_cart_order","reordered"]
    pd.DataFrame(op_prior, columns=cols).to_csv(out / "order_products__prior.csv", index=False)
    pd.DataFrame(op_train, columns=cols).to_csv(out / "order_products__train.csv", index=False)
    print("demo data ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/raw_demo"); ap.add_argument("--users", type=int, default=3000)
    a = ap.parse_args(); make(Path(a.out), a.users)
