"""Lab Groceries dataset par correctness check. Usage: python -m eval.groceries_check path/to/groceries.csv
Format: har line ek transaction, items comma se alag."""
import csv, sys, math
import pandas as pd
from mlxtend.frequent_patterns import apriori as mlx
from mlxtend.preprocessing import TransactionEncoder
from engine.apriori import apriori
from engine.pcy import pcy, multistage, multihash
from engine.son_spark import son_local

rows = [sorted({x.strip() for x in r if x.strip()}) for r in csv.reader(open(sys.argv[1]))]
rows = [r for r in rows if r]
ids = {v: i for i, v in enumerate(sorted({x for r in rows for x in r}))}
B = [tuple(sorted(ids[x] for x in r)) for r in rows]
sup = 0.01; mc = math.ceil(sup * len(B))
te = TransactionEncoder(); df = pd.DataFrame(te.fit(B).transform(B), columns=te.columns_)
ref = {tuple(sorted(s)) for s in mlx(df, min_support=mc / len(B), max_len=3, use_colnames=True).itemsets}
print("transactions:", len(B), "reference itemsets:", len(ref))
for name, f in [("apriori", apriori), ("pcy", pcy), ("multistage", multistage), ("multihash", multihash)]:
    print(name, set(f(B, mc)[0]) == ref)
print("son", set(son_local(B, sup)[0]) == ref)
