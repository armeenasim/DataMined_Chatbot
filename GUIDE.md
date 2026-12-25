# Understanding Guide: what, why, how

## Pipeline at a glance
Instacart CSV -> baskets (each order = set of items) -> mining engine (offline) -> artifacts.pkl + results.json -> chat assistant + dashboard.

| Step | File | What it does | How to verify |
|---|---|---|---|
| 0 M1 | engine/dfs.py, mapreduce.py, m1_job.py | chunks, 3 replicas, MapReduce join | Same as Pandas; works after server kill |
| 0b M5/M6 | engine/streams.py, bigcluster.py | reservoir, Bloom, BFR, CURE | report sections 10-11 |
| 1 Data | engine/data_prep.py | sample users, prior=history, train order=test | run print: users/baskets |
| 2 A-Priori | engine/apriori.py | frequent itemsets level by level | Same as brute force + mlxtend |
| 3 PCY | engine/pcy.py | pass-1: hash pairs to buckets, pass-2: count only frequent bucket pairs | Same itemsets as A-Priori; fewer candidate pairs |
| 4 SON | engine/son_spark.py | local A-Priori per partition -> candidates -> exact global count | Same as A-Priori; comm_pairs |
| 5 Rules | engine/rules.py | support/confidence/lift/interest | tests/test_core.py |
| 6 Bonferroni | engine/rules.py | How many rules in random data? p-value < alpha/n_tests | report: found vs expected |
| 7 Shingling | engine/shingling.py | 3-char shingles + Jaccard, vowel-skeleton | Top-1 vs exact match |
| 8 MinHash+LSH | engine/minhash_lsh.py | signatures + banding | recall, FP/FN per (b,r) |
| 9 Clustering | engine/clustering.py | k-means (elbow, silhouette), hierarchical on sample | sklearn SSE compare |
| 10 Recommenders | engine/recommenders.py | popularity, item-item, user-user(LSH), content | Precision@10, hit rate@10 |
| 11 Assistant | engine/service.py | intent -> menu/mined results -> answer (+LLM phrasing) | eval/chat_eval.py |

## Each concept in 2 lines
- **Support** = % of orders containing itemset; **confidence** = when A occurs, how often C occurs; **lift** = confidence / support(C) (>1 means truly related); **interest** = confidence - support(C).
- **A-Priori**: every subset of a frequent itemset is frequent -> prune useless candidates early.
- **PCY**: use pass-1's free memory to store pair-hash counts; pairs from infrequent buckets aren't counted in pass-2.
- **SON**: divide data into chunks; if globally frequent, it must be locally frequent in some chunk -> 2 MapReduce passes, no false negatives.
- **Bonferroni**: with many rule tests, some will pass by chance. Check expected-by-chance count and use threshold alpha/n_tests.
- **MinHash**: P(signature entries equal) = Jaccard. **LSH**: split signature into bands, match in any band = candidate. S-curve: 1-(1-s^r)^b.
- **k-means**: assign -> update mean. **Elbow**: SSE bend. **Silhouette**: (b-a)/max(a,b).
- **Item-item CF**: items often bought together (cosine). **User-user CF**: similar users (LSH for candidates) items.

## Tuning (what to change where)
- `--minsup` lower = more itemsets (slower). Start with 0.002-0.005 on Instacart.
- LSH: more bands b / fewer rows r = higher recall, more false positives. Threshold ~ (1/b)^(1/r).
- Recommender eval in two modes: `exclude_seen=False` (reorder counts) and `True` (only new items = discovery). Report both, explain difference in viva.

## Honest limitations (write in report)
- Instacart is grocery, not fast-food; assistant's mined answers are on grocery items, menu answers are from menus.json.
- Python-only A-Priori/PCY is fine for 10k users, slow on full 3M orders: use SON/Spark or larger sample.
- PCY in pure Python can be slower than A-Priori (numpy overhead); its benefit shows in candidate-pair table/memory, and on large data.
- LSH speedup doesn't show on small samples (exact sparse matmul is also fast); increase n or compare to O(n^2) loop.
- Content-based only uses aisle/department, so it will be weaker (this is normal).

## 7-week plan (as per proposal)
W1-2 data+SON+matcher | W1-3 A-Priori/PCY/rules | W2-5 recommenders | W3-4 LSH+clustering | W5-6 integration+dashboard | W6-7 report+demo.

## Viva questions
1. When is PCY better than A-Priori? (pass-1 has free memory and pair-count table is large) 2. Why no false negatives in SON? (monotonicity + local threshold s*p) 3. Lift vs confidence? 4. Effect of changing b and r in LSH? 5. Why Bonferroni? 6. If silhouette is negative? 7. What to recommend to cold-start user? (popularity/content) 8. Why Instacart proxy, limitation?
