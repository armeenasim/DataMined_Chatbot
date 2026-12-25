"""results dict -> Markdown report (Section 7 ke har metric ke saath)."""


def table(rows, cols=None):
    if not rows: return "_no data_\n"
    cols = cols or list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows: out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def write_report(R, path):
    L = ["# Evaluation Report\n", f"Data: {R['data']}\n"]
    ap = R["apriori_vs_pcy"]
    L += ["## 1. A-Priori vs PCY\n", f"Same itemsets: **{ap['same_itemsets']}**; mlxtend match: {ap.get('matches_mlxtend')}\n",
          table([dict(algo="A-Priori", **ap["apriori"]), dict(algo="PCY", **ap["pcy"]),
                 dict(algo="Multistage", **ap["pcy_multistage"]), dict(algo="Multihash", **ap["pcy_multihash"])])]
    L += ["## 2. SON (MapReduce)\n", table([R["son"]])]
    r = R["rules"]
    L += ["## 3. Association rules + Bonferroni\n",
          f"Frequent pairs found: {r['frequent_pairs']} vs expected by chance: {r['expected_pairs_by_chance']}. "
          f"Rules before filter: {r['rules_before']}, after: {r['rules_after_bonferroni']} (threshold {r['bonferroni_threshold']:.2e}, tests={r['n_tests']}).\n",
          table(r["top_rules"])]
    L += ["## 4. Query matching\n", table([R["query_matching"]])]
    L += ["## 5. MinHash + LSH\n", f"Users {R['lsh']['users']}, true similar pairs {R['lsh']['true_pairs']} (Jaccard >= {R['lsh']['jaccard_threshold']}), exact time {R['lsh']['exact_time_s']}s\n", table(R["lsh"]["configs"])]
    c = R["clustering"]
    L += ["## 6. Customer segments\n", f"k-means chosen k={c['chosen_k']}, silhouette={c['silhouette']}, hierarchical suggested k={c['hierarchical_suggested_k']}\n",
          table(c["elbow"]), table(c["segments"])]
    L += ["## 7. Recommenders (held-out order)\n", table(R["recommenders"])]
    pr = R["pagerank"]
    L += ["## 8. PageRank (directed add-to-cart graph)\n", table([{k: v for k, v in pr.items() if k != "top"}]), table(pr["top"])]
    L += ["## 9. M1: DFS + MapReduce\n", table([R["m1"]])]
    L += ["## 10. Streams\n", table([R["streams"]])]
    s = R["scale_clustering"]
    L += ["## 11. BFR / CURE vs k-means\n", table([dict(method="k-means", sse=s["kmeans_sse"]),
          dict(method="BFR", **s["bfr"]), dict(method="CURE", **s["cure"])],
          ["method", "sse", "max_points_in_memory", "representatives"])]
    open(path, "w").write("\n".join(L))
