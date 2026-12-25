"""Poora mining pipeline: data -> har algorithm -> comparisons -> artifacts + results/REPORT.md
Usage:  python run_all.py --raw data/raw --users 10000 --minsup 0.003"""
import argparse, json, math, pickle, time
from pathlib import Path
import numpy as np
from engine.config import RAW, RES, ART, MENUS, QUERIES
from engine import data_prep
from engine.apriori import apriori, measured
from engine.pcy import pcy, multistage, multihash
from engine.m1_job import run_m1
from engine.streams import evaluate_streams
from engine.bigcluster import bfr, cure, sse_of
from engine.extras import directed_pagerank, pagerank_report
from engine import store
from eval.briefs import write_briefs
from engine.son_spark import son_local, son_spark
from engine.rules import make_rules, expected_pairs_by_chance, bonferroni_filter
from engine.shingling import QueryMatcher
from engine.minhash_lsh import evaluate_lsh
from engine.clustering import elbow, pick_k, kmeans, silhouette, agglomerative, hier_labels, hier_suggest_k
from engine.recommenders import Space, Popularity, ItemItemCF, UserUserCF, ContentBased, evaluate
from engine.extras import Trending


def step(msg): print(f"\n=== {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="folder with Instacart CSVs (default data/raw)")
    ap.add_argument("--users", type=int, default=10000)
    ap.add_argument("--minsup", type=float, default=0.003)
    ap.add_argument("--spark", action="store_true", help="SON ko real PySpark par bhi chalao")
    ap.add_argument("--skip-prep", action="store_true")
    ap.add_argument("--eval-users", type=int, default=2000)
    a = ap.parse_args()
    R = {"config": vars(a)}

    step("1. Data prep")
    if not a.skip_prep:
        data_prep.prepare(a.users, raw=Path(a.raw) if a.raw else RAW)
    d = data_prep.load()
    B = d["baskets"]; n = len(B); mc = math.ceil(a.minsup * n)
    R["data"] = dict(baskets=n, users=len(d["user_hist"]), test_users=len(d["test"]), min_support=a.minsup, min_count=mc)
    pname = {int(r.product_id): r.product_name for r in d["products"].itertuples()}

    step("1b. M1: DFS + MapReduce join + failure recovery")
    R["m1"], cart_edges = run_m1(Path(a.raw) if a.raw else RAW, d)
    print(R["m1"])

    step("2. A-Priori vs PCY")
    (fa, sa), ta, ma = measured(apriori, B, mc)
    (fp, sp_), tp, mp = measured(pcy, B, mc, 3, 1_000_003)
    R["apriori_vs_pcy"] = dict(same_itemsets=fa == fp, n_frequent=len(fa),
        apriori=dict(time_s=round(ta, 2), peak_mem_mb=round(ma, 1), candidate_pairs=sa["candidates"].get(2), candidate_triples=sa["candidates"].get(3)),
        pcy=dict(time_s=round(tp, 2), peak_mem_mb=round(mp, 1), candidate_pairs=sp_["candidates"].get(2), candidate_triples=sp_["candidates"].get(3)))
    for label, fn in (("pcy_multistage", multistage), ("pcy_multihash", multihash)):
        (fx, sx), tx, mx = measured(fn, B, mc, 3)
        R["apriori_vs_pcy"][label] = dict(time_s=round(tx, 2), peak_mem_mb=round(mx, 1), same_itemsets=fx == fa,
            candidate_pairs=sx["candidates"].get(2), candidate_triples=sx["candidates"].get(3))
    try:   # reference library se check
        import pandas as pd
        from mlxtend.frequent_patterns import apriori as mlx
        from mlxtend.preprocessing import TransactionEncoder
        te = TransactionEncoder(); df = pd.DataFrame(te.fit(B).transform(B, sparse=False), columns=te.columns_)
        ref = mlx(df, min_support=mc / n, max_len=3, use_colnames=True)
        R["apriori_vs_pcy"]["matches_mlxtend"] = {tuple(sorted(s)) for s in ref.itemsets} == set(fa)
    except Exception as e:
        R["apriori_vs_pcy"]["matches_mlxtend"] = f"skipped ({type(e).__name__})"
    print(R["apriori_vs_pcy"])

    step("3. SON (MapReduce)")
    t0 = time.perf_counter(); fs, ss = son_local(B, a.minsup, 4); t_son = time.perf_counter() - t0
    R["son"] = dict(local_same_as_apriori=fs == fa, single_machine_apriori_s=round(ta, 2),
                    son_local_s=round(t_son, 2), **ss)
    if a.spark:
        t0 = time.perf_counter(); fsp, ssp = son_spark(B, a.minsup, 4)
        R["son"]["spark"] = dict(same_as_apriori=fsp == fa, time_s=round(time.perf_counter() - t0, 2), **ssp)
    print(R["son"])

    step("4. Rules + Bonferroni")
    rules = make_rules(fa, n, min_conf=0.2, min_lift=1.2)
    icnt = {k[0]: c for k, c in fa.items() if len(k) == 1}
    n_tests = sum(sa["candidates"].values())
    exp = expected_pairs_by_chance(icnt, n, mc)
    kept, thr = bonferroni_filter(rules, n, n_tests)
    R["rules"] = dict(frequent_pairs=sum(1 for k in fa if len(k) == 2), expected_pairs_by_chance=round(exp, 1),
        rules_before=len(rules), rules_after_bonferroni=len(kept), bonferroni_threshold=thr, n_tests=n_tests,
        top_rules=[dict(antecedent=[pname.get(i) for i in r["antecedent"]], consequent=[pname.get(i) for i in r["consequent"]],
                        support=round(r["support"], 4), confidence=round(r["confidence"], 3), lift=round(r["lift"], 2),
                        interest=round(r["interest"], 3)) for r in sorted(kept, key=lambda r: -r["lift"])[:15]])
    print({k: v for k, v in R["rules"].items() if k != "top_rules"})

    step("5. Query matching (shingling)")
    import csv
    menu = json.load(open(MENUS))["brands"]
    rows = list(csv.DictReader(open(QUERIES)))
    def mk(alias):
        docs = [(t, it["name"]) for b in menu.values() for it in b["items"] for t in ([it["name"]] + (it["aliases"] if alias else []))]
        return QueryMatcher(docs)
    q_names, q_all = mk(False), mk(True)
    acc = lambda f: round(sum(f(r["query"]) == r["label"] for r in rows) / len(rows), 3)
    R["query_matching"] = dict(queries=len(rows), exact_match_baseline=acc(q_all.exact),
        shingle_names_only=acc(lambda q: q_names.match(q, 1)[0][0]), shingle_with_aliases=acc(lambda q: q_all.match(q, 1)[0][0]))
    print(R["query_matching"])

    step("6. Recommenders + MinHash/LSH + clustering")
    sp = Space(d["user_hist"], d["products"], d["test"])
    sub = sp.sets[:min(len(sp.sets), 3000)]
    R["lsh"] = evaluate_lsh(sub, threshold=0.2)
    print(R["lsh"])
    dept = np.zeros((len(sp.users), int(sp.dept.max())))
    for i, s in enumerate(sp.sets):
        for it in s: dept[i, sp.dept[it] - 1] += 1
    X = dept / dept.sum(1, keepdims=True)
    rows_e = elbow(X); k = pick_k(rows_e)
    lab, C, sse = kmeans(X, k)
    idx, mg = agglomerative(X, 300)
    hk = hier_suggest_k(mg, len(idx))
    dnames = d["products"].drop_duplicates("department_id").set_index("department_id")["department"]
    segs = []
    for j in range(k):
        m = lab == j
        top = np.argsort(-X[m].mean(0))[:3]
        segs.append(dict(id=j, size=int(m.sum()), top_departments=[dnames.get(int(t) + 1, "?") for t in top],
                         avg_distinct_items=round(float(np.mean([len(sp.sets[i]) for i in np.where(m)[0]])), 1)))
    R["clustering"] = dict(elbow=rows_e, chosen_k=k, silhouette=round(silhouette(X, lab), 4),
                           hierarchical_suggested_k=hk, segments=segs)
    try:
        from sklearn.cluster import KMeans
        R["clustering"]["sklearn_sse_same_k"] = round(float(KMeans(k, n_init=5, random_state=0).fit(X).inertia_), 4)
        R["clustering"]["own_sse"] = round(sse, 4)
    except Exception:
        pass
    print(R["clustering"]["chosen_k"], R["clustering"]["silhouette"], hk)

    lim = max(k * 20, len(X) // 4)
    _, b_info = bfr(X, k, buffer=lim)
    _, c_info = cure(X, k)
    R["scale_clustering"] = dict(kmeans_sse=round(sse, 4), bfr=b_info, cure=c_info, memory_limit_points=lim)
    print(R["scale_clustering"])

    ii = ItemItemCF(sp); models = [Popularity(sp), ii, UserUserCF(sp), ContentBased(sp)]
    rec = []
    for ex in (False, True):
        for m in models:
            rec.append(evaluate(m, sp, exclude_seen=ex, max_users=a.eval_users))
    R["recommenders"] = rec
    for r in rec: print(r)

    step("7. Extras + artifacts")
    top_items = [int(i) for i in np.argsort(-sp.pop)[:3000]]
    tr = Trending(2000)
    for b in B[-5000:]: tr.push(b)
    R["streams"], _ = evaluate_streams(B, d["basket_user"])
    print(R["streams"])
    R["pagerank"], pr_scores = pagerank_report(cart_edges, pname)
    R["pagerank_top"] = [t["item"] for t in R["pagerank"]["top"]]
    print({k: v for k, v in R["pagerank"].items() if k != "top"})
    seg_of = {u: int(lab[i]) for i, u in enumerate(sp.users)}
    urows = []
    for u in sp.users[:3000]:
        i = sp.uidx[u]
        seen = np.zeros(len(sp.items), bool); seen[list(sp.sets[i])] = True
        s = ii.scores(i).astype(float)
        s += np.array([pr_scores.get(p, 0.0) for p in sp.items]) * 1e-3      # tie-break: M7 centrality
        s[seen] = -np.inf
        hist = [pname[p] for p, _ in d["user_hist"][u].most_common(5)]
        urows.append(dict(user_id=int(u), segment=seg_of[u], history=hist,
                          recs=[pname[sp.items[j]] for j in np.argsort(-s)[:5]]))
    store.save(urows, {"rules": R["rules"]["top_rules"], "segments": segs, "pagerank": R["pagerank"]["top"]})
    rules_by_item = {}
    for r in sorted(kept, key=lambda r: -r["lift"]):
        if len(r["antecedent"]) == 1 and len(r["consequent"]) == 1:
            rules_by_item.setdefault(r["antecedent"][0], []).append((r["consequent"][0], r["confidence"], r["lift"]))
    nb = {sp.items[i]: [(sp.items[j], s) for j, s in ii.neighbors(i, 5)] for i in top_items[:2000]}
    combos = [f"{' + '.join(pname[i] for i in r['antecedent'] + r['consequent'])} (lift {r['lift']:.1f})"
              for r in sorted(kept, key=lambda r: -r["lift"])[:5]]
    with open(ART / "artifacts.pkl", "wb") as f:
        pickle.dump(dict(product_names={p: nme for p, nme in pname.items() if p in set(sp.items)}, rules_by_item=rules_by_item,
                         neighbors=nb, segments=segs, trending=tr.top(10), combo_suggestions=combos,
                         top_rules=R["rules"]["top_rules"]), f)
    json.dump(R, open(RES / "results.json", "w"), indent=1, default=str)
    from eval.report import write_report
    write_report(R, RES / "REPORT.md")
    write_briefs(R, RES)
    print("\nDONE -> results/ (results.json, REPORT.md, REPORT.pdf, briefs/), artifacts/ (artifacts.pkl, results.db)")


if __name__ == "__main__":
    main()
