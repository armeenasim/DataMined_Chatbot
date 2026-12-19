"""Association rules + Bonferroni chance filter (Week 1 & 9)."""
from itertools import combinations
import numpy as np
from scipy.stats import binom


def make_rules(freq, n, min_conf=0.2, min_lift=1.0):
    """support(A->C)=count(AuC)/n ; confidence=count(AuC)/count(A) ;
    lift=conf/support(C) (>1 matlab positive association) ; interest=conf-support(C)."""
    rules = []
    for iset, c in freq.items():
        if len(iset) < 2:
            continue
        for r in range(1, len(iset)):
            for ant in combinations(iset, r):
                cons = tuple(x for x in iset if x not in ant)
                ca, cc = freq.get(ant), freq.get(cons)
                if not ca or not cc:
                    continue
                conf = c / ca
                lift = conf / (cc / n)
                if conf >= min_conf and lift >= min_lift:
                    rules.append(dict(antecedent=ant, consequent=cons, count=c, support=c / n,
                                      confidence=conf, lift=lift, interest=conf - cc / n,
                                      ant_count=ca, cons_count=cc))
    return rules


def expected_pairs_by_chance(item_counts, n, min_count):
    """Bonferroni's principle: agar baskets random hote (items independent, wohi frequencies),
    to kitne pairs min_count tak pohanch jate? Ye number actual frequent pairs se compare karo."""
    p = np.array(sorted(item_counts.values(), reverse=True), dtype=float) / n
    total = 0.0
    for a in range(len(p) - 1):
        total += binom.sf(min_count - 1, n, p[a] * p[a + 1:]).sum()
    return float(total)


def bonferroni_filter(rules, n, n_tests, alpha=0.05):
    """H0: A aur C independent. p = P(X >= observed) X~Binom(n, P(A)P(C)).
    Bonferroni: rule tabhi rakho jab p < alpha / n_tests (n_tests = kitni cheezein test ki gayin)."""
    keep, thr = [], alpha / max(n_tests, 1)
    for r in rules:
        p0 = (r["ant_count"] / n) * (r["cons_count"] / n)
        r["p_value"] = float(binom.sf(r["count"] - 1, n, p0))
        if r["p_value"] < thr:
            keep.append(r)
    return keep, thr
