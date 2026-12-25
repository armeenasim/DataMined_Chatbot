"""Shingling + Jaccard query matcher (Week 5).
Break text into character k-shingles (k=3) set, Jaccard = |A n B| / |A u B|.
Even with typos or Roman Urdu spelling variations, many shingles remain the same."""
import re
from collections import defaultdict


def normalize(s):
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    s = re.sub(r"(.)\1+", r"\1", s)                 # repeated letters collapse: "burgerr"->"burger", "zinnger"
    return re.sub(r"\s+", " ", s).strip()


def skeleton(s):
    """Remove vowels: in Roman Urdu vowels change frequently (burger/bargar/burgar)."""
    return re.sub(r"[aeiou]", "", normalize(s))


def shingles(s, k=3):
    s = f" {s} "
    return {s[i:i + k] for i in range(max(1, len(s) - k + 1))}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class QueryMatcher:
    """docs: list of (text, payload). Inverted index (shingle -> docs) so only relevant docs are scored."""

    def __init__(self, docs, k=3, w_raw=0.7):
        self.docs, self.k, self.w = docs, k, w_raw
        self.raw = [shingles(normalize(t), k) for t, _ in docs]
        self.skl = [shingles(skeleton(t), 2) for t, _ in docs]
        self.inv = defaultdict(set)
        for i, sh in enumerate(self.raw):
            for x in sh:
                self.inv[x].add(i)
        self.norm = [normalize(t) for t, _ in docs]

    def match(self, q, top=3):
        qr, qs = shingles(normalize(q), self.k), shingles(skeleton(q), 2)
        cand = set()
        for x in qr:
            cand |= self.inv.get(x, set())
        if not cand:
            cand = range(len(self.docs))
        scored = [(self.w * jaccard(qr, self.raw[i]) + (1 - self.w) * jaccard(qs, self.skl[i]), i) for i in cand]
        scored.sort(reverse=True)
        return [(self.docs[i][1], round(s, 3), self.docs[i][0]) for s, i in scored[:top]]

    def exact(self, q):
        nq = normalize(q)
        for i, t in enumerate(self.norm):
            if t == nq:
                return self.docs[i][1]
        return None
