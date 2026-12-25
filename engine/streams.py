"""M5: orders ko stream ki tarah replay: reservoir sample, Bloom filter, sliding window.
NOTE: Instacart me timestamps nahi, isliye stream = orders ki file order."""
import hashlib, math, random
from collections import Counter
import numpy as np
from .extras import Trending


class Reservoir:
    """Vitter Algorithm R: keep n-th element with k/n probability."""
    def __init__(self, k, seed=0):
        self.k, self.n, self.sample, self.rng = k, 0, [], random.Random(seed)

    def push(self, x):
        self.n += 1
        if len(self.sample) < self.k:
            self.sample.append(x)
        else:
            j = self.rng.randrange(self.n)
            if j < self.k:
                self.sample[j] = x


class Bloom:
    def __init__(self, capacity, fpr=0.01):
        self.m = max(8, int(-capacity * math.log(fpr) / math.log(2) ** 2))
        self.k = max(1, round(self.m / max(capacity, 1) * math.log(2)))
        self.bits = np.zeros(self.m, dtype=bool)
        self.n = 0

    def _idx(self, key):
        d = hashlib.blake2b(str(key).encode(), digest_size=16).digest()
        a, b = int.from_bytes(d[:8], "big"), int.from_bytes(d[8:], "big") | 1
        return [(a + i * b) % self.m for i in range(self.k)]

    def add(self, key):
        self.bits[self._idx(key)] = True; self.n += 1

    def __contains__(self, key):
        return bool(self.bits[self._idx(key)].all())

    def theory_fpr(self):
        return (1 - math.exp(-self.k * self.n / self.m)) ** self.k


def evaluate_streams(baskets, basket_user, sample_size=2000, window=2000, seed=0):
    res = Reservoir(sample_size, seed); tr = Trending(window)
    full = Counter()
    pairs = set()
    for b, u in zip(baskets, basket_user):
        res.push(b); tr.push(b); full.update(b)
        pairs.update((u, i) for i in b)
    bloom = Bloom(len(pairs), 0.01)
    for p in pairs:
        bloom.add(p)
    rng = random.Random(seed)
    users, items = list(set(basket_user)), list(full)
    absent, tries = [], 0
    while len(absent) < 20_000 and tries < 100_000:
        tries += 1
        p = (rng.choice(users), rng.choice(items))
        if p not in pairs:
            absent.append(p)
    fp = sum(p in bloom for p in absent) / max(len(absent), 1)
    top = [i for i, _ in full.most_common(20)]
    samp = Counter(i for b in res.sample for i in b)
    err = np.mean([abs(samp[i] / len(res.sample) - full[i] / len(baskets)) / (full[i] / len(baskets)) for i in top])
    recount = Counter(i for b in baskets[-window:] for i in b)
    return dict(stream_orders=len(baskets), reservoir_size=len(res.sample), top20_mean_relative_error=round(float(err), 4),
                bloom_bits=bloom.m, bloom_hashes=bloom.k, bloom_false_negatives=sum(p not in bloom for p in list(pairs)[:5000]),
                bloom_fpr_measured=round(fp, 4), bloom_fpr_theory=round(bloom.theory_fpr(), 4),
                trending_matches_recount=all(recount[i] == c for i, c in tr.top(10))), bloom
