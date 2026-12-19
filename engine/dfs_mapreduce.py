"""M1: Simulated Distributed File System + MapReduce (Week 2-3).
Chunks me file todo, 3 replicas rakho, metadata table me track karo.
MapReduce: counting aur natural join with combiners and partitioners.
Chunk-server failure se recover hota hai (replica se padhta hai)."""
import math, hashlib, random
from collections import defaultdict


class ChunkServer:
    def __init__(self, name):
        self.name = name
        self.chunks = {}
        self.alive = True

    def store(self, chunk_id, data):
        self.chunks[chunk_id] = data

    def read(self, chunk_id):
        if not self.alive:
            raise IOError(f"ChunkServer {self.name} is down")
        return self.chunks[chunk_id]


class SimulatedDFS:
    """GFS-style: file -> fixed-size chunks -> 3 replicas on different servers.
    Metadata table = {chunk_id: [server_names]}."""

    def __init__(self, n_servers=6, replication=3, chunk_lines=5000, seed=42):
        self.servers = {f"cs_{i}": ChunkServer(f"cs_{i}") for i in range(n_servers)}
        self.replication = replication
        self.chunk_lines = chunk_lines
        self.rng = random.Random(seed)
        self.metadata = {}       # chunk_id -> [server_name, ...]
        self.file_chunks = {}    # filename -> [chunk_id, ...]

    def store_file(self, filename, rows):
        chunks = []
        for i in range(0, len(rows), self.chunk_lines):
            chunk_data = rows[i:i + self.chunk_lines]
            chunk_id = f"{filename}_chunk_{i // self.chunk_lines}"
            targets = self.rng.sample(list(self.servers.keys()), self.replication)
            for sname in targets:
                self.servers[sname].store(chunk_id, chunk_data)
            self.metadata[chunk_id] = targets
            chunks.append(chunk_id)
        self.file_chunks[filename] = chunks
        return chunks

    def read_chunk(self, chunk_id):
        for sname in self.metadata[chunk_id]:
            srv = self.servers[sname]
            if srv.alive:
                return srv.read(chunk_id)
        raise IOError(f"All replicas for {chunk_id} are down")

    def read_file(self, filename):
        rows = []
        for cid in self.file_chunks[filename]:
            rows.extend(self.read_chunk(cid))
        return rows

    def kill_server(self, name):
        self.servers[name].alive = False

    def revive_server(self, name):
        self.servers[name].alive = True

    def stats(self):
        return dict(
            n_servers=len(self.servers),
            replication=self.replication,
            total_chunks=len(self.metadata),
            files=list(self.file_chunks.keys()),
            chunks_per_file={f: len(cs) for f, cs in self.file_chunks.items()},
            alive_servers=sum(1 for s in self.servers.values() if s.alive),
        )


def _default_partitioner(key, n_reducers):
    return hash(key) % n_reducers


def mapreduce(dfs, filename, mapper, reducer, n_reducers=4,
              combiner=None, partitioner=None):
    """2-phase MapReduce: map (with optional combiner) -> shuffle+partition -> reduce.
    Communication cost = number of (key, value) pairs that cross the shuffle boundary."""
    if partitioner is None:
        partitioner = _default_partitioner

    comm_cost = 0
    shuffle = [[] for _ in range(n_reducers)]

    for chunk_id in dfs.file_chunks[filename]:
        chunk_data = dfs.read_chunk(chunk_id)
        mapped = list(mapper(chunk_data))

        if combiner:
            by_key = defaultdict(list)
            for k, v in mapped:
                by_key[k].append(v)
            mapped = [(k, v) for k, vs in by_key.items() for v in combiner(k, vs)]

        comm_cost += len(mapped)
        for k, v in mapped:
            p = partitioner(k, n_reducers)
            shuffle[p].append((k, v))

    results = {}
    for partition in shuffle:
        by_key = defaultdict(list)
        for k, v in partition:
            by_key[k].append(v)
        for k, vs in by_key.items():
            results[k] = reducer(k, vs)

    return results, comm_cost


def count_mapper(rows):
    for row in rows:
        for item in row:
            yield (item, 1)


def count_combiner(key, values):
    return [sum(values)]


def count_reducer(key, values):
    return sum(values)


def join_mapper_left(rows):
    """Natural join: left table rows are (join_key, 'L', rest)."""
    for row in rows:
        yield (row[0], ("L", row[1:]))


def join_mapper_right(rows):
    for row in rows:
        yield (row[0], ("R", row[1:]))


def join_reducer(key, values):
    lefts = [v for tag, v in values if tag == "L"]
    rights = [v for tag, v in values if tag == "R"]
    return [(key,) + l + r for l in lefts for r in rights]


def mapreduce_join(dfs, left_file, right_file, n_reducers=4):
    """Natural join via MapReduce: both tables mapped, shuffled by join key, joined in reduce."""
    comm_cost = 0
    shuffle = [[] for _ in range(n_reducers)]

    for chunk_id in dfs.file_chunks[left_file]:
        mapped = list(join_mapper_left(dfs.read_chunk(chunk_id)))
        comm_cost += len(mapped)
        for k, v in mapped:
            shuffle[hash(k) % n_reducers].append((k, v))

    for chunk_id in dfs.file_chunks[right_file]:
        mapped = list(join_mapper_right(dfs.read_chunk(chunk_id)))
        comm_cost += len(mapped)
        for k, v in mapped:
            shuffle[hash(k) % n_reducers].append((k, v))

    results = []
    for partition in shuffle:
        by_key = defaultdict(list)
        for k, v in partition:
            by_key[k].append(v)
        for k, vs in by_key.items():
            joined = join_reducer(k, vs)
            results.extend(joined)

    return results, comm_cost


def demo_dfs_mapreduce(baskets):
    """Run the full M1 demo: store baskets, count items via MapReduce, test failure recovery."""
    dfs = SimulatedDFS(n_servers=6, replication=3, chunk_lines=2000)
    dfs.store_file("baskets", baskets)

    item_rows = [(item,) for b in baskets for item in b]
    dfs.store_file("items", item_rows)
    counts_mr, cost_count = mapreduce(
        dfs, "items", count_mapper, count_reducer,
        combiner=count_combiner, n_reducers=4,
    )

    counts_exact = defaultdict(int)
    for b in baskets:
        for item in b:
            counts_exact[item] += 1
    match_exact = dict(counts_mr) == dict(counts_exact)

    order_rows = [(i, b) for i, b in enumerate(baskets)]
    dfs.store_file("orders", order_rows)
    product_rows = []
    for i, b in enumerate(baskets):
        for item in b:
            product_rows.append((i, (item,)))
    dfs.store_file("order_products", product_rows)
    joined, cost_join = mapreduce_join(dfs, "orders", "order_products", n_reducers=4)

    first_server = list(dfs.servers.keys())[0]
    dfs.kill_server(first_server)
    try:
        recovered_counts, _ = mapreduce(
            dfs, "items", count_mapper, count_reducer,
            combiner=count_combiner, n_reducers=4,
        )
        recovery_ok = dict(recovered_counts) == dict(counts_exact)
    except IOError:
        recovery_ok = False
    dfs.revive_server(first_server)

    return dict(
        dfs_stats=dfs.stats(),
        count_match_pandas=match_exact,
        comm_cost_count=cost_count,
        join_rows=len(joined),
        comm_cost_join=cost_join,
        killed_server=first_server,
        recovery_after_failure=recovery_ok,
    )
