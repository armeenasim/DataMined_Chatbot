"""M1 (a): Simulated distributed file system: chunks, 3 replicas, metadata table, failure + re-replication.
Each "chunk server" is a folder on disk. Master only has metadata (which chunk is where)."""
import json, random, shutil
from pathlib import Path


class DFS:
    def __init__(self, root, n_servers=5, replicas=3, chunk_lines=50_000, seed=0):
        self.root = Path(root)
        shutil.rmtree(self.root, ignore_errors=True)
        self.servers = [f"cs{i}" for i in range(n_servers)]
        for s in self.servers:
            (self.root / s).mkdir(parents=True)
        self.alive, self.replicas, self.chunk_lines = set(self.servers), replicas, chunk_lines
        self.rng = random.Random(seed)
        self.meta = {}          # file -> [{"chunk": id, "servers": [...]}]
        self.failovers = 0

    def put(self, name, lines):
        chunks, buf = [], []
        def flush():
            cid = f"{name}.{len(chunks):05d}"
            where = self.rng.sample(sorted(self.alive), self.replicas)
            for s in where:
                (self.root / s / cid).write_text("\n".join(buf))
            chunks.append({"chunk": cid, "servers": where})
        for ln in lines:
            buf.append(ln)
            if len(buf) == self.chunk_lines:
                flush(); buf = []
        if buf:
            flush()
        self.meta[name] = chunks
        self._save()

    def read_chunk(self, name, i):
        c = self.meta[name][i]
        for s in c["servers"]:
            p = self.root / s / c["chunk"]
            if s in self.alive and p.exists():
                return p.read_text().split("\n")
            self.failovers += 1                      # try next replica
        raise IOError(f"all replicas missing: {c['chunk']}")

    def n_chunks(self, name):
        return len(self.meta[name])

    def kill(self, server):
        self.alive.discard(server)
        shutil.rmtree(self.root / server, ignore_errors=True)

    def re_replicate(self):
        """Master: for chunks with low replicas, create new copy from live replica."""
        made = 0
        for chunks in self.meta.values():
            for c in chunks:
                live = [s for s in c["servers"] if s in self.alive]
                spare = sorted(self.alive - set(live))
                while live and len(live) < self.replicas and spare:
                    new = spare.pop(self.rng.randrange(len(spare)))
                    shutil.copy(self.root / live[0] / c["chunk"], self.root / new / c["chunk"])
                    live.append(new); made += 1
                c["servers"] = live
        self._save()
        return made

    def _save(self):
        (self.root / "metadata.json").write_text(json.dumps(self.meta, indent=1))
