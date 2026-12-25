"""Results store: SQLite (online lookup) + Parquet (tables). Backend reads from here."""
import json, sqlite3
import pandas as pd
from .config import ART

DB = ART / "results.db"


def save(users, tables):
    """users: list of dict(user_id, segment, history[list of names], recs[list of names])."""
    DB.unlink(missing_ok=True)
    con = sqlite3.connect(DB)
    con.execute("create table users(user_id integer primary key, segment integer, history text, recs text)")
    con.executemany("insert into users values(?,?,?,?)",
                    [(u["user_id"], u["segment"], json.dumps(u["history"]), json.dumps(u["recs"])) for u in users])
    for name, rows in tables.items():
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        for c in df.columns:
            if df[c].map(lambda x: isinstance(x, (list, dict))).any():
                df[c] = df[c].map(json.dumps)
        df.to_sql(name, con, index=False)
        try:
            df.to_parquet(ART / f"{name}.parquet", index=False)
        except ImportError:
            pass
    con.commit(); con.close()


def get_user(uid):
    if not DB.exists():
        return None
    con = sqlite3.connect(DB)
    row = con.execute("select user_id, segment, history, recs from users where user_id=?", (uid,)).fetchone()
    con.close()
    return row and dict(user_id=row[0], segment=row[1], history=json.loads(row[2]), recs=json.loads(row[3]))


def sample_users(n=8):
    if not DB.exists():
        return []
    con = sqlite3.connect(DB)
    ids = [r[0] for r in con.execute("select user_id from users order by user_id limit ?", (n,))]
    con.close()
    return ids
