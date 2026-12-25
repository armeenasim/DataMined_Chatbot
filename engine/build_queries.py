"""Creates data/queries.csv: 100 misspelled / Roman Urdu queries + correct label.
NOTE: This is an AUTO-GENERATED starter set (typo rules + menu aliases). According to the proposal, the team should
add/replace with manually written real queries (data/queries.csv: query,label)."""
import csv, json, random
from .config import MENUS, QUERIES

VOW = "aeiou"


def typo(s, rng):
    s = list(s.lower()); i = rng.randrange(1, max(2, len(s) - 1))
    op = rng.choice(["swap", "drop", "dup", "vowel"])
    if op == "swap" and i + 1 < len(s): s[i], s[i + 1] = s[i + 1], s[i]
    elif op == "drop": del s[i]
    elif op == "dup": s.insert(i, s[i])
    else:
        for j in range(len(s)):
            if s[j] in VOW: s[j] = rng.choice(VOW); break
    return "".join(s)


def build(n=100, seed=7):
    rng = random.Random(seed)
    menu = json.load(open(MENUS))["brands"]
    items = [(it["name"], it["aliases"]) for b in menu.values() for it in b["items"]]
    rows = []
    while len(rows) < n:
        name, aliases = rng.choice(items)
        base = rng.choice([name] + aliases)
        q = typo(base, rng) if rng.random() < 0.8 else base.upper()
        if q.lower() != name.lower():
            rows.append((q, name))
    with open(QUERIES, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["query", "label"]); w.writerows(rows)
    print("queries ->", QUERIES, len(rows))


if __name__ == "__main__":
    build()
