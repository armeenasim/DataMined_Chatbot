"""30 menu + recommendation questions; auto-checks each answer against mined/menu data."""
import json
from engine.service import Assistant
from engine.config import RES


def build_cases(a):
    cases = []
    its = [(b, it) for b, v in a.menu.items() for it in v["items"]]
    for b, it in its[::3][:10]:                                   # 10 price questions (typo + Roman Urdu)
        q = f"{it['aliases'][0]} price what is {b}"
        cases.append((q, lambda r, it=it: str(it["price"]) in r["raw"]))
    for b, it in its[1::3][:8]:                                   # 8 cart questions
        q = f"2 {it['aliases'][0]} {b} add"
        cases.append((q, lambda r, it=it: f"Rs {it['price'] * 2}" in r["raw"]))
    for b in list(a.menu)[:4]:                                    # 4 deal questions
        cases.append((f"{b} deal show", lambda r, b=b: a.menu[b]["deals"][0]["name"] in r["raw"]))
    for b in list(a.menu)[:3]:                                    # 3 menu questions
        cases.append((f"{b} menu show", lambda r, b=b: a.menu[b]["items"][0]["name"] in r["raw"]))
    if a.art:                                                     # 5 recommendation questions (mined data)
        for pid in list(a.art["rules_by_item"])[:5]:
            nm = a.art["product_names"][pid]
            cands = {c for c, _, _ in a.art["rules_by_item"][pid][:4]}
            cases.append((f"what goes with {nm}", lambda r, c=cands, a=a: any(a.art["product_names"][x] in r["raw"] for x in c)))
    return cases[:30]


def run():
    a = Assistant(); ok = 0; rows = []
    for i, (q, check) in enumerate(build_cases(a)):
        r = a.chat(f"s{i}", q); good = bool(check(r)); ok += good
        rows.append(dict(q=q, intent=r["intent"], correct=good, answer=r["raw"][:90]))
    res = dict(total=len(rows), correct=ok, accuracy=round(ok / len(rows), 3), rows=rows)
    json.dump(res, open(RES / "chat_eval.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    r = run(); print(r["correct"], "/", r["total"])
    for x in r["rows"]:
        if not x["correct"]: print("FAIL:", x)
