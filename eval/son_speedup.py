"""SON speed-up (proposal O3): same data, Spark 1 core vs 4 cores.  python -m eval.son_speedup --minsup 0.003
Pehle run_all.py chalayein (data.pkl banta hai). Bade --users par speed-up zyada nazar aata hai."""
import argparse, json, time
from engine import data_prep
from engine.config import RES
from engine.son_spark import son_spark

ap = argparse.ArgumentParser(); ap.add_argument("--minsup", type=float, default=0.003); a = ap.parse_args()
B = data_prep.load()["baskets"]
out, ref = {}, None
son_spark(B[:500], a.minsup, 2)          # JVM warm-up, warna pehla run na-insaafi se slow
for cores in (1, 2, 4):
    t0 = time.perf_counter(); res, st = son_spark(B, a.minsup, cores); dt = time.perf_counter() - t0
    ref = ref or res
    out[cores] = dict(time_s=round(dt, 2), same_itemsets=res == ref, **st)
    print(cores, out[cores])
print("speed-up 4 vs 1:", round(out[1]["time_s"] / out[4]["time_s"], 2))
json.dump(out, open(RES / "son_speedup.json", "w"), indent=1)
