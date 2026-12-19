from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
ART = ROOT / "artifacts"
MENUS = ROOT / "data" / "menus.json"
QUERIES = ROOT / "data" / "queries.csv"
for p in (RAW, PROC, RES, ART):
    p.mkdir(parents=True, exist_ok=True)
