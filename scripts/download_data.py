"""Instacart data download (Kaggle API). Pehle: pip install kaggle, Kaggle Settings -> API token banao,
aur competition rules website par accept karo. Manual download bhi theek hai: CSVs data/raw/ me rakho."""
import subprocess, sys, zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
NEED = ["orders", "order_products__prior", "order_products__train", "products", "aisles", "departments"]


def unzip_all():
    while True:
        zs = list(RAW.glob("*.zip"))
        if not zs:
            return
        for z in zs:
            with zipfile.ZipFile(z) as f:
                for m in f.namelist():
                    if m.endswith((".csv", ".zip")) and not m.startswith("__MACOSX"):
                        (RAW / Path(m).name).write_bytes(f.read(m))
            z.unlink()


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    if not any(RAW.glob("*.zip")) and not (RAW / "orders.csv").exists():
        subprocess.run(["kaggle", "competitions", "download", "-c", "instacart-market-basket-analysis", "-p", str(RAW)], check=True)
    unzip_all()
    missing = [n for n in NEED if not (RAW / f"{n}.csv").exists()]
    sys.exit(f"Missing: {missing}" if missing else print("Data tayyar:", RAW))
