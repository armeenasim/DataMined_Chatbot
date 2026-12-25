# How to Run the Project (Windows)

## 0. One-time installation
1. Python 3.11 or 3.12 (tick "Add to PATH" during installation).
2. VS Code (optional). Java 17 for PySpark (only for SON/Spark step).
3. Open terminal in project folder:
```
python -m venv .venv
.venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## 1. First check with demo data (FAKE data, don't use in report)
```
python -m engine.gen_demo_data --out data/raw_demo
python run_all.py --raw data/raw_demo --users 3000 --minsup 0.005
uvicorn api.main:app --port 8000
```
Browser: http://localhost:8000   (Ctrl+C to stop)

## 2. Real Instacart data
1. https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis : login, accept rules, Download All.
2. Place zip(s) in `data/raw/`, then run `python scripts/download_data.py` (this unzips the files).
   `data/raw/` should have 6 CSVs: orders, order_products__prior, order_products__train, products, aisles, departments.
3. First small run:  `python run_all.py --users 2000 --minsup 0.005`
4. Then larger run:  `python run_all.py --users 10000 --minsup 0.003`
   If memory error occurs, reduce `--users`.
5. `python -m eval.chat_eval` (30 questions), then `uvicorn api.main:app --port 8000`.
Restart uvicorn after changing results.

## 3. Additional checks
| Command | What it does |
|---|---|
| `python -m tests.test_core` | Algorithm correctness |
| `python run_all.py --users 10000 --minsup 0.003 --skip-prep --spark` | SON on PySpark |
| `python -m eval.son_speedup` | SON 1 vs 4 cores |
| `python -m eval.groceries_check groceries.csv` | Lab Groceries dataset check |
| `streamlit run app/streamlit_app.py` | Proposal Streamlit UI |

## 4. Where to find output
`results/REPORT.pdf`, `results/REPORT.md`, `results/briefs/`, `results/results.json`, `artifacts/results.db`

## Common issues
- `python` not found: try `py`.
- Port busy: use `--port 8001`.
- Spark error: install Java 17, or run without `--spark`. On Windows if Spark has issues with Python workers, use WSL.
- LLM (optional): `set ANTHROPIC_API_KEY=...` improves response language. Everything works without the key too.

## Team must complete (before submission)
- `data/menus.json` with real items, prices, deals for all four brands.
- `data/queries.csv` with 100 manually written queries (currently auto-generated). Don't run `engine.build_queries` again or it will overwrite.
