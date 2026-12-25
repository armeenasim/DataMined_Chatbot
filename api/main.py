"""FastAPI backend + 3D frontend. Run: uvicorn api.main:app --port 8000 -> http://localhost:8000"""
import json
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from engine.config import ROOT, RES
from engine.service import Assistant
from engine import store

app = FastAPI(title="Smart Ordering Assistant")
bot = Assistant()
WEB = ROOT / "web"


class Msg(BaseModel):
    session: str = "default"
    text: str = Field(max_length=300)


class CartChange(BaseModel):
    session: str = "default"
    brand: str
    name: str
    delta: int = Field(ge=-20, le=20)


@app.post("/chat")
def chat(m: Msg):
    return bot.chat(m.session, m.text)


@app.post("/cart")
def cart(c: CartChange):
    return bot.change(c.session, c.brand, c.name, c.delta)


@app.get("/menu")
def menu():
    return bot.menu


@app.get("/dashboard")
def dashboard():
    f = RES / "results.json"
    if not f.exists():
        return {}
    R = json.load(open(f))
    R.pop("config", None)
    R["sample_users"] = store.sample_users(5)
    return R


@app.get("/match")
def match(q: str, top: int = 3):
    return [dict(brand=k[0], item=k[1], score=s) for k, s, _ in bot.mm.match(q, top)]


@app.get("/health")
def health():
    return {"ok": True, "mined_results_loaded": bot.art is not None}


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
