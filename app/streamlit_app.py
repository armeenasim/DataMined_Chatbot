"""Streamlit chat + dashboard. Run: streamlit run app/streamlit_app.py
By default, engine is imported directly (one process, easy for demo). If API_URL is set, uses FastAPI instead."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, streamlit as st
from engine.config import RES

API = os.environ.get("API_URL")
st.set_page_config(page_title="Smart Ordering Assistant", layout="wide")


@st.cache_resource
def get_bot():
    from engine.service import Assistant
    return Assistant()


def ask(text):
    if API:
        import requests
        return requests.post(f"{API}/chat", json=dict(session="st", text=text), timeout=30).json()["answer"]
    return get_bot().chat("st", text)["answer"]


chat_tab, dash_tab = st.tabs(["Chat", "Dashboard"])
with chat_tab:
    st.caption("English or Roman Urdu: 'zinger burger price', 'add 2 biryani', 'cart', 'what goes with banana'")
    st.session_state.setdefault("msgs", [])
    for m in st.session_state.msgs:
        st.chat_message(m["role"]).write(m["text"])
    if q := st.chat_input("Ask something..."):
        st.session_state.msgs.append(dict(role="user", text=q))
        st.session_state.msgs.append(dict(role="assistant", text=ask(q)))
        st.rerun()

with dash_tab:
    f = RES / "results.json"
    if not f.exists():
        st.warning("First run `python run_all.py`.")
    else:
        R = json.load(open(f))
        c1, c2, c3 = st.columns(3)
        c1.metric("Orders mined", R["data"]["baskets"])
        c2.metric("Rules (after Bonferroni)", R["rules"]["rules_after_bonferroni"], f"of {R['rules']['rules_before']}")
        c3.metric("k-means segments", R["clustering"]["chosen_k"])
        st.subheader("Top association rules"); st.dataframe(pd.DataFrame(R["rules"]["top_rules"]))
        st.subheader("Customer segments"); st.dataframe(pd.DataFrame(R["clustering"]["segments"]))
        st.subheader("Elbow / silhouette"); st.line_chart(pd.DataFrame(R["clustering"]["elbow"]).set_index("k")[["sse"]])
        st.subheader("Recommenders (Precision@10)")
        rec = pd.DataFrame(R["recommenders"]); st.dataframe(rec)
        st.subheader("A-Priori vs PCY"); st.json(R["apriori_vs_pcy"])
        st.subheader("MinHash/LSH"); st.dataframe(pd.DataFrame(R["lsh"]["configs"]))
        st.subheader("PageRank (central items)"); st.write(R["pagerank_top"])
