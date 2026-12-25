"""Chat assistant's brain: intent -> mined results / menu data -> answer (+ optional LLM phrasing).
Two knowledge bases: (1) restaurant menus (menu questions, cart), (2) Instacart mining results (frequently bought together,
recommendations, segments). Honest disclosure: mined patterns are from grocery data, menu is fast-food."""
import json, os, pickle, re
from .config import ART, MENUS
from .shingling import QueryMatcher, normalize
from . import store

STOP = set("""price kitna kitni kitne kya hai hain ka ki ke ko me mein se aur please plz add cart order chahiye chahiye karo kardo
kar do dena dein dalo daal daalo lagao mujhe mujhay muje meri mera show tell menu deal deals combo offer with for the a an of to
bought together saath sath sth lun lu le lein khana khao khaun peena bhi phir wala wali ek user id liye
hai ap aap bhai yar yaar recommend suggest recommendation kia total bill rate cost qeemat how much what is are i want need get
frequently often items item remove nikalo hatao clear""".split())
NUM = {"aik": 1, "ek": 1, "one": 1, "two": 2, "teen": 3, "three": 3, "char": 4, "four": 4, "paanch": 5, "five": 5}
INTENTS = [
    ("clear", ["clear cart", "cart khali", "khali karo", "empty cart", "cart clear"]),
    ("remove", ["remove", "nikalo", "nikal do", "hatao", "hata do", "cancel item"]),
    ("checkout", ["checkout", "confirm order", "order confirm", "order karo", "order kar do", "place order"]),
    ("user", ["user"]),
    ("together", ["together", "saath", "sath", "bought with", "goes with", "pair", "frequently"]),
    ("recommend", ["recommend", "suggest", "kya lun", "kya lu", "kya khaun", "kya khaon", "what should", "mashwara"]),
    ("add", ["add", "daal", "dalo", "daalo", "daal do", "chahiye", "mangwa", "mangwao", "lagao", "order", "i want", "i need"]),
    ("cart", ["cart", "total", "bill", "kitna hua", "hisab"]),
    ("deal", ["deal", "deals", "combo", "offer", "discount"]),
    ("segment", ["segment", "customer type", "customer group", "cluster"]),
    ("trending", ["trending", "popular", "mashhoor", "best seller", "bestseller"]),
    ("price", ["price", "kitna", "kitne", "rate", "cost", "qeemat", "how much", "kitni"]),
    ("menu", ["menu", "kya kya", "items", "list"]),
    ("greet", ["hi", "hello", "hey", "salam", "assalam", "assalamualaikum", "aoa"]),
    ("thanks", ["thanks", "thank you", "shukriya", "allah hafiz", "bye"]),
    ("help", ["help", "madad", "kaise"]),
]
HELP = ("Main menu, prices, deals, cart aur suggestions mein madad karta hoon. Misal: 'zinger ka price', "
        "'2 zinger add karo', 'zinger ke saath kya lun', 'cheezious ki deal', 'cart', 'order confirm'.")
UNKNOWN = "Mujhe ye nahi pata. 'menu' likhein ya 'help' poochein."


class Assistant:
    def __init__(self, art_path=ART / "artifacts.pkl", menus_path=MENUS):
        self.menu = json.load(open(menus_path))["brands"]
        docs, self.items = [], {}
        for brand, v in self.menu.items():
            for it in v["items"]:
                key = (brand, it["name"]); self.items[key] = it
                for t in [it["name"]] + it["aliases"]:
                    docs.append((t, key))
        self.mm = QueryMatcher(docs)
        self.art = pickle.load(open(art_path, "rb")) if os.path.exists(art_path) else None
        if self.art:
            self.pm = QueryMatcher([(n, pid) for pid, n in self.art["product_names"].items()])
        self.carts = {}

    # ---------- helpers
    def _intent(self, t):
        t = t.lower()
        for name, kws in INTENTS:                      # word boundary: "address" != "add"
            if any(re.search(rf"\b{re.escape(k)}\b", t) for k in kws):
                return name
        return "price"

    def _phrase(self, t):
        brands = {b.lower() for b in self.menu}
        toks = [w for w in re.findall(r"[a-zA-Z']+", t.lower()) if w not in STOP and w not in NUM and w not in brands]
        return " ".join(toks)

    def _qty(self, t):
        m = re.search(r"\b(\d+)\b", t)
        if m: return int(m.group(1))
        for w in t.lower().split():
            if w in NUM: return NUM[w]
        return 1

    def _brand(self, t):
        for b in self.menu:
            if b.lower() in t.lower(): return b
        return None

    def _find_menu(self, t):
        ph = self._phrase(t)
        if not ph: return None, 0
        brand = self._brand(t)
        for key, score, _ in self.mm.match(ph, 5):
            if brand is None or key[0] == brand:
                return key, score
        return None, 0

    def _fmt(self, key):
        it = self.items[key]
        return f"{it['name']} ({key[0]}) - Rs {it['price']}"

    def _pname(self, pid): return self.art["product_names"].get(pid, str(pid))

    # ---------- main
    def chat(self, session, text):
        intent = self._intent(text)
        cart = self.carts.setdefault(session, {})
        ans, cards = UNKNOWN, []
        if intent == "checkout" and self._find_menu(text)[1] >= 0.35:     # "2 zinger order karo" = add
            intent = "add"
        if intent == "clear":
            cart.clear(); ans = "Cart khali kar diya."
        elif intent == "cart":
            ans = self._cart_text(cart)
        elif intent in ("add", "price"):
            key, sc = self._find_menu(text)
            if key is None or sc < 0.25:
                ans = "Is naam ka item menu me nahi mila. 'menu' likh kar items dekh sakte hain."
            elif intent == "price":
                ans, cards = self._fmt(key), [key]
            else:
                q = self._qty(text); cart[key] = cart.get(key, 0) + q
                ans = f"{q} x {self._fmt(key)} cart me add. " + self._cart_text(cart)
                cards = self._pairs(key)
        elif intent == "remove":
            key, sc = self._find_menu(text)
            hit = [k for k in cart if key and k[1] == key[1]] if sc >= 0.25 else []
            if hit:
                del cart[hit[0]]; ans = f"{hit[0][1]} nikal diya. " + self._cart_text(cart)
            else:
                ans = "Ye item cart me nahi hai. " + self._cart_text(cart)
        elif intent == "checkout":
            if cart:
                ans = "Order confirm (demo, payment nahi). " + self._cart_text(cart); cart.clear()
            else:
                ans = "Cart khali hai, pehle koi item add karein."
        elif intent == "deal":
            b = self._brand(text); lines = []
            for brand, v in self.menu.items():
                if b is None or brand == b:
                    for d in v.get("deals", []):
                        lines.append(f"{d['name']} ({brand}): {', '.join(d['items'])} - Rs {d['price']}")
            ans = "\n".join(lines) or "Is brand ki koi deal nahi mili."
        elif intent == "menu":
            b = self._brand(text)
            ans = "\n".join(f"{br}: " + ", ".join(i["name"] for i in v["items"]) for br, v in self.menu.items() if b is None or br == b)
        elif intent in ("together", "recommend"):
            key, sc = self._find_menu(text)
            if key is not None and sc >= 0.35:                      # fast-food item: menu se
                cards = self._pairs(key)
                ans = (f"{key[1]} ke saath {key[0]} menu se: " + ", ".join(k[1] for k in cards) +
                       ". (Ye menu deal/category par based hai, mined data par nahi.)")
            elif self._phrase(text):                                 # grocery item: mined rules
                ans = self._together(text)
            else:
                cards = [(b, v["deals"][0]["items"][0]) for b, v in self.menu.items() if v.get("deals")]
                ans = "Har brand ki deal ka main item try karein. Apne user number se personal suggestions ke liye likhein: 'user 5'."
        elif intent == "user":
            ans = self._user(text)
        elif intent == "segment":
            ans = self._segments()
        elif intent == "trending":
            ans = self._trending()
        elif intent == "greet":
            ans = "Walaikum salam! " + HELP if "salam" in text.lower() else "Hello! " + HELP
        elif intent == "thanks":
            ans = "Shukriya! Phir aaiye ga."
        elif intent == "help":
            ans = HELP
        return dict(answer=self.llm(text, ans), raw=ans, intent=intent,
                    cards=[self.card(k) for k in cards], cart=self.cart_state(session))

    def card(self, key):
        it = self.items[key]
        return dict(brand=key[0], name=it["name"], price=it["price"], category=it["category"])

    def cart_state(self, session):
        cart = self.carts.get(session, {})
        rows = [dict(self.card(k), qty=q) for k, q in cart.items()]
        return dict(items=rows, total=sum(r["price"] * r["qty"] for r in rows))

    def change(self, session, brand, name, delta):
        key = (brand, name)
        cart = self.carts.setdefault(session, {})
        if key in self.items:
            cart[key] = cart.get(key, 0) + delta
            if cart[key] <= 0:
                del cart[key]
        return self.cart_state(session)

    def _pairs(self, key, n=2):
        """Isi brand ke deal partners, phir dusri categories (menu rule, mined nahi)."""
        brand, name = key
        out = []
        for d in self.menu[brand].get("deals", []):
            if name in d["items"]:
                out += [(brand, x) for x in d["items"] if x != name]
        cat = self.items[key]["category"]
        for it in self.menu[brand]["items"]:
            k = (brand, it["name"])
            if it["category"] != cat and k not in out:
                out.append(k)
        return [k for k in out if k in self.items][:n]

    def _user(self, text):
        m = re.search(r"\d+", text)
        u = store.get_user(int(m.group())) if m else None
        if not u:
            ids = store.sample_users(5)
            return f"User number likhein, maslan: {', '.join(map(str, ids))}" if ids else "Pehle run_all.py chalayein."
        return (f"User {u['user_id']} segment {u['segment']} me hai. Aksar kharidte hain: {', '.join(u['history'][:3])}. "
                f"Naye suggestions: {', '.join(u['recs'])}. (Instacart data)")

    def _cart_text(self, cart):
        if not cart: return "Cart khali hai."
        tot = sum(self.items[k]["price"] * q for k, q in cart.items())
        return "Cart: " + "; ".join(f"{q} x {k[1]}" for k, q in cart.items()) + f". Total: Rs {tot}"

    def _together(self, text):
        if not self.art: return "Mining results abhi load nahi hue (run_all.py chalao)."
        ph = self._phrase(text)
        if not ph:
            return "Kaunsa item? Misal: 'banana ke saath kya lete hain'"
        pid, sc, name = self.pm.match(ph, 1)[0]
        if sc < 0.25: return "Mined data me ye item nahi mila."
        rules = self.art["rules_by_item"].get(pid, [])[:4]
        if rules:
            lines = [f"{self._pname(c)} (confidence {conf:.0%}, lift {lift:.1f})" for c, conf, lift in rules]
            return f"{self._pname(pid)} ke saath aksar: " + "; ".join(lines) + ". (Instacart rules, Bonferroni filter ke baad)"
        nb = self.art["neighbors"].get(pid, [])[:4]
        if nb:
            return f"{self._pname(pid)} se milte-julte co-purchase items: " + "; ".join(f"{self._pname(i)} (sim {s:.2f})" for i, s in nb)
        return "Is item ke liye strong rule nahi mila."

    def _segments(self):
        if not self.art: return "Segments load nahi hue."
        return "\n".join(f"Segment {s['id']} ({s['size']} users): top departments - {', '.join(s['top_departments'])}" for s in self.art["segments"])

    def _trending(self):
        if not self.art: return "Data load nahi hua."
        return "Trending (Instacart data, aakhri window): " + ", ".join(self._pname(i) for i, _ in self.art["trending"][:8])

    def llm(self, question, facts):
        """Optional: sirf jawab ki zubaan behtar karta hai. Facts mined/menu data se aate hain, LLM naye facts na banaye."""
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key: return facts
        try:
            import anthropic
            c = anthropic.Anthropic(api_key=key)
            r = c.messages.create(model=os.environ.get("LLM_MODEL", "claude-sonnet-5-6"), max_tokens=300,
                system="You are a fast-food ordering assistant. Reply in the user's language (English or Roman Urdu), "
                       "briefly. Use ONLY the facts given; never invent items, prices or numbers.",
                messages=[{"role": "user", "content": f"Question: {question}\nFacts:\n{facts}"}])
            return r.content[0].text
        except Exception:
            return facts
