# -*- coding: utf-8 -*-
"""Churn sayti backend (FastAPI). Ishga tushirish: run_site.bat"""
from pathlib import Path
import json
import numpy as np, pandas as pd, joblib, shap
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
art = joblib.load(ROOT / "models" / "churn_model.joblib")
model, COLS = art["model"], art["columns"]
scaler = joblib.load(ROOT / "models" / "scaler.joblib")   # 2-bosqichdagi normalizatsiya
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
explainer = shap.TreeExplainer(model)
feat = pd.read_csv(ROOT / "data/processed/features.csv")
DEFAULT = feat.median()          # kiritilmagan maydonlar uchun median qiymat
risk = pd.read_csv(RES / "customer_risk.csv")
eco_base = json.load(open(RES / "economics_summary.json", encoding="utf-8"))
metrics = pd.read_csv(RES / "model_metrics.csv")

# Foydalanuvchiga tushunarli o'zbekcha sabab nomlari
NOMLAR = {"tenure": "Mijoz bo'lgan muddat (oy)", "MonthlyCharges": "Oylik to'lov", "TotalCharges": "Jami to'lov",
          "Contract_Two_year": "2 yillik shartnoma", "Contract_One_year": "1 yillik shartnoma",
          "InternetService_Fiber_optic": "Fiber optik internet", "InternetService_No": "Internet yo'q",
          "OnlineSecurity_Yes": "Onlayn xavfsizlik xizmati", "TechSupport_Yes": "Texnik yordam xizmati",
          "PaperlessBilling_Yes": "Elektron hisob-kitob", "SeniorCitizen": "Keksa abonent",
          "PaymentMethod_Electronic_check": "Elektron chek orqali to'lov", "Partner_Yes": "Turmush o'rtog'i bor",
          "Dependents_Yes": "Qaramog'idagilar bor", "StreamingTV_Yes": "Streaming TV", "StreamingMovies_Yes": "Streaming kino",
          "MultipleLines_Yes": "Bir nechta liniya", "OnlineBackup_Yes": "Onlayn zaxira", "DeviceProtection_Yes": "Qurilma himoyasi"}

app = FastAPI(title="Churn bashorat tizimi")

# ---------------- 5-bosqich: avtomatik rejim (yangi fayllarni kuzatish) ----------------
import shutil, sys, threading, time  # noqa: E401,E402
from fastapi import Request  # noqa: E402
sys.path.append(str(ROOT)); sys.path.append(str(ROOT / "5_avtomat"))
import avtomat  # noqa: E402

DEMO = ROOT.parent / "Visual" / "Demo_yangi_malumotlar"
LOCK = threading.Lock()


def watcher():
    """Kod/data/yangi/ papkasini har 10 soniyada tekshiradi va yangi fayllarni avtomatik ishlaydi."""
    while True:
        try:
            with LOCK:
                avtomat.check_inbox()
        except Exception as e:
            print("Kuzatuvchi xatosi:", e)
        time.sleep(10)


@app.on_event("startup")
def start_watcher():
    if not avtomat.LIVE.exists():
        avtomat.state()
    threading.Thread(target=watcher, daemon=True).start()


def live_state():
    data = json.loads(avtomat.LIVE.read_text(encoding="utf-8"))
    data["jurnal"] = json.loads(avtomat.LOG.read_text(encoding="utf-8"))[:15] if avtomat.LOG.exists() else []
    data["kutilmoqda"] = len([p for p in avtomat.INBOX.iterdir() if p.is_file()])
    done = {e["fayl"] for e in data["jurnal"] if e.get("holat") == "muvaffaqiyatli"}
    data["demo"] = [{"nom": p.name, "yuklangan": p.name in done} for p in sorted(DEMO.glob("*.csv"))] if DEMO.exists() else []
    return data


@app.get("/api/live")
def live():
    return live_state()


@app.post("/api/upload")
async def upload(request: Request, name: str = "abonentlar.csv"):
    path = avtomat.INBOX / (Path(name).name or "abonentlar.csv")
    path.write_bytes(await request.body())
    with LOCK:
        entry = avtomat.process(path)
    return {"natija": entry, **live_state()}


@app.post("/api/demo")
def demo(name: str):
    src = DEMO / Path(name).name
    target = avtomat.INBOX / src.name
    shutil.copy(src, target)
    with LOCK:
        entry = avtomat.process(target)
    return {"natija": entry, **live_state()}


@app.post("/api/reset")
def reset():
    with LOCK:
        avtomat.reset()
    return live_state()

class Mijoz(BaseModel):
    tenure: float = 12
    MonthlyCharges: float = 70
    contract: str = "Month-to-month"      # Month-to-month | One year | Two year
    internet: str = "Fiber optic"         # DSL | Fiber optic | No
    tech_support: bool = False
    online_security: bool = False
    paperless: bool = True
    electronic_check: bool = True
    senior: bool = False
    partner: bool = False
    dependents: bool = False

def guruh(p): return "Past" if p <= 0.35 else ("Yuqori" if p > 0.65 else "O'rta")

TAVSIYA = {"Yuqori": "Shaxsiy aloqa: 1–2 yillik shartnomaga o'tishda chegirma va texnik yordam xizmatini bepul taklif qiling.",
           "O'rta": "Avtomatik SMS/e-mail kampaniya: qo'shimcha xizmat (xavfsizlik, yordam) bo'yicha sinov muddati.",
           "Past": "Maxsus choralar shart emas; sodiqlik dasturi doirasida oddiy aloqa."}

@app.post("/api/predict")
def predict(m: Mijoz):
    x = DEFAULT.copy()
    x["tenure"], x["MonthlyCharges"] = m.tenure, m.MonthlyCharges
    x["TotalCharges"] = m.tenure * m.MonthlyCharges
    x["Contract_One_year"] = float(m.contract == "One year"); x["Contract_Two_year"] = float(m.contract == "Two year")
    x["InternetService_Fiber_optic"] = float(m.internet == "Fiber optic"); x["InternetService_No"] = float(m.internet == "No")
    yo = m.internet == "No"
    for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
        x[f"{c}_No_internet_service"] = float(yo)
        if f"{c}_Yes" in x: x[f"{c}_Yes"] = 0.0
    if not yo:
        x["TechSupport_Yes"] = float(m.tech_support); x["OnlineSecurity_Yes"] = float(m.online_security)
    x["PaperlessBilling_Yes"] = float(m.paperless); x["SeniorCitizen"] = float(m.senior)
    x["Partner_Yes"] = float(m.partner); x["Dependents_Yes"] = float(m.dependents)
    for c in [c for c in COLS if c.startswith("PaymentMethod_")]: x[c] = 0.0
    if m.electronic_check: x["PaymentMethod_Electronic_check"] = 1.0
    X = pd.DataFrame([x[COLS].values], columns=COLS)
    X[NUMERIC] = scaler.transform(X[NUMERIC])     # o'qitishdagidek normallashtiramiz
    p = float(model.predict_proba(X)[0, 1])
    sv = explainer.shap_values(X)
    if isinstance(sv, list): sv = sv[1]
    sv = np.array(sv).reshape(-1)[: len(COLS)]
    top = sorted(zip(COLS, sv), key=lambda t: -abs(t[1]))[:6]
    def label(col):
        name = NOMLAR.get(col, col)
        # ikkilik belgi 0 bo'lsa, ta'sirni aynan uning yo'qligi beradi
        if col not in ("tenure", "MonthlyCharges", "TotalCharges") and x[col] == 0:
            name += " (yo'q)"
        return name
    sabab = [{"nom": label(c), "ta_sir": round(float(v), 3), "yonalish": "oshiradi" if v > 0 else "kamaytiradi"} for c, v in top]
    return {"ehtimol": round(p, 4), "guruh": guruh(p), "sabablar": sabab, "tavsiya": TAVSIYA[guruh(p)]}

@app.get("/api/summary")
def summary():
    g = pd.read_csv(RES / "risk_groups.csv").to_dict("records")
    return {"jami": int(len(risk)), "ketish_ulushi": round(float(risk.actual_churn.mean()) * 100, 2), "guruhlar": g,
            "modellar": metrics[["model", "roc_auc", "pr_auc", "f1@0.5", "recall@0.5", "precision@0.5"]].to_dict("records"),
            "eng_yaxshi_model": json.load(open(RES / "best_model.json"))["best_model"],
            "shap": pd.read_csv(RES / "shap_importance.csv").rename(columns={"Unnamed: 0": "f"}).head(10)
                      .assign(nom=lambda d: d.f.map(lambda c: NOMLAR.get(c, c))).to_dict("records")}

@app.get("/api/customers")
def customers(guruh: str = "Yuqori", limit: int = 50, qidiruv: str = ""):
    d = risk[risk.risk == guruh]
    if qidiruv: d = d[d.customerID.str.contains(qidiruv, case=False)]
    d = d.sort_values("churn_prob", ascending=False)
    return {"jami": int(len(d)), "royxat": d.head(min(limit, 500)).to_dict("records")}

@app.get("/api/economics")
def economics(chegara: float = 0.2, oylar: int = 24, marja: float = 0.3, xarajat: float = 25.0, muvaffaqiyat: float = 0.3):
    def calc(t):
        s = risk[risk.churn_prob >= t]
        clv = s.MonthlyCharges * oylar * marja
        saved = float((s.churn_prob * muvaffaqiyat * clv).sum()); spend = xarajat * len(s)
        return {"chegara": round(t, 2), "kontaktlar": int(len(s)), "xarajat": round(spend, 2), "saqlangan": round(saved, 2),
                "sof_foyda": round(saved - spend, 2), "roi": round(100 * (saved - spend) / spend, 1) if spend else 0}
    egri = [calc(t) for t in np.arange(0.1, 0.951, 0.05)]
    return {"tanlangan": calc(chegara), "egri": egri, "eng_yaxshi": max(egri, key=lambda r: r["sof_foyda"]),
            "izoh": "Taxminiy senariy parametrlari; real kompaniya ma'lumotlari bilan almashtiring."}

@app.get("/")
def index(): return FileResponse(Path(__file__).parent / "static" / "index.html")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
app.mount("/results", StaticFiles(directory=RES), name="results")
