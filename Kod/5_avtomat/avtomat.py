"""5-bosqich. Avtomatik ishlash: yangi abonentlar fayli -> tozalash -> ketish xavfini baholash.

Yangi fayl Kod/data/yangi/ papkasiga tashlanadi (yoki saytdan yuklanadi). Tizim uni:
  1) o'qiydi va tozalaydi (bo'sh qiymatlar, takrorlangan abonentlar, noto'g'ri qiymatlar, yozuv xatolari),
  2) o'qitishdagi kabi kodlaydi va normallashtiradi,
  3) saqlangan model bilan har bir abonentning ketish ehtimolini va asosiy sabablarini hisoblaydi,
  4) abonentlar bazasini yangilaydi (yangi abonent qo'shiladi, mavjudi yangilanadi),
  5) faylda haqiqiy natija (Churn) bo'lsa - modelning shu fayldagi aniqligini tekshiradi.
Qo'lda ishga tushirish (Kod papkasidan):  python 5_avtomat/avtomat.py
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import recall_score, roc_auc_score

from config import CONTACT_COST, CLV_MONTHS, MARGIN, MODELS, NUMERIC, PROCESSED, RAW_CSV, RESULTS, RISK_HIGH, RISK_LOW, ROOT, SUCCESS_RATE

INBOX = ROOT / "data" / "yangi"
DONE = INBOX / "ishlangan"
STORE = PROCESSED / "jonli_abonentlar.csv"
LIVE = RESULTS / "jonli_holat.json"
LOG = RESULTS / "jonli_jurnal.json"
for folder in (INBOX, DONE):
    folder.mkdir(parents=True, exist_ok=True)

ART = joblib.load(MODELS / "churn_model.joblib")
SCALER = joblib.load(MODELS / "scaler.joblib")
EXPLAINER = shap.TreeExplainer(ART["model"])
TRAIN = pd.read_csv(RAW_CSV)
TRAIN["TotalCharges"] = pd.to_numeric(TRAIN["TotalCharges"], errors="coerce").fillna(0)
FEATURES = [c for c in TRAIN.columns if c not in ("customerID", "Churn")]
CATEGORICAL = [c for c in FEATURES if TRAIN[c].dtype == object or pd.api.types.is_string_dtype(TRAIN[c])]
CATEGORIES = {c: sorted(TRAIN[c].unique()) for c in CATEGORICAL}
NAMES = {"tenure": "Qisqa abonentlik muddati", "MonthlyCharges": "Oylik to'lov", "TotalCharges": "Jami to'lov",
         "Contract_Two_year": "2 yillik shartnoma", "Contract_One_year": "1 yillik shartnoma",
         "InternetService_Fiber_optic": "Optik tola internet", "InternetService_No": "Internet yo'q",
         "PaymentMethod_Electronic_check": "Elektron chek to'lovi", "PaperlessBilling_Yes": "Elektron hisob-varaq",
         "OnlineSecurity_Yes": "Onlayn xavfsizlik", "TechSupport_Yes": "Texnik yordam", "SeniorCitizen": "Keksa abonent"}


# ---------------- 1. o'qish va tozalash ----------------
def clean(df):
    rep = {"qatorlar": int(len(df))}
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    missing_cols = [c for c in ["customerID"] + FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError("faylda ustunlar yo'q: " + ", ".join(missing_cols[:5]))
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "?": np.nan})

    rep["takrorlar"] = int(df["customerID"].duplicated().sum())
    df = df.drop_duplicates("customerID", keep="last")

    for c in NUMERIC + ["SeniorCitizen"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    rep["nan"] = int(df[FEATURES].isna().sum().sum())
    bad = (df["tenure"] < 0) | (df["tenure"] > 100) | (df["MonthlyCharges"] <= 0) | (df["MonthlyCharges"] > 500)
    rep["notogri_qiymat"] = int(bad.sum())
    df.loc[df["tenure"].lt(0) | df["tenure"].gt(100), "tenure"] = np.nan
    df.loc[df["MonthlyCharges"].le(0) | df["MonthlyCharges"].gt(500), "MonthlyCharges"] = np.nan

    # jami to'lov bo'sh bo'lsa: muddat x oylik to'lov (yangi abonentda 0)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])
    fixed_cat = 0
    for c in CATEGORICAL:                                   # yozuv xatolari: "yes" -> "Yes", noma'lum -> eng ko'p uchraydigan
        lookup = {v.lower(): v for v in CATEGORIES[c]}
        new = df[c].map(lambda v: lookup.get(str(v).lower()) if pd.notna(v) else np.nan)
        fixed_cat += int((new != df[c]).sum())
        df[c] = new.fillna(TRAIN[c].mode()[0])
    rep["tuzatilgan_yozuvlar"] = fixed_cat
    for c in NUMERIC + ["SeniorCitizen"]:
        df[c] = df[c].fillna(TRAIN[c].median())
    rep["abonentlar"] = int(len(df))
    return df, rep


# ---------------- 2-3. kodlash va baholash ----------------
def score(df):
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=CATEGORIES[c])
    X = pd.get_dummies(X, columns=CATEGORICAL, drop_first=True).astype(float)
    X.columns = [c.replace(" ", "_").replace("(", "").replace(")", "") for c in X.columns]
    X = X.reindex(columns=ART["columns"], fill_value=0.0)
    X[NUMERIC] = SCALER.transform(X[NUMERIC])
    proba = ART["model"].predict_proba(X)[:, 1]
    sv = EXPLAINER.shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    sv = sv[..., 1] if sv.ndim == 3 else sv
    reasons = []
    for row, vals in zip(X.itertuples(index=False), sv):
        top = np.argsort(-vals)[:3]
        reasons.append("; ".join(label(ART["columns"][j], getattr(row, ART["columns"][j])) for j in top if vals[j] > 0))
    out = df[["customerID", "tenure", "MonthlyCharges", "Contract"]].copy()
    out["churn_prob"] = proba.round(4)
    out["risk"] = pd.cut(proba, [-1, RISK_LOW, RISK_HIGH, 2], labels=["Past", "O'rta", "Yuqori"]).astype(str)
    out["sabablar"] = reasons
    out["yangilangan"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    importance = pd.Series(np.abs(sv).mean(0), index=ART["columns"]).sort_values(ascending=False).head(6)
    return out, importance


def label(col, value):
    name = NAMES.get(col, col.replace("_", " "))
    if col not in NUMERIC and value <= 0:
        return name + " yo'q"
    return name


# ---------------- 4. baza va holat ----------------
def update_store(scored):
    store = pd.read_csv(STORE) if STORE.exists() else scored.iloc[0:0]
    new_ids = set(scored["customerID"]) - set(store["customerID"])
    store = pd.concat([store[~store["customerID"].isin(scored["customerID"])], scored])
    store.to_csv(STORE, index=False)
    return store, len(new_ids)


def state(importance=None):
    store = pd.read_csv(STORE) if STORE.exists() else pd.DataFrame(columns=["customerID", "churn_prob", "risk", "MonthlyCharges"])
    groups = {g: int((store["risk"] == g).sum()) for g in ["Past", "O'rta", "Yuqori"]}
    high = store[store["churn_prob"] >= RISK_HIGH]
    clv = high["MonthlyCharges"] * CLV_MONTHS * MARGIN
    saved = float((high["churn_prob"] * SUCCESS_RATE * clv).sum())
    result = {
        "yangilandi": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "jami": int(len(store)), "guruhlar": groups,
        "ortacha_ehtimol": round(float(store["churn_prob"].mean()), 4) if len(store) else 0,
        "xavf_ostidagi_daromad": round(float(high["MonthlyCharges"].sum()), 2),
        "kampaniya": {"kontaktlar": int(len(high)), "xarajat": round(CONTACT_COST * len(high), 2),
                      "sof_foyda": round(saved - CONTACT_COST * len(high), 2)},
        "eng_xavfli": store.sort_values("churn_prob", ascending=False).head(25).fillna("").to_dict("records"),
    }
    if importance is not None:
        result["sabablar"] = [{"nom": NAMES.get(k, k), "qiymat": round(float(v), 4)} for k, v in importance.items()]
    elif LIVE.exists():
        result["sabablar"] = json.loads(LIVE.read_text(encoding="utf-8")).get("sabablar", [])
    LIVE.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def log(entry):
    items = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
    items.insert(0, entry)
    LOG.write_text(json.dumps(items[:50], ensure_ascii=False, indent=1), encoding="utf-8")


def process(path):
    path = Path(path)
    try:
        raw = pd.read_csv(path, sep=None, engine="python", dtype=str)
        df, rep = clean(raw)
        scored, importance = score(df)
        store, new = update_store(scored)
        st = state(importance)
        entry = {"fayl": path.name, "vaqt": st["yangilandi"], "holat": "muvaffaqiyatli", **rep, "yangi": new,
                 "yangilangan_abonent": rep["abonentlar"] - new, "yuqori_xavf": int((scored["risk"] == "Yuqori").sum())}
        if "Churn" in raw.columns:                          # haqiqiy natija ma'lum bo'lsa - aniqlik nazorati
            truth = df["Churn"].astype(str).str.lower().eq("yes").astype(int).values
            if 0 < truth.sum() < len(truth):
                entry["roc_auc"] = round(float(roc_auc_score(truth, scored["churn_prob"])), 3)
                entry["recall"] = round(float(recall_score(truth, scored["churn_prob"] >= 0.5)), 3)
    except Exception as e:
        entry = {"fayl": path.name, "vaqt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "holat": "xato", "xabar": str(e)[:200]}
    log(entry)
    target = DONE / path.name
    if target.exists():
        target = DONE / f"{path.stem}_{datetime.now():%H%M%S}{path.suffix}"
    shutil.move(str(path), target)
    print(entry)
    return entry


def check_inbox():
    files = sorted(p for p in INBOX.iterdir() if p.is_file() and p.suffix.lower() in (".csv", ".txt"))
    return [process(p) for p in files]


def reset():
    for p in (STORE, LOG, LIVE):
        p.unlink(missing_ok=True)
    return state()


if __name__ == "__main__":
    if not check_inbox():
        print("Yangi fayl yo'q.", json.dumps(state()["guruhlar"], ensure_ascii=False))
