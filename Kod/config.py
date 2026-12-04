"""Loyiha uchun umumiy sozlamalar: fayl yo'llari, parametrlar, ranglar."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent                # Kod papkasi
RAW_CSV = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
PICTURES = ROOT.parent / "Visual" / "Rasmlar"         # hujjat va himoya uchun rasmlar

# ochiq manba: IBM Telco Customer Churn (GitHub)
DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")

SEED = 42
TEST_SIZE = 0.2
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

# xavf guruhlari chegaralari (ketish ehtimoli bo'yicha)
RISK_LOW = 0.35
RISK_HIGH = 0.65

# iqtisodiy hisob uchun taxminiy ssenariy parametrlari
CLV_MONTHS = 24
MARGIN = 0.30
CONTACT_COST = 25.0
SUCCESS_RATE = 0.30

PINK = "#F48FB1"
PURPLE = "#7B1FA2"
LILAC = "#CE93D8"

for folder in (PROCESSED, RESULTS, MODELS, RAW_CSV.parent):
    folder.mkdir(parents=True, exist_ok=True)
