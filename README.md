# ChurnGuard — mijozlar ketishini bashorat qilish

Telekommunikatsiya kompaniyasi mijozlarining ketib qolishini bashorat qiluvchi model va veb-ilova: xavf darajasi, sabablari (SHAP), xavfli mijozlar ro'yxati, kampaniya foydasi va yangi fayllarni avtomatik baholash.

![Bosh sahifa](screenshots/01.png)

![Mijozni tekshirish](screenshots/02.png)

![Xavfli mijozlar](screenshots/03.png)

## Natijalar
| Model | ROC-AUC (test) |
|---|---|
| LogReg | 0,842 |
| RandomForest | 0,845 |
| XGBoost | 0,848 |
| **LightGBM** | **0,848** |

## Ishga tushirish
Python 3.10+ kerak.

- Windows: `Visual/SAYTNI_OCHISH.bat` faylini ikki marta bosing (birinchi marta kutubxonalar o'rnatiladi).
- Yoki qo'lda:

```bash
pip install -r Kod/requirements.txt
cd Kod/4_interfeys
uvicorn app:app --port 8001
```

Brauzerda: http://127.0.0.1:8001

## Ma'lumotlar
IBM Telco Customer Churn (7 043 abonent), ochiq namunaviy to'plam.
