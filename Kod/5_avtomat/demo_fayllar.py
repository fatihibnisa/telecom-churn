"""Avtomatik tizimni sinash uchun demo fayllar: test qismidagi (model ko'rmagan) 1409 abonent
5 ta "oylik" faylga ajratiladi, xuddi CRM tizimidan har oy yangi ma'lumot kelgandek.
  - 2-oy fayli ataylab "iflos": bo'sh qiymatlar, takror abonentlar, manfiy muddat, yozuv xatolari;
  - 5-oy faylida haqiqiy natija (Churn) bor - tizim modelning aniqligini o'zi tekshiradi.
Ishga tushirish (Kod papkasidan):  python 5_avtomat/demo_fayllar.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import RAW_CSV, ROOT, SEED, TEST_SIZE

OUT = ROOT.parent / "Visual" / "Demo_yangi_malumotlar"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_CSV, dtype=str)
y = (df["Churn"] == "Yes").astype(int)
_, test_idx = train_test_split(df.index, test_size=TEST_SIZE, stratify=y, random_state=SEED)   # 2-bosqichdagi bilan bir xil
test = df.loc[test_idx]
for k, rows in enumerate(np.array_split(np.arange(len(test)), 5), start=1):
    part = test.iloc[rows].copy()
    if k == 2:
        part.iloc[0:5, part.columns.get_loc("TotalCharges")] = " "
        part.iloc[5:7, part.columns.get_loc("tenure")] = "-3"
        part.iloc[7:12, part.columns.get_loc("Partner")] = "yes"
        part.iloc[12, part.columns.get_loc("Contract")] = "Monthly"
        part.iloc[13:15, part.columns.get_loc("MonthlyCharges")] = ""
        part = pd.concat([part, part.iloc[20:24]])
    if k != 5:
        part = part.drop(columns="Churn")
    path = OUT / f"abonentlar_{k}-oy.csv"
    part.to_csv(path, index=False)
    print(path.name, len(part), "qator", "(Churn bilan)" if k == 5 else "")
