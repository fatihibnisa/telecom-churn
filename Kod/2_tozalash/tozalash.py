"""2-bosqich. Ma'lumotlarni tozalash va o'qitishga tayyorlash.

Qadamlar: bo'sh qiymatlar -> kodlash (one-hot) -> train/test ajratish -> normalizatsiya.
Ishga tushirish (Kod papkasidan):  python 2_tozalash/tozalash.py
Natija: data/processed/ (X_train, X_test, y_train, y_test ...), models/scaler.joblib
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (LILAC, MODELS, NUMERIC, PICTURES, PROCESSED, PURPLE, RAW_CSV,
                    SEED, TEST_SIZE)

OUT = PICTURES / "2_Tozalash"
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=130)
    plt.close()


def main():
    df = pd.read_csv(RAW_CSV)
    print("Boshlang'ich o'lcham:", df.shape)

    # 1. Bo'sh qiymatlar.
    # TotalCharges ustunida 11 ta " " bor. Bular tenure = 0 bo'lgan yangi abonentlar:
    # ular hali birorta ham to'lov qilmagan, shuning uchun jami to'lov mantiqan 0 ga teng.
    # Qatorni o'chirib yuborish o'rniga 0 qo'yamiz - abonentlar soni kamaymaydi.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    nan_before = df.isna().sum()
    print("Tozalashdan oldin NaN:", int(nan_before.sum()), "(TotalCharges:", int(nan_before["TotalCharges"]), ")")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    print("Tozalashdan keyin NaN:", int(df.isna().sum().sum()))

    # 2. Maqsad ustuni va keraksiz ustunlar
    y = (df["Churn"] == "Yes").astype(int).rename("target")
    customers = df[["customerID", "MonthlyCharges", "tenure", "Contract"]].assign(actual_churn=y)
    X = df.drop(columns=["customerID", "Churn"])          # ID modelga kerak emas

    # 3. Kategorial ustunlarni kodlash (one-hot, birinchi qiymat tashlanadi)
    categorical = [c for c in X.columns if pd.api.types.is_string_dtype(X[c])]
    print("Kodlanadigan kategorial ustunlar:", len(categorical))
    X = pd.get_dummies(X, columns=categorical, drop_first=True).astype(float)
    X.columns = [c.replace(" ", "_").replace("(", "").replace(")", "") for c in X.columns]
    print("Kodlashdan keyingi belgilar soni:", X.shape[1])

    # 4. O'qitish va test qismlariga ajratish (stratifikatsiya: ketish ulushi saqlanadi)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    print(f"O'qitish: {len(X_train)} ta, test: {len(X_test)} ta")
    print("Ketish ulushi  o'qitish: %.2f%%  test: %.2f%%" % (y_train.mean() * 100, y_test.mean() * 100))

    # 5. Normalizatsiya (StandardScaler). Faqat o'qitish qismida o'rganiladi,
    # aks holda test haqidagi ma'lumot modelga "sizib" o'tadi.
    raw_numeric = X_train[NUMERIC].copy()
    scaler = StandardScaler().fit(X_train[NUMERIC])
    for part in (X_train, X_test):
        part[NUMERIC] = scaler.transform(part[NUMERIC])
    X_all = X.copy()
    X_all[NUMERIC] = scaler.transform(X_all[NUMERIC])

    # saqlash
    X.to_csv(PROCESSED / "features.csv", index=False)               # normallashtirilmagan (sayt uchun)
    X_all.to_csv(PROCESSED / "features_scaled.csv", index=False)
    X_train.to_csv(PROCESSED / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED / "y_test.csv", index=False)
    customers.to_csv(PROCESSED / "customers.csv", index=False)
    joblib.dump(scaler, MODELS / "scaler.joblib")
    print("Tayyor ma'lumotlar saqlandi:", PROCESSED)

    # ---- grafiklar ----
    nan_table = pd.DataFrame({"Tozalashdan oldin": nan_before[nan_before > 0],
                              "Tozalashdan keyin": [0] * int((nan_before > 0).sum())})
    nan_table.plot.bar(color=[PURPLE, LILAC], rot=0, figsize=(6, 4))
    plt.title("Bo'sh (NaN) qiymatlar soni")
    plt.ylabel("Soni")
    save("01_nan_oldin_keyin.png")

    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
    for i, col in enumerate(NUMERIC):
        sns.histplot(raw_numeric[col], bins=30, color=LILAC, ax=ax[0, i])
        ax[0, i].set_title(f"{col}: normalizatsiyadan oldin")
        sns.histplot(X_train[col], bins=30, color=PURPLE, ax=ax[1, i])
        ax[1, i].set_title(f"{col}: StandardScaler dan keyin")
    save("02_normalizatsiya.png")

    split = pd.DataFrame({"Qism": ["O'qitish", "Test"],
                          "Abonentlar": [len(X_train), len(X_test)],
                          "Ketish ulushi, %": [y_train.mean() * 100, y_test.mean() * 100]})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.barplot(data=split, x="Qism", y="Abonentlar", color=LILAC, ax=ax[0])
    ax[0].set_title("Train / test hajmi (80 % / 20 %)")
    sns.barplot(data=split, x="Qism", y="Ketish ulushi, %", color=PURPLE, ax=ax[1])
    ax[1].set_title("Har ikki qismda ketish ulushi")
    save("03_train_test.png")


if __name__ == "__main__":
    main()
