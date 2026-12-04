"""1-bosqich. Datasetni yuklab olish, o'qish va dastlabki tahlil.

Ishga tushirish (Kod papkasidan):  python 1_dataset/dataset_tahlil.py
Natija: results/dataset_info.json, results/eda_stats.json va Visual/Rasmlar/1_Dataset/*.png
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import DATA_URL, LILAC, PICTURES, PINK, PURPLE, RAW_CSV, RESULTS

OUT = PICTURES / "1_Dataset"
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette=[LILAC, PURPLE])


def download():
    if RAW_CSV.exists():
        print("Dataset allaqachon bor:", RAW_CSV.name)
        return
    print("Yuklanmoqda:", DATA_URL)
    urllib.request.urlretrieve(DATA_URL, RAW_CSV)


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=130)
    plt.close()


def head_picture(df):
    cols = ["customerID", "gender", "tenure", "Contract", "InternetService",
            "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"]
    sample = df[cols].head(8)
    fig, ax = plt.subplots(figsize=(14, 3.2))
    ax.axis("off")
    table = ax.table(cellText=sample.values, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor(PURPLE)
            cell.set_text_props(color="white", weight="bold")
    ax.set_title("Datasetning dastlabki 8 qatori (ustunlarning bir qismi)")
    save("01_dataset_head.png")


def main():
    download()
    df = pd.read_csv(RAW_CSV)

    print("\n=== Umumiy ma'lumot ===")
    print("Qatorlar soni (abonentlar):", df.shape[0])
    print("Ustunlar soni:", df.shape[1])
    print("Fayl hajmi: %.1f KB" % (RAW_CSV.stat().st_size / 1024))
    print("Takrorlangan qatorlar:", df.duplicated().sum())

    print("\n=== Ustun turlari ===")
    print(df.dtypes.value_counts().to_string())

    print("\n=== NaN (bo'sh) qiymatlar ===")
    nan_counts = df.isna().sum()
    print("Ochiq NaN lar jami:", int(nan_counts.sum()))

    # TotalCharges matn bo'lib o'qiladi: ichida " " (bo'sh joy) bor - bu yashirin NaN
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    hidden = int(total.isna().sum())
    print("TotalCharges dagi yashirin bo'sh qiymatlar:", hidden)
    print("Ularning tenure qiymati:", df.loc[total.isna(), "tenure"].unique().tolist())

    print("\n=== Maqsad ustuni (Churn) ===")
    print(df["Churn"].value_counts().to_string())
    churn_rate = (df["Churn"] == "Yes").mean()
    print("Ketish ulushi: %.2f%%" % (churn_rate * 100))

    df["TotalCharges"] = total
    df["target"] = (df["Churn"] == "Yes").astype(int)
    print("\n=== Sonli ustunlar statistikasi ===")
    print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2).to_string())

    info = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1] - 1),
        "n_features_raw": int(df.shape[1] - 3),
        "file_kb": round(RAW_CSV.stat().st_size / 1024, 1),
        "duplicates": int(df.duplicated().sum()),
        "nan_open": int(nan_counts.sum()),
        "nan_hidden_totalcharges": hidden,
        "churn_yes": int(df["target"].sum()),
        "churn_no": int((1 - df["target"]).sum()),
        "churn_rate": round(float(churn_rate), 4),
    }
    with open(RESULTS / "dataset_info.json", "w") as f:
        json.dump(info, f, indent=2)

    stats = {}
    for col in ["Contract", "InternetService", "PaymentMethod", "SeniorCitizen", "TechSupport"]:
        stats[col] = (df.groupby(col)["target"].mean() * 100).round(2).to_dict()
    stats["tenure_mean_by_churn"] = df.groupby("Churn")["tenure"].mean().round(2).to_dict()
    stats["monthly_mean_by_churn"] = df.groupby("Churn")["MonthlyCharges"].mean().round(2).to_dict()
    with open(RESULTS / "eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # ---- grafiklar ----
    head_picture(df)

    plt.figure(figsize=(6, 4.5))
    ax = sns.countplot(data=df, x="Churn", hue="Churn", legend=False)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    plt.title("Ketgan (Yes) va qolgan (No) abonentlar soni")
    save("02_churn_taqsimoti.png")

    plt.figure(figsize=(7, 4.5))
    sns.countplot(data=df, x="Contract", hue="Churn")
    plt.title("Shartnoma turi bo'yicha ketish")
    plt.xlabel("Shartnoma turi")
    plt.ylabel("Abonentlar soni")
    save("03_shartnoma_churn.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=36, kde=True, ax=ax[0])
    ax[0].set_title("Abonentlik muddati (oy) taqsimoti")
    sns.histplot(data=df, x="MonthlyCharges", hue="Churn", bins=36, kde=True, ax=ax[1])
    ax[1].set_title("Oylik to'lov ($) taqsimoti")
    save("04_tenure_oylik_tolov.png")

    plt.figure(figsize=(7, 4.5))
    rate = df.groupby("InternetService")["target"].mean().mul(100).reset_index()
    sns.barplot(data=rate, x="InternetService", y="target", color=PINK)
    plt.title("Internet xizmati turi bo'yicha ketish ulushi (%)")
    plt.ylabel("Ketish ulushi, %")
    save("05_internet_churn.png")

    plt.figure(figsize=(6, 5))
    corr = df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "target"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdPu", square=True)
    plt.title("Sonli belgilar korrelyatsiyasi")
    save("06_korrelyatsiya.png")

    print("\nGrafiklar saqlandi:", OUT)


if __name__ == "__main__":
    main()
