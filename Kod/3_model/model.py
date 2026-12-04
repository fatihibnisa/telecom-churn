"""3-bosqich. Modellarni o'qitish, test qilish va natijalarni tahlil qilish.

2-bosqichda tayyorlangan train/test ma'lumotlaridan foydalanadi.
Ishga tushirish (Kod papkasidan):  python 3_model/model.py
Natija: models/churn_model.joblib, results/*, Visual/Rasmlar/3_Model/*.png
"""
import shutil
import sys
import warnings
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from business import economics, explain, risk_groups
from config import MODELS, PICTURES, PROCESSED, RESULTS
from train import train_models

OUT = PICTURES / "3_Model"
OUT.mkdir(parents=True, exist_ok=True)


def load_splits():
    X_train = pd.read_csv(PROCESSED / "X_train.csv")
    X_test = pd.read_csv(PROCESSED / "X_test.csv")
    y_train = pd.read_csv(PROCESSED / "y_train.csv")["target"]
    y_test = pd.read_csv(PROCESSED / "y_test.csv")["target"]
    return X_train, X_test, y_train, y_test


def plots(metrics, best):
    long = metrics.melt(id_vars="model", value_vars=["roc_auc", "pr_auc", "f1@0.5", "recall@0.5"],
                        var_name="metrika", value_name="qiymat")
    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=long, x="metrika", y="qiymat", hue="model", palette="RdPu")
    plt.ylim(0, 1)
    plt.title("Modellar taqqoslovi (test to'plami)")
    plt.tight_layout()
    plt.savefig(OUT / "01_modellar_taqqoslovi.png", dpi=130)
    plt.close()

    (tn, fp), (fn, tp) = best["confusion_matrix[[TN,FP],[FN,TP]]"]
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Haqiqatda: qoldi", "Haqiqatda: ketdi"],
                      columns=["Bashorat: qoladi", "Bashorat: ketadi"])
    plt.figure(figsize=(6, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu", cbar=False)
    plt.title(f"{best['best_model']}: xatolik matritsasi (test)")
    plt.tight_layout()
    plt.savefig(OUT / "02_xatolik_matritsasi.png", dpi=130)
    plt.close()

    for name in ["roc_pr_curves.png", "shap_bar.png", "shap_summary.png", "economics_curve.png"]:
        shutil.copy(RESULTS / name, OUT / name)


def main():
    X_train, X_test, y_train, y_test = load_splits()
    print(f"O'qitish: {X_train.shape}, test: {X_test.shape}")

    model, name, threshold, metrics = train_models(X_train, y_train, X_test, y_test)
    joblib.dump({"model": model, "columns": X_train.columns.tolist(), "name": name,
                 "threshold": threshold}, MODELS / "churn_model.joblib")

    X_all = pd.read_csv(PROCESSED / "features_scaled.csv")
    explain(model, X_test, X_all)

    # amaliy ro'yxat butun baza uchun (model metrikalari esa faqat test qismida)
    customers = pd.read_csv(PROCESSED / "customers.csv").rename(columns={"actual_churn": "target"})
    customers = risk_groups(customers, model.predict_proba(X_all)[:, 1])
    economics(customers)

    best = pd.read_json(RESULTS / "best_model.json", typ="series")
    plots(metrics, best)
    print("Tayyor. Eng yaxshi model:", name)


if __name__ == "__main__":
    main()
