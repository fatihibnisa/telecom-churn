import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from config import (CLV_MONTHS, CONTACT_COST, MARGIN, PINK, PROCESSED, PURPLE,
                    RESULTS, RISK_HIGH, RISK_LOW, SUCCESS_RATE)


def shap_values(explainer, X):
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[1]
    if values.ndim == 3:
        values = values[..., 1]
    return values


def explain(model, X_test, X_all):
    explainer = shap.TreeExplainer(model)

    sv = shap_values(explainer, X_test)
    shap.summary_plot(sv, X_test, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(RESULTS / "shap_summary.png", dpi=130)
    plt.close()

    shap.summary_plot(sv, X_test, plot_type="bar", show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(RESULTS / "shap_bar.png", dpi=130)
    plt.close()

    importance = pd.Series(np.abs(sv).mean(axis=0), index=X_test.columns)
    importance = importance.sort_values(ascending=False).head(20).round(4)
    importance.to_csv(RESULTS / "shap_importance.csv", header=["mean_abs_shap"])

    # sayt mijozlar bo'yicha sabablarni ko'rsatishi uchun butun baza bo'yicha saqlaymiz
    np.save(PROCESSED / "shap_values.npy", shap_values(explainer, X_all).astype(np.float32))
    joblib.dump(explainer.expected_value, PROCESSED / "shap_base.joblib")
    return importance


def risk_groups(df, proba):
    groups = pd.cut(proba, [-1, RISK_LOW, RISK_HIGH, 2], labels=["Past", "O'rta", "Yuqori"])
    customers = pd.DataFrame({
        "customerID": df["customerID"],
        "churn_prob": proba.round(4),
        "risk": groups,
        "actual_churn": df["target"],
        "MonthlyCharges": df["MonthlyCharges"],
        "tenure": df["tenure"],
        "Contract": df["Contract"],
    })
    customers.to_csv(RESULTS / "customer_risk.csv", index=False)

    summary = customers.groupby("risk", observed=True).agg(
        mijozlar=("customerID", "count"),
        haqiqiy_ketish_foizi=("actual_churn", lambda s: round(100 * s.mean(), 2)),
        ortacha_ehtimol=("churn_prob", "mean"),
        oylik_tolov=("MonthlyCharges", "mean"),
    ).round(3)
    summary.to_csv(RESULTS / "risk_groups.csv")
    print(summary)
    return customers


def campaign(customers, threshold):
    """Chegaradan yuqori ehtimolli mijozlarga kampaniya o'tkazilsa kutilgan natija."""
    target = customers[customers["churn_prob"] >= threshold]
    clv = target["MonthlyCharges"] * CLV_MONTHS * MARGIN
    saved = float((target["churn_prob"] * SUCCESS_RATE * clv).sum())
    cost = CONTACT_COST * len(target)
    return {
        "chegara": round(float(threshold), 2),
        "kontaktlar": int(len(target)),
        "xarajat": round(cost, 2),
        "saqlangan_daromad": round(saved, 2),
        "sof_foyda": round(saved - cost, 2),
        "ROI_%": round(100 * (saved - cost) / cost, 2) if cost else 0.0,
    }


def economics(customers):
    table = pd.DataFrame([campaign(customers, t) for t in np.arange(0.10, 0.951, 0.05)])
    table.to_csv(RESULTS / "economics_by_threshold.csv", index=False)

    best = table.loc[table["sof_foyda"].idxmax()]
    summary = {
        "parametrlar": {
            "clv_oylar": CLV_MONTHS,
            "marja": MARGIN,
            "kampaniya_xarajati_mijozga": CONTACT_COST,
            "muvaffaqiyat_ehtimoli": SUCCESS_RATE,
        },
        "eng_yaxshi_chegara": float(best["chegara"]),
        "natija": {k: float(v) for k, v in best.items()},
        "izoh": "CLV parametrlari taxminiy ssenariy; real kompaniya ma'lumotlari bilan almashtirilishi kerak.",
    }
    with open(RESULTS / "economics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(table["chegara"], table["sof_foyda"], color=PURPLE, marker="o")
    ax.axvline(best["chegara"], color=PINK, ls="--")
    ax.set(xlabel="Ketish ehtimoli chegarasi", ylabel="Sof foyda ($)",
           title="Kampaniya sof foydasi chegaraga qarab")
    plt.tight_layout()
    plt.savefig(RESULTS / "economics_curve.png", dpi=130)
    plt.close()
    return table
