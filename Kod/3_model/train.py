import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import RESULTS, SEED

optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_rf(params):
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        class_weight="balanced",
        n_jobs=-1,
        random_state=SEED,
    )


def make_xgb(params, pos_weight):
    return XGBClassifier(
        **params,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=SEED,
    )


def make_lgbm(params, pos_weight):
    return LGBMClassifier(
        **params,
        subsample_freq=1,
        scale_pos_weight=pos_weight,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )


def tune(build, space, X, y, cv, n_trials):
    """Optuna bilan giperparametr qidirish, mezon - 5-fold CV dagi ROC-AUC."""
    def objective(trial):
        model = build(space(trial))
        return cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value


def rf_space(t):
    return {
        "n_estimators": t.suggest_int("n_estimators", 150, 500),
        "max_depth": t.suggest_int("max_depth", 4, 16),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20),
    }


def boosting_space(t, lgbm=False):
    params = {
        "n_estimators": t.suggest_int("n_estimators", 100, 500),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 0.1, 10, log=True),
    }
    if lgbm:
        params["num_leaves"] = t.suggest_int("num_leaves", 4, 40)
        params["min_child_samples"] = t.suggest_int("min_child_samples", 5, 60)
    else:
        params["max_depth"] = t.suggest_int("max_depth", 2, 6)
        params["min_child_weight"] = t.suggest_int("min_child_weight", 1, 10)
    return params


def f1_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def scores(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "f1": f1_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "precision": precision_score(y_true, pred),
    }


def train_models(X_train, y_train, X_test, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    models, best_params, cv_auc = {}, {}, {}

    models["LogReg"] = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000),
    )
    cv_auc["LogReg"] = cross_val_score(models["LogReg"], X_train, y_train,
                                       cv=cv, scoring="roc_auc").mean()

    print("Random Forest sozlanmoqda...")
    best_params["RandomForest"], cv_auc["RandomForest"] = tune(
        make_rf, rf_space, X_train, y_train, cv, n_trials=15)
    models["RandomForest"] = make_rf(best_params["RandomForest"])

    print("XGBoost sozlanmoqda...")
    best_params["XGBoost"], cv_auc["XGBoost"] = tune(
        lambda p: make_xgb(p, pos_weight), boosting_space, X_train, y_train, cv, n_trials=30)
    models["XGBoost"] = make_xgb(best_params["XGBoost"], pos_weight)

    print("LightGBM sozlanmoqda...")
    best_params["LightGBM"], cv_auc["LightGBM"] = tune(
        lambda p: make_lgbm(p, pos_weight), lambda t: boosting_space(t, lgbm=True),
        X_train, y_train, cv, n_trials=30)
    models["LightGBM"] = make_lgbm(best_params["LightGBM"], pos_weight)

    with open(RESULTS / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    rows, test_proba = [], {}
    for name, model in models.items():
        # qaror chegarasi faqat o'qitish qismidagi out-of-fold bashoratlardan tanlanadi,
        # test to'plami chegarani tanlashda ishlatilmaydi
        oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        threshold = f1_threshold(y_train, oof)

        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        test_proba[name] = proba

        at_half = scores(y_test, proba, 0.5)
        at_thr = scores(y_test, proba, threshold)
        rows.append({
            "model": name,
            "cv_roc_auc": cv_auc[name],
            "roc_auc": roc_auc_score(y_test, proba),
            "pr_auc": average_precision_score(y_test, proba),
            "f1@0.5": at_half["f1"],
            "recall@0.5": at_half["recall"],
            "precision@0.5": at_half["precision"],
            "threshold": threshold,
            "f1@thr": at_thr["f1"],
            "recall@thr": at_thr["recall"],
            "precision@thr": at_thr["precision"],
        })

    metrics = pd.DataFrame(rows).round(4)
    metrics.to_csv(RESULTS / "model_metrics.csv", index=False)
    print(metrics.to_string(index=False))

    plot_curves(y_test, test_proba)

    best = metrics.sort_values("roc_auc", ascending=False).iloc[0]
    name = best["model"]
    threshold = float(best["threshold"])
    cm = confusion_matrix(y_test, (test_proba[name] >= threshold).astype(int))
    with open(RESULTS / "best_model.json", "w") as f:
        json.dump({"best_model": name, "threshold": threshold,
                   "confusion_matrix[[TN,FP],[FN,TP]]": cm.tolist()}, f, indent=2)

    return models[name], name, threshold, metrics


def plot_curves(y_test, test_proba):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, proba in test_proba.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, proba):.3f})")
        precision, recall, _ = precision_recall_curve(y_test, proba)
        ax[1].plot(recall, precision, label=f"{name} ({average_precision_score(y_test, proba):.3f})")

    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[0].set(title="ROC egri chiziqlari", xlabel="FPR", ylabel="TPR")
    ax[1].set(title="Precision-Recall egri chiziqlari", xlabel="Recall", ylabel="Precision")
    ax[0].legend()
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "roc_pr_curves.png", dpi=130)
    plt.close()
