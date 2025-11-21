# src/evaluate_model.py

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve, auc
)

from tensorflow.keras.models import load_model
from src.data_loader import get_image_generators
from src.model_builder import TLU   # <-- IMPORTANT


def _plot_cm(y_true, y_pred, title, outpath):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.savefig(outpath)
    plt.close()


def _plot_roc(y_true, prob, title, outpath):
    fpr, tpr, _ = roc_curve(y_true, prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5,5))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}")
    plt.plot([0,1], [0,1], 'k--')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.savefig(outpath)
    plt.close()


def evaluate_all(dataset_root, results_root='results', img_size=None, batch_size=4):
    results_root = os.path.abspath(results_root)
    os.makedirs(os.path.join(results_root, 'logs'), exist_ok=True)

    # load cached features
    feats_dir = os.path.join(results_root, 'features')
    X_test, y_test = joblib.load(os.path.join(feats_dir, "test.joblib"))
    scaler = joblib.load(os.path.join(results_root, 'models', 'scaler.joblib'))
    X_test_s = scaler.transform(X_test)

    results = []

    # ----------------- SVM -----------------
    svm_path = os.path.join(results_root, 'models', 'svm.joblib')
    if os.path.exists(svm_path):
        svm = joblib.load(svm_path)

        if hasattr(svm, "predict_proba"):
            probs = svm.predict_proba(X_test_s)[:, 1]
        else:
            df = svm.decision_function(X_test_s)
            probs = (df - df.min()) / (df.max() - df.min() + 1e-9)

        preds = (probs > 0.5).astype(int)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc_s = roc_auc_score(y_test, probs)

        print("SVM", acc, prec, rec, f1, auc_s)

        _plot_cm(y_test, preds, "SVM Confusion", os.path.join(results_root, "logs", "svm_cm.png"))
        _plot_roc(y_test, probs, "SVM ROC", os.path.join(results_root, "logs", "svm_roc.png"))

        results.append({
            "model": "SVM",
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc_s
        })
    else:
        print("SVM not found")

    # ----------------- XGBoost -----------------
    xgb_path = os.path.join(results_root, 'models', 'xgb.joblib')
    if os.path.exists(xgb_path):
        xgbm = joblib.load(xgb_path)
        probs = xgbm.predict_proba(X_test_s)[:, 1]
        preds = (probs > 0.5).astype(int)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc_s = roc_auc_score(y_test, probs)

        print("XGB", acc, prec, rec, f1, auc_s)

        _plot_cm(y_test, preds, "XGB Confusion", os.path.join(results_root, "logs", "xgb_cm.png"))
        _plot_roc(y_test, probs, "XGB ROC", os.path.join(results_root, "logs", "xgb_roc.png"))

        results.append({
            "model": "XGB",
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc_s
        })
    else:
        print("XGB not found")

    # ----------------- CNN -----------------
    cnn_path = os.path.join(results_root, "models", "residualcnn_best.keras")
    if os.path.exists(cnn_path):
        print(f"Loading CNN model from {cnn_path} ...")
        cnn = load_model(
            cnn_path,
            compile=False,
            custom_objects={"TLU": TLU}   # <-- FIX HERE
        )

        _, _, test_gen = get_image_generators(
            dataset_root, img_size=img_size,
            batch_size=batch_size, mode="residual",
            augment=False
        )

        probs = cnn.predict(test_gen).ravel()

        # deterministic y_true
        y_true = []
        for b in test_gen:
            y_true.extend(list(b[1]))

        y_true = np.array(y_true)[:len(probs)]
        preds = (probs > 0.5).astype(int)

        acc = accuracy_score(y_true, preds)
        prec = precision_score(y_true, preds)
        rec = recall_score(y_true, preds)
        f1 = f1_score(y_true, preds)
        auc_s = roc_auc_score(y_true, probs)

        print("CNN", acc, prec, rec, f1, auc_s)

        _plot_cm(y_true, preds, "CNN Confusion", os.path.join(results_root, "logs", "cnn_cm.png"))
        _plot_roc(y_true, probs, "CNN ROC", os.path.join(results_root, "logs", "cnn_roc.png"))

        results.append({
            "model": "ResidualCNN",
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc_s
        })
    else:
        print("CNN not found")

    # ----------------- FUSION -----------------
    fusion_path = os.path.join(results_root, "models", "fusion_meta.joblib")
    if os.path.exists(fusion_path):
        meta = joblib.load(fusion_path)

        # stacked features
        p1 = svm.predict_proba(X_test_s)[:, 1] if os.path.exists(svm_path) else np.zeros(len(X_test_s))
        p2 = xgbm.predict_proba(X_test_s)[:, 1] if os.path.exists(xgb_path) else np.zeros(len(X_test_s))

        if os.path.exists(cnn_path):
            cnn = load_model(
                cnn_path,
                compile=False,
                custom_objects={"TLU": TLU}  # <-- FIX HERE TOO
            )
            _, _, test_gen = get_image_generators(
                dataset_root, img_size=img_size,
                batch_size=batch_size, mode="residual", augment=False
            )
            p3 = cnn.predict(test_gen).ravel()[:len(X_test_s)]
        else:
            p3 = np.zeros(len(X_test_s))

        stack_X = np.vstack([p1, p2, p3]).T
        probs = meta.predict_proba(stack_X)[:, 1]

        preds = (probs > 0.5).astype(int)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc_s = roc_auc_score(y_test, probs)

        print("Fusion", acc, prec, rec, f1, auc_s)

        _plot_cm(y_test, preds, "Fusion Confusion", os.path.join(results_root, "logs", "fusion_cm.png"))
        _plot_roc(y_test, probs, "Fusion ROC", os.path.join(results_root, "logs", "fusion_roc.png"))

        results.append({
            "model": "Fusion",
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc_s
        })

    else:
        print("Fusion meta not found")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(results_root, "logs", "model_comparison.csv"), index=False)

    print("Evaluation complete →", os.path.join(results_root, "logs", "model_comparison.csv"))
    return df
