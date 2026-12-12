from credit_risk.data import load_eval
import numpy as np

import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)


def evaluate_threshold(y_test, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred
    ).ravel()

    return {
        "threshold": threshold,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


models = ["logisticregression" ,"histgradientboosting"]
for m in models:
    version_num = 1
    cm, y_test, y_proba = load_eval(f"models/eval_{m}_v{version_num}.npz")
    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

    for threshold in thresholds:
        result = evaluate_threshold(
            y_test,
            y_proba,
            threshold
        )

        print(result)