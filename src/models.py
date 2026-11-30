"""Data loading, model building and evaluation. No MLflow code here, so these
pieces can be tested on their own."""
import matplotlib

matplotlib.use("Agg")  # draw figures without a display, needed inside Docker

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
HOLDOUT_SIZE = 10

# Each entry becomes one MLflow run
PARAM_GRID = [
    {"model_type": "logistic_regression", "C": 0.1},
    {"model_type": "logistic_regression", "C": 1.0},
    {"model_type": "random_forest", "n_estimators": 100, "max_depth": 10},
    {"model_type": "random_forest", "n_estimators": 300, "max_depth": None},
    {"model_type": "svc", "C": 1.0},
    {"model_type": "svc", "C": 10.0},
]


def load_data():
    """Load the digits data and keep the last 10 images aside as unseen samples.

    Returns (X_train, X_test, y_train, y_test, X_holdout, y_holdout).
    """
    digits = load_digits()
    X, y = digits.data, digits.target
    X_holdout, y_holdout = X[-HOLDOUT_SIZE:], y[-HOLDOUT_SIZE:]
    X_rest, y_rest = X[:-HOLDOUT_SIZE], y[:-HOLDOUT_SIZE]
    X_train, X_test, y_train, y_test = train_test_split(
        X_rest, y_rest, test_size=0.2, stratify=y_rest, random_state=RANDOM_STATE)
    return X_train, X_test, y_train, y_test, X_holdout, y_holdout


def build_model(params: dict):
    """Create an untrained model from one entry of PARAM_GRID."""
    kind = params["model_type"]
    if kind == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=params["C"], max_iter=2000, random_state=RANDOM_STATE))
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"], max_depth=params["max_depth"],
            random_state=RANDOM_STATE)
    if kind == "svc":
        return make_pipeline(StandardScaler(), SVC(C=params["C"], random_state=RANDOM_STATE))
    raise ValueError(f"Unknown model type: {kind}")


def evaluate(y_true, y_pred) -> dict:
    """Return accuracy and macro F1, rounded for readability."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def confusion_matrix_figure(y_true, y_pred, title: str):
    """Draw a confusion matrix so it can be saved as a run artifact."""
    fig, ax = plt.subplots(figsize=(6, 6))
    labels = np.arange(10)
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=labels),
                           display_labels=labels).plot(ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    return fig
