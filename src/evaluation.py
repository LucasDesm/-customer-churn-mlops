import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # enregistre les graphiques sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import mlflow
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def compute_metrics(y_true, y_pred, y_proba):
    """Renvoie les cinq métriques de comparaison."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def log_plots(y_true, y_pred, y_proba):
    """Enregistre la courbe ROC et la matrice de confusion dans le run actif."""
    with tempfile.TemporaryDirectory() as tmp:
        roc_path = Path(tmp) / "roc_curve.png"
        RocCurveDisplay.from_predictions(y_true, y_proba)
        plt.title("Courbe ROC")
        plt.savefig(roc_path, dpi=120, bbox_inches="tight")
        plt.close()

        cm_path = Path(tmp) / "confusion_matrix.png"
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, display_labels=["Reste", "Part"], cmap="Blues"
        )
        plt.title("Matrice de confusion")
        plt.savefig(cm_path, dpi=120, bbox_inches="tight")
        plt.close()

        mlflow.log_artifact(str(roc_path))
        mlflow.log_artifact(str(cm_path))