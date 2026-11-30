"""Load the champion model from the MLflow Model Registry and classify the
10 held out digits. Run with: python -m src.predict
"""
import mlflow
import mlflow.pyfunc

from src.experiment import ALIAS, MODEL_NAME
from src.models import evaluate, load_data


def load_champion():
    """Load whichever model version currently has the champion alias."""
    return mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}")


def main() -> dict:
    """Predict the held out digits and print each result next to the true label."""
    *_, X_holdout, y_holdout = load_data()
    preds = load_champion().predict(X_holdout)
    for i, (true, pred) in enumerate(zip(y_holdout, preds), start=1):
        print(f"sample {i}: true {true}, predicted {int(pred)}")
    metrics = evaluate(y_holdout, preds)
    print(f"Held out accuracy: {metrics['accuracy']}")
    return metrics


if __name__ == "__main__":
    main()
