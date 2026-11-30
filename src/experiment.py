"""Run every model in PARAM_GRID as a tracked MLflow run, then register the best one.

Run with: python -m src.experiment
The tracking server is set with the MLFLOW_TRACKING_URI environment variable.
"""
import os
import time

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.models import (PARAM_GRID, build_model, confusion_matrix_figure,
                        evaluate, load_data)

EXPERIMENT_NAME = "digits-classification"
MODEL_NAME = "digits-classifier"
ALIAS = "champion"


def setup_experiment(name: str = EXPERIMENT_NAME) -> str:
    """Create the experiment if needed and make it active. Returns its id.

    ARTIFACT_LOCATION is only set by the tests, which use a local database.
    """
    client = MlflowClient()
    exp = client.get_experiment_by_name(name)
    if exp is None:
        exp_id = client.create_experiment(name, artifact_location=os.environ.get("ARTIFACT_LOCATION"))
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(name)
    return exp_id


def run_name(params: dict) -> str:
    """Readable run name such as svc_C=10.0."""
    extras = "_".join(f"{k}={v}" for k, v in params.items() if k != "model_type")
    return f"{params['model_type']}_{extras}"


def train_and_log(params: dict, data) -> str:
    """Train one model, log everything about it to MLflow and return the run id."""
    X_train, X_test, y_train, y_test, _, _ = data
    with mlflow.start_run(run_name=run_name(params)) as run:
        model = build_model(params)
        start = time.time()
        model.fit(X_train, y_train)
        train_seconds = round(time.time() - start, 3)

        y_pred = model.predict(X_test)
        metrics = evaluate(y_test, y_pred)

        mlflow.log_params(params)
        mlflow.log_metrics({**metrics, "train_seconds": train_seconds})
        mlflow.set_tags({"model_family": params["model_type"], "dataset": "sklearn digits"})

        fig = confusion_matrix_figure(y_test, y_pred, run_name(params))
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(model, "model", signature=signature,
                                 input_example=X_train[:2])
        print(f"{run_name(params)}: {metrics}")
        return run.info.run_id


def best_run(experiment_id: str):
    """Return the run with the highest macro F1 in the experiment."""
    runs = MlflowClient().search_runs(
        [experiment_id], order_by=["metrics.macro_f1 DESC"], max_results=1)
    return runs[0]


def register_best(run) -> str:
    """Register the best run's model and point the champion alias at it."""
    version = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
    MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    return version.version


def main(grid=None):
    """Train every configuration, then register and alias the best model."""
    exp_id = setup_experiment()
    data = load_data()
    for params in grid or PARAM_GRID:
        train_and_log(params, data)

    best = best_run(exp_id)
    version = register_best(best)
    print(f"Best run: {best.info.run_name} with macro F1 {best.data.metrics['macro_f1']}")
    print(f"Registered {MODEL_NAME} version {version} with alias '{ALIAS}'")
    return best


if __name__ == "__main__":
    main()
