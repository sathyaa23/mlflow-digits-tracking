"""End to end test of tracking, registry and loading, using a temporary
local database instead of the tracking server."""
import mlflow
import pytest

from src import experiment, predict

SMALL_GRID = [
    {"model_type": "logistic_regression", "C": 1.0},
    {"model_type": "random_forest", "n_estimators": 20, "max_depth": 8},
]


@pytest.fixture(scope="module")
def tracked(tmp_path_factory):
    """Point MLflow at a fresh SQLite database and run a small experiment."""
    tmp = tmp_path_factory.mktemp("mlflow")
    mp = pytest.MonkeyPatch()
    mp.setenv("ARTIFACT_LOCATION", str(tmp / "artifacts"))
    mlflow.set_tracking_uri(f"sqlite:///{tmp}/mlflow.db")
    best = experiment.main(grid=SMALL_GRID)
    yield best
    mp.undo()


def test_run_name():
    """Run names include the model type and its settings."""
    assert experiment.run_name({"model_type": "svc", "C": 10.0}) == "svc_C=10.0"


def test_all_runs_logged(tracked):
    """One run is logged per configuration, each with metrics and params."""
    exp = mlflow.get_experiment_by_name(experiment.EXPERIMENT_NAME)
    runs = mlflow.search_runs([exp.experiment_id])
    assert len(runs) == 2
    assert runs["metrics.macro_f1"].notna().all()
    assert "params.model_type" in runs.columns


def test_best_run_has_highest_f1(tracked):
    """The selected run has the top macro F1 in the experiment."""
    exp = mlflow.get_experiment_by_name(experiment.EXPERIMENT_NAME)
    runs = mlflow.search_runs([exp.experiment_id])
    assert tracked.data.metrics["macro_f1"] == runs["metrics.macro_f1"].max()


def test_champion_alias_set(tracked):
    """The champion alias points to a registered version from the best run."""
    version = mlflow.MlflowClient().get_model_version_by_alias(
        experiment.MODEL_NAME, experiment.ALIAS)
    assert version.run_id == tracked.info.run_id


def test_artifacts_logged(tracked):
    """The confusion matrix and model are saved with the best run."""
    files = {a.path for a in mlflow.MlflowClient().list_artifacts(tracked.info.run_id)}
    assert {"confusion_matrix.png", "model"} <= files


def test_champion_predicts_holdout(tracked):
    """The champion loaded from the registry classifies the unseen digits well."""
    assert predict.main()["accuracy"] >= 0.8
