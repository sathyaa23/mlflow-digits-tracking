"""Unit tests for data loading, model building and evaluation."""
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src import models


def test_load_data_holds_out_ten_samples():
    """Ten images are kept aside and never used for training or testing."""
    X_train, X_test, y_train, y_test, X_hold, y_hold = models.load_data()
    assert len(X_hold) == len(y_hold) == 10
    assert len(X_train) + len(X_test) == 1797 - 10
    assert X_train.shape[1] == 64


def test_param_grid_has_six_runs():
    """The grid covers three model types with two settings each."""
    assert len(models.PARAM_GRID) == 6
    assert {p["model_type"] for p in models.PARAM_GRID} == {
        "logistic_regression", "random_forest", "svc"}


@pytest.mark.parametrize("params,expected", [
    ({"model_type": "logistic_regression", "C": 1.0}, Pipeline),
    ({"model_type": "random_forest", "n_estimators": 10, "max_depth": 5}, RandomForestClassifier),
    ({"model_type": "svc", "C": 1.0}, Pipeline),
])
def test_build_model_types(params, expected):
    """Each model type builds the right scikit-learn object."""
    assert isinstance(models.build_model(params), expected)


def test_build_model_rejects_unknown_type():
    """An unknown model type raises a clear error."""
    with pytest.raises(ValueError):
        models.build_model({"model_type": "xgboost"})


def test_evaluate_perfect_predictions():
    """Perfect predictions score 1.0 on both metrics."""
    assert models.evaluate([0, 1, 2], [0, 1, 2]) == {"accuracy": 1.0, "macro_f1": 1.0}


def test_confusion_matrix_figure():
    """The confusion matrix figure is created with the given title."""
    fig = models.confusion_matrix_figure([0, 1, 2, 3], [0, 1, 2, 2], "test")
    assert fig.axes[0].get_title() == "test"
