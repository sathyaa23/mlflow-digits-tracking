# MLflow Lab: Digit Classifier Experiment Tracking

Base lab: Experiment_Tracking_Labs/Mlflow_Labs from [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps)

Author: Sathyasai Rajan

This project uses MLflow to track a set of experiments on handwritten digit classification. Six runs across three model types are logged to an MLflow tracking server, the best run is registered in the Model Registry with a champion alias, and that model is then loaded back from the registry to classify digits it has never seen.

## What I changed from the original lab

1. Switched from a single ElasticNet regression run on the wine quality data to a classification experiment on the scikit-learn digits data, comparing logistic regression, random forest and SVM with two settings each, for six runs in total.
2. Each run logs its parameters, accuracy, macro F1, training time, tags and a confusion matrix image, along with the model, its signature and an input example.
3. Runs get readable names like svc_C=10.0, so they are easy to tell apart in the UI.
4. The best run is picked automatically by searching for the highest macro F1, then registered in the Model Registry as digits-classifier with the alias champion.
5. Added predict.py, which loads the model through the champion alias instead of a hard coded run path like mlruns/0/abc123/artifacts/model, so it always uses the current best version.
6. Ten digits are kept out of training and testing completely and are only used by predict.py.
7. Instead of local mlruns folders, MLflow runs as a tracking server backed by SQLite, which is what the Model Registry needs. Docker Compose starts the server first, waits for it to be healthy and then runs training.
8. Kept the model code separate from the MLflow code so the data, models and metrics can be tested on their own.
9. Added 14 unit tests. They cover the data split, model building and metrics, plus an end to end check that runs are logged, the best one is registered with the alias and the registered model predicts correctly.
10. Added a GitHub Actions workflow that runs the tests on every push.

## Results

| Run | Test accuracy | Macro F1 |
|---|---|---|
| logistic_regression_C=0.1 | 0.972 | 0.972 |
| logistic_regression_C=1.0 | 0.972 | 0.972 |
| random_forest_n_estimators=100_max_depth=10 | 0.967 | 0.966 |
| random_forest_n_estimators=300_max_depth=None | 0.972 | 0.972 |
| svc_C=1.0 | 0.975 | 0.975 |
| svc_C=10.0 | 0.978 | 0.978 |

The SVM with C=10 had the best macro F1, so it was registered as the champion. It classified all 10 held out digits correctly.

## Files

src/models.py loads the data, builds the models and calculates metrics.

src/experiment.py runs and logs every configuration, then registers the best model.

src/predict.py loads the champion model from the registry and classifies the held out digits.

tests/ has the unit tests.

## How to run

Docker Desktop needs to be running.

```bash
docker compose up --build
```

The trainer prints each run's metrics, registers the best model, prints the predictions for the held out digits and then exits. The MLflow server keeps running. Open http://localhost:5000 to see the runs. In the UI you can open the digits-classification experiment, select runs and click Compare, look at each run's confusion matrix under Artifacts, and see the registered model under the Models tab.

To stop, press Ctrl+C and run:

```bash
docker compose down
```

Add -v to that command to also delete the stored runs.

## Tests

```bash
pip install -r requirements.txt
pytest -v
```

The tests use a temporary local database, so no server is needed.
