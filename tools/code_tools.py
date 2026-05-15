import json
import re
from typing import Any

from langchain_core.tools import tool
from sklearn.datasets import load_iris, load_wine
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _select_dataset(topic: str):
    topic_lower = topic.lower()
    if any(k in topic_lower for k in ("wine", "classification", "tabular")):
        data = load_wine()
        name = "wine"
    else:
        data = load_iris()
        name = "iris"
    return data.data, data.target, name


def _parse_hyperparams(hyperparams_json: str | None) -> dict[str, Any]:
    if not hyperparams_json:
        return {}
    try:
        return json.loads(hyperparams_json)
    except json.JSONDecodeError:
        return {}


def run_training(
    task_description: str,
    dataset_topic: str = "machine learning",
    model_type: str = "random_forest",
    hyperparams_json: str = "",
) -> dict[str, Any]:
    """Execute sklearn training pipeline and return evaluation metrics."""
    X, y, dataset_name = _select_dataset(dataset_topic)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    hyperparams = _parse_hyperparams(hyperparams_json)
    model_type = model_type.lower().strip()

    if model_type == "svm":
        estimator = SVC(probability=True, random_state=42)
        param_grid = hyperparams or {
            "clf__C": [0.5, 1.0, 2.0],
            "clf__kernel": ["rbf", "linear"],
        }
    elif model_type == "gradient_boosting":
        estimator = GradientBoostingClassifier(random_state=42)
        param_grid = hyperparams or {
            "clf__n_estimators": [50, 100],
            "clf__learning_rate": [0.05, 0.1],
        }
    else:
        estimator = RandomForestClassifier(random_state=42)
        param_grid = hyperparams or {
            "clf__n_estimators": [50, 100, 200],
            "clf__max_depth": [None, 5, 10],
        }

    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
    grid = GridSearchCV(pipeline, param_grid, cv=3, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train, y_train)

    test_accuracy = float(grid.score(X_test, y_test))
    cv_scores = cross_val_score(grid.best_estimator_, X, y, cv=5, scoring="accuracy")
    cv_mean = float(cv_scores.mean())

    metrics = {
        "task": task_description,
        "dataset": dataset_name,
        "model_type": model_type,
        "test_accuracy": round(test_accuracy, 4),
        "cv_accuracy_mean": round(cv_mean, 4),
        "best_params": grid.best_params_,
        "meets_threshold": test_accuracy >= 0.80,
        "log": (
            f"Trained {model_type} on {dataset_name}: "
            f"test_acc={test_accuracy:.2%}, cv_acc={cv_mean:.2%}"
        ),
    }
    return metrics


@tool
def python_train_evaluate(
    task_description: str,
    dataset_topic: str = "machine learning",
    model_type: str = "random_forest",
    hyperparams_json: str = "",
) -> str:
    """Run Python ML training using scikit-learn (Python REPL simulation).

    Trains a classifier, performs hyperparameter search, and returns accuracy metrics.
    Use when papers and datasets are available and model evaluation is required.
    """
    metrics = run_training(task_description, dataset_topic, model_type, hyperparams_json)
    return json.dumps(metrics, indent=2)
