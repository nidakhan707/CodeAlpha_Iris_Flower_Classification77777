"""Model comparison, selection, evaluation and persistence.

Design choices (important for a small dataset of 150 flowers):

* The test set is split off FIRST, stratified by species, and never used for tuning
  or for choosing the model. It is used exactly once, for the final report.
* Every candidate is tuned with grid search + stratified 5-fold cross-validation on
  the training data only.
* The "best" model is chosen from cross-validation scores, not from test scores,
  to avoid picking a model because it happened to do well on 30 test flowers.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import (
    CV_FOLDS,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)


# ---------------------------------------------------------------------------
# 1. Data split
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame):
    """Stratified train/test split so each species keeps the same share in both sets."""
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


# ---------------------------------------------------------------------------
# 2. Candidate models and their (small) hyper-parameter grids
# ---------------------------------------------------------------------------
def candidate_models() -> dict[str, tuple[Pipeline, dict]]:
    """Return ``{name: (pipeline, param_grid)}``.

    Distance- and margin-based models (logistic regression, KNN, SVM) need features on
    the same scale, so they get a StandardScaler inside the pipeline. Putting the scaler
    inside the pipeline means it is fitted only on training folds, which avoids data leakage.
    Tree-based models and Naive Bayes do not need scaling.

    The order matters only for ties: earlier (simpler) models win an exact tie.
    """
    return {
        "Logistic Regression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]),
            {"clf__C": [0.1, 1, 10, 100]},
        ),
        "Gaussian Naive Bayes": (
            Pipeline([("clf", GaussianNB())]),
            {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]},
        ),
        "K-Nearest Neighbors": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]},
        ),
        "Support Vector Machine": (
            Pipeline([
                ("scaler", StandardScaler()),
                # SVC has no native probabilities. SVC(probability=True) is deprecated in
                # scikit-learn 1.9, so probabilities come from a calibration wrapper instead
                # (works on older versions too). ``ensemble=False`` keeps a single SVC.
                ("clf", CalibratedClassifierCV(
                    SVC(kernel="rbf", random_state=RANDOM_STATE), method="sigmoid", ensemble=False,
                )),
            ]),
            {"clf__estimator__C": [0.1, 1, 10, 100], "clf__estimator__gamma": ["scale", 0.01, 0.1, 1]},
        ),
        "Decision Tree": (
            Pipeline([("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            {"clf__max_depth": [2, 3, 4, 5, None], "clf__min_samples_leaf": [1, 2, 4]},
        ),
        "Random Forest": (
            Pipeline([("clf", RandomForestClassifier(random_state=RANDOM_STATE))]),
            {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 3, 5]},
        ),
    }


# ---------------------------------------------------------------------------
# 3. Tuning + evaluation of one model
# ---------------------------------------------------------------------------
@dataclass
class ModelResult:
    name: str
    search: GridSearchCV  # fitted; ``search.best_estimator_`` is the tuned pipeline
    cv_accuracy_mean: float
    cv_accuracy_std: float
    cv_f1_macro_mean: float
    test_accuracy: float
    test_precision_macro: float
    test_recall_macro: float
    test_f1_macro: float
    confusion: np.ndarray
    report: dict
    fit_seconds: float

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "best_params": {
                k.replace("clf__estimator__", "").replace("clf__", ""): _jsonable(v)
                for k, v in self.search.best_params_.items()
            },
            "cv_accuracy_mean": self.cv_accuracy_mean,
            "cv_accuracy_std": self.cv_accuracy_std,
            "cv_f1_macro_mean": self.cv_f1_macro_mean,
            "test_accuracy": self.test_accuracy,
            "test_precision_macro": self.test_precision_macro,
            "test_recall_macro": self.test_recall_macro,
            "test_f1_macro": self.test_f1_macro,
            "confusion_matrix": self.confusion.tolist(),
            "classification_report": self.report,
            "fit_seconds": self.fit_seconds,
        }


def _jsonable(value):
    """Convert numpy scalars / None into plain JSON-friendly Python values."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def tune_and_evaluate(name, pipeline, param_grid, X_train, y_train, X_test, y_test, class_names) -> ModelResult:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        refit="accuracy",  # the final model is refit on all training data with the best accuracy params
    )
    started = time.perf_counter()
    search.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started

    best = search.best_index_
    y_pred = search.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    return ModelResult(
        name=name,
        search=search,
        cv_accuracy_mean=float(search.cv_results_["mean_test_accuracy"][best]),
        cv_accuracy_std=float(search.cv_results_["std_test_accuracy"][best]),
        cv_f1_macro_mean=float(search.cv_results_["mean_test_f1_macro"][best]),
        test_accuracy=float(accuracy_score(y_test, y_pred)),
        test_precision_macro=float(precision),
        test_recall_macro=float(recall),
        test_f1_macro=float(f1),
        confusion=confusion_matrix(y_test, y_pred, labels=class_names),
        report=classification_report(
            y_test, y_pred, labels=class_names, output_dict=True, zero_division=0
        ),
        fit_seconds=float(fit_seconds),
    )


# ---------------------------------------------------------------------------
# 4. Full experiment
# ---------------------------------------------------------------------------
def run_experiment(df: pd.DataFrame) -> dict:
    """Run the whole comparison and return everything needed for reporting."""
    X_train, X_test, y_train, y_test = split_data(df)
    class_names = sorted(df[TARGET].unique())

    results: list[ModelResult] = []
    for name, (pipeline, grid) in candidate_models().items():
        results.append(
            tune_and_evaluate(name, pipeline, grid, X_train, y_train, X_test, y_test, class_names)
        )

    # Select by cross-validation (accuracy, then macro-F1). ``sorted`` is stable, so an exact
    # tie keeps the earlier, simpler model. Rounding avoids tiny floating-point differences.
    ranking = sorted(results, key=lambda r: (-round(r.cv_accuracy_mean, 6), -round(r.cv_f1_macro_mean, 6)))
    best = ranking[0]

    # Model-agnostic feature importance on the held-out test set.
    importance = permutation_importance(
        best.search.best_estimator_, X_test, y_test,
        n_repeats=50, random_state=RANDOM_STATE, scoring="accuracy",
    )
    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    return {
        "results": results,
        "ranking": ranking,
        "best": best,
        "importance": importance_df,
        "split": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_class_counts": y_train.value_counts().sort_index().to_dict(),
            "test_class_counts": y_test.value_counts().sort_index().to_dict(),
        },
        "class_names": class_names,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
    }


def metrics_table(model_dicts: list[dict]) -> pd.DataFrame:
    """Tidy model-comparison table from a list of ``ModelResult.to_dict()`` records.

    Works on the saved metrics.json too, so the app and the training script share one builder.
    """
    rows = []
    for rank, m in enumerate(model_dicts, start=1):
        rows.append({
            "Rank": rank,
            "Model": m["name"],
            "CV accuracy": m["cv_accuracy_mean"],
            "CV std": m["cv_accuracy_std"],
            "CV macro-F1": m["cv_f1_macro_mean"],
            "Test accuracy": m["test_accuracy"],
            "Test precision": m["test_precision_macro"],
            "Test recall": m["test_recall_macro"],
            "Test macro-F1": m["test_f1_macro"],
        })
    return pd.DataFrame(rows)


def comparison_table(experiment: dict) -> pd.DataFrame:
    """Model-comparison table for a fresh experiment, best model first."""
    return metrics_table([r.to_dict() for r in experiment["ranking"]])


# ---------------------------------------------------------------------------
# 5. Persistence (what the Streamlit app loads)
# ---------------------------------------------------------------------------
def save_artifacts(experiment: dict, df: pd.DataFrame) -> dict:
    """Write the best model and a metrics.json file. Returns the metrics dict."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best: ModelResult = experiment["best"]

    metrics = {
        "meta": {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "n_samples": int(len(df)),
        },
        "split": experiment["split"],
        "best_model": best.name,
        "selection_rule": "highest mean CV accuracy on the training set, ties broken by CV macro-F1, then by simplicity",
        "models": [r.to_dict() for r in experiment["ranking"]],
        "permutation_importance": experiment["importance"].to_dict(orient="records"),
        "class_names": experiment["class_names"],
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    bundle = {
        "pipeline": best.search.best_estimator_,
        "model_name": best.name,
        "features": FEATURES,
        "class_names": experiment["class_names"],
        "feature_min": df[FEATURES].min().to_dict(),
        "feature_max": df[FEATURES].max().to_dict(),
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, MODEL_PATH)
    return metrics


def load_artifacts() -> tuple[dict, dict] | None:
    """Load the saved bundle and metrics. Returns ``None`` if missing or version-mismatched.

    A model pickled with one scikit-learn version may not load correctly with another,
    so a mismatch is treated as 'not available' and the caller retrains.
    """
    if not (MODEL_PATH.exists() and METRICS_PATH.exists()):
        return None
    try:
        bundle = joblib.load(MODEL_PATH)
        metrics = json.loads(METRICS_PATH.read_text())
    except Exception:  # corrupted or incompatible file
        return None
    if bundle.get("sklearn_version") != sklearn.__version__:
        return None
    return bundle, metrics


def train_and_save(df: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Run the experiment, save artefacts, and return (bundle, metrics, experiment)."""
    experiment = run_experiment(df)
    metrics = save_artifacts(experiment, df)
    bundle = joblib.load(MODEL_PATH)
    return bundle, metrics, experiment


def predict_one(bundle: dict, measurements: dict) -> tuple[str, dict]:
    """Predict the species for one flower. Returns (label, {species: probability})."""
    row = pd.DataFrame([measurements])[bundle["features"]]
    pipeline = bundle["pipeline"]
    label = str(pipeline.predict(row)[0])
    proba = {}
    if hasattr(pipeline, "predict_proba"):
        classes = pipeline.classes_
        proba = {str(c): float(p) for c, p in zip(classes, pipeline.predict_proba(row)[0])}
    return label, proba


__all__ = [
    "split_data", "candidate_models", "run_experiment", "comparison_table",
    "metrics_table", "save_artifacts", "load_artifacts", "train_and_save", "predict_one", "clone",
]
