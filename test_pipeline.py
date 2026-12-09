"""Automated checks for the Iris project. Run with:  pytest -q"""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, RANDOM_STATE, TARGET, TEST_SIZE
from src.data import data_quality_report, load_iris_dataframe
from src.modeling import (
    candidate_models,
    comparison_table,
    predict_one,
    run_experiment,
    split_data,
    train_and_save,
)


@pytest.fixture(scope="module")
def df():
    return load_iris_dataframe()


@pytest.fixture(scope="module")
def experiment(df):
    return run_experiment(df)


def test_dataset_shape_and_columns(df):
    assert list(df.columns) == FEATURES + [TARGET]
    assert len(df) == 150
    assert set(df[TARGET].unique()) == {"setosa", "versicolor", "virginica"}


def test_no_missing_values(df):
    assert data_quality_report(df)["missing_values"] == 0


def test_split_is_stratified_and_disjoint(df):
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_test) == round(len(df) * TEST_SIZE)
    assert set(X_train.index).isdisjoint(X_test.index)
    # equal class counts in the test set (50 per class, stratified)
    assert y_test.value_counts().nunique() == 1


def test_split_is_reproducible(df):
    a = split_data(df)[1].index
    b = split_data(df)[1].index
    assert list(a) == list(b)


def test_at_least_three_models_compared(experiment):
    assert len(experiment["results"]) >= 3


def test_best_model_has_highest_cv_score(experiment):
    best = experiment["best"]
    top_cv = max(r.cv_accuracy_mean for r in experiment["results"])
    assert best.cv_accuracy_mean == pytest.approx(top_cv)


def test_metrics_are_valid_probabilities(experiment):
    for r in experiment["results"]:
        for value in (r.test_accuracy, r.test_precision_macro, r.test_recall_macro, r.test_f1_macro):
            assert 0.0 <= value <= 1.0
        assert r.confusion.sum() == experiment["split"]["test_size"]


def test_reported_accuracy_matches_confusion_matrix(experiment):
    for r in experiment["results"]:
        assert r.test_accuracy == pytest.approx(np.trace(r.confusion) / r.confusion.sum())


def test_comparison_table_sorted_by_cv(experiment):
    table = comparison_table(experiment)
    assert table["CV accuracy"].is_monotonic_decreasing


def test_candidate_pipelines_scale_inside_pipeline():
    """Scaling must live inside the pipeline to avoid leaking test information."""
    for name in ("Logistic Regression", "K-Nearest Neighbors", "Support Vector Machine"):
        pipeline, _ = candidate_models()[name]
        assert pipeline.steps[0][0] == "scaler"


def test_prediction_and_artifacts(df, tmp_path, monkeypatch):
    # write artefacts to a temporary folder so tests never touch the real ones
    import src.modeling as modeling

    monkeypatch.setattr(modeling, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(modeling, "MODEL_PATH", tmp_path / "m.joblib")
    monkeypatch.setattr(modeling, "METRICS_PATH", tmp_path / "metrics.json")
    bundle, metrics, _ = train_and_save(df)
    assert (tmp_path / "m.joblib").exists()
    assert json.loads((tmp_path / "metrics.json").read_text())["best_model"] == metrics["best_model"]

    # Typical flowers (class medians) should be classified as their own species.
    medians = df.groupby(TARGET)[FEATURES].median()
    for species in medians.index:
        label, proba = predict_one(bundle, medians.loc[species].to_dict())
        assert label == species
        assert sum(proba.values()) == pytest.approx(1.0)
