"""Checks on the dataset, the saved model and the Streamlit app."""

from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tiers() -> pd.DataFrame:
    """One row per banana tier, with the same preprocessing as the notebook and the app."""
    bananas = pd.read_csv(ROOT / "banana_features.csv")
    return (bananas.groupby("SampleID")
                   .agg(R=("R", "mean"), G=("G", "mean"), B=("B", "mean"),
                        size=("size", "first"), quality=("class", "first"))
                   .reset_index(drop=True))


@pytest.fixture(scope="module")
def saved():
    return joblib.load(ROOT / "knn_banana_model.pkl")


def test_dataset_has_six_views_per_tier():
    bananas = pd.read_csv(ROOT / "banana_features.csv")
    assert len(bananas) == 1164
    assert bananas["SampleID"].nunique() == 194
    assert (bananas.groupby("SampleID").size() == 6).all()
    assert not bananas.isna().any().any()


def test_preprocessing_gives_one_row_per_tier(tiers):
    assert len(tiers) == 194
    assert set(tiers["quality"]) == {1, 2, 3, 4}


def test_saved_model_reproduces_the_notebook_accuracy(tiers, saved):
    """Same split as the notebook: the chosen k-NN (k = 3) scores 76.9% on the 39 test tiers."""
    X, y = tiers[["R", "G", "B", "size"]], tiers["quality"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = saved["model"]
    assert model.n_neighbors == 3
    accuracy = accuracy_score(y_test, model.predict(saved["scaler"].transform(X_test)))
    assert len(y_test) == 39
    assert accuracy == pytest.approx(30 / 39)


def test_app_predicts_a_quality_class():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.success[0].value.startswith("Result: **Class ")
