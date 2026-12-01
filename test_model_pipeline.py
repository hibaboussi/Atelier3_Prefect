"""Tests unitaires de model_pipeline.py"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import prepare_data, train_model, evaluate_model


def make_csv(path):
    """Crée un petit CSV factice au même format que Churn_Modelling.csv."""
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["X"] * n,
            "CreditScore": rng.integers(300, 850, n),
            "Geography": ["France"] * n,
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 80, n),
            "Tenure": rng.integers(0, 10, n),
            "Balance": rng.random(n) * 100000,
            "NumOfProducts": rng.integers(1, 4, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.random(n) * 100000,
            "Exited": rng.integers(0, 2, n),
        }
    )
    df.to_csv(path, index=False)


def test_prepare_data(tmp_path):
    """prepare_data doit découper 80 % / 20 % avec 9 caractéristiques."""
    csv = tmp_path / "data.csv"
    make_csv(csv)
    x_train, x_test, y_train, y_test = prepare_data(
        str(csv), str(tmp_path / "scaler.joblib")
    )
    assert x_train.shape == (80, 9)
    assert x_test.shape == (20, 9)
    assert len(y_train) == 80 and len(y_test) == 20


def test_train_and_evaluate(tmp_path):
    """Le modèle doit s'entraîner et retourner une accuracy entre 0 et 1."""
    csv = tmp_path / "data.csv"
    make_csv(csv)
    x_train, x_test, y_train, y_test = prepare_data(
        str(csv), str(tmp_path / "scaler.joblib")
    )
    model = train_model(x_train, y_train)
    assert isinstance(model, RandomForestClassifier)
    assert 0 <= evaluate_model(model, x_test, y_test) <= 1
