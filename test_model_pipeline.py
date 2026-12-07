"""Tests unitaires de model_pipeline.py."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def make_csv(path, n=100):
    """Crée un CSV factice au format Churn_Modelling."""
    rng = np.random.default_rng(0)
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


def prepare_model_data(tmp_path):
    """Prépare les données et retourne les chemins utiles."""
    csv_path = tmp_path / "data.csv"
    scaler_path = tmp_path / "scaler.joblib"
    make_csv(csv_path)
    data = prepare_data(str(csv_path), str(scaler_path))
    return data, scaler_path


def test_prepare_data_normal(tmp_path):
    data, scaler_path = prepare_model_data(tmp_path)
    x_train, x_test, y_train, y_test = data
    assert x_train.shape == (80, 9)
    assert x_test.shape == (20, 9)
    assert len(y_train) == 80
    assert len(y_test) == 20
    assert scaler_path.exists()


def test_prepare_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_data(str(tmp_path / "absent.csv"))


def test_train_model_normal(tmp_path):
    (x_train, _, y_train, _), _ = prepare_model_data(tmp_path)
    model = train_model(x_train, y_train)
    assert isinstance(model, RandomForestClassifier)


def test_train_model_empty_data():
    with pytest.raises(ValueError):
        train_model(np.empty((0, 9)), np.array([]))


def test_evaluate_model_normal(tmp_path):
    (x_train, x_test, y_train, y_test), _ = prepare_model_data(tmp_path)
    model = train_model(x_train, y_train)
    accuracy = evaluate_model(model, x_test, y_test)
    assert 0 <= accuracy <= 1


def test_evaluate_model_empty_data(tmp_path):
    (x_train, _, y_train, _), _ = prepare_model_data(tmp_path)
    model = train_model(x_train, y_train)
    with pytest.raises(ValueError):
        evaluate_model(model, np.empty((0, 9)), np.array([]))


def test_save_model_normal(tmp_path):
    model = RandomForestClassifier(n_estimators=2, random_state=0)
    path = tmp_path / "model.joblib"
    save_model(model, str(path))
    assert path.exists()


def test_save_model_invalid_path(tmp_path):
    model = RandomForestClassifier(n_estimators=2, random_state=0)
    path = tmp_path / "absent" / "model.joblib"
    with pytest.raises((FileNotFoundError, OSError)):
        save_model(model, str(path))


def test_load_model_normal(tmp_path):
    path = tmp_path / "model.joblib"
    model = RandomForestClassifier(n_estimators=2, random_state=0)
    joblib.dump(model, path)
    loaded = load_model(str(path))
    assert isinstance(loaded, RandomForestClassifier)


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))


def test_predict_normal(tmp_path):
    (x_train, _, y_train, _), scaler_path = prepare_model_data(tmp_path)
    model = train_model(x_train, y_train)
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)

    features = pd.DataFrame(
        [[600, 0, 35, 5, 50000, 2, 1, 1, 75000]],
        columns=[
            "CreditScore",
            "Gender",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "EstimatedSalary",
        ],
    )
    result = predict(
        features,
        model_path=str(model_path),
        scaler_path=str(scaler_path),
    )
    assert len(result) == 1
    assert result[0] in [0, 1]


def test_predict_wrong_number_of_features(tmp_path):
    (x_train, _, y_train, _), scaler_path = prepare_model_data(tmp_path)
    model = train_model(x_train, y_train)
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)

    features = pd.DataFrame([[600] * 8])
    with pytest.raises(ValueError):
        predict(
            features,
            model_path=str(model_path),
            scaler_path=str(scaler_path),
        )
