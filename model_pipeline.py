"""Pipeline ML modulaire - Prédiction du churn bancaire.
Utilise le fichier Churn_Modelling.csv."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def prepare_data(data_path="Churn_Modelling.csv", scaler_path="scaler.joblib"):
    """Charge le CSV, prétraite les données et les sépare en train/test."""
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)
    data = data.dropna()
    data["Gender"] = LabelEncoder().fit_transform(data["Gender"])

    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, scaler_path)

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Entraîne un RandomForestClassifier."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle et retourne l'accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge un modèle sauvegardé."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path="model.joblib", scaler_path="scaler.joblib"):
    """Prédit le churn (0 = reste, 1 = part) pour de nouveaux clients."""
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model.predict(scaler.transform(features))
