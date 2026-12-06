"""Pipeline Prefect : automatisation du projet ML (churn)."""

import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, task, get_run_logger

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)

# Seuls ces fichiers sont analysés (qualité / sécurité) : plus rapide
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
TEST_FILE = "test_model_pipeline.py"

TEST_CODE = '''"""Tests unitaires de model_pipeline.py"""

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
'''


def run_cmd(cmd, check=True):
    """Exécute une commande shell, affiche la sortie et retourne le code."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(  # nosec B603
        cmd, capture_output=True, text=True, check=False
    )
    for line in (result.stdout + result.stderr).splitlines():
        logger.info(line)
    if check and result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")
    return result.returncode


# ---------------------------------------------------------------- TASKS
@task(name="install_dependencies")
def install_dependencies():
    """Installe les dépendances depuis requirements.txt."""
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="format_code")
def format_code():
    """Formate le code avec black."""
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="quality_code")
def quality_code():
    """Vérifie la qualité du code avec flake8 (avertissement seulement)."""
    code = run_cmd(
        [sys.executable, "-m", "flake8", "--max-line-length=100", *FILES],
        check=False,
    )
    if code != 0:
        get_run_logger().warning("flake8 a trouvé des problèmes de qualité")


@task(name="security_code")
def security_code():
    """Analyse la sécurité du code avec bandit (avertissement seulement)."""
    code = run_cmd([sys.executable, "-m", "bandit", "-q", *FILES], check=False)
    if code != 0:
        get_run_logger().warning("bandit a trouvé des problèmes de sécurité")


@task(name="unit_tests")
def unit_tests():
    """Crée un exemple de test unitaire (s'il n'existe pas) puis lance pytest."""
    if not Path(TEST_FILE).exists():
        Path(TEST_FILE).write_text(TEST_CODE, encoding="utf-8")
        get_run_logger().info("Fichier %s créé", TEST_FILE)
    run_cmd([sys.executable, "-m", "pytest", "-q", TEST_FILE])


@task(name="prepare_data")
def prepare_task():
    """Charge et prétraite les données."""
    return prepare_data()


@task(name="train_model")
def train_task(x_train, y_train):
    """Entraîne le modèle."""
    return train_model(x_train, y_train)


@task(name="save_model")
def save_task(model):
    """Sauvegarde le modèle."""
    save_model(model)


@task(name="load_model")
def load_task():
    """Charge le modèle sauvegardé."""
    return load_model()


@task(name="evaluate_model")
def evaluate_task(model, x_test, y_test):
    """Évalue le modèle."""
    return evaluate_model(model, x_test, y_test)


@task(name="predict")
def predict_task():
    """Prédit le churn pour un client exemple."""
    sample = [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]]
    result = predict(sample)
    get_run_logger().info("Prédiction (1 = churn, 0 = reste) : %s", result)
    return result


# ---------------------------------------------------------------- FLOWS
@flow(name="install")
def install_flow():
    """Flow : installation des dépendances."""
    install_dependencies()


@flow(name="code")
def code_flow():
    """Flow : formatage, qualité, sécurité et tests unitaires."""
    install_dependencies()
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="train")
def train_flow():
    """Flow : préparation des données + entraînement + sauvegarde."""
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Flow : chargement du modèle + évaluation."""
    x_train, x_test, y_train, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    """Flow : prédiction avec le modèle sauvegardé."""
    predict_task()


@flow(name="all")
def all_flow():
    """Flow complet : code -> préparation -> entraînement -> sauvegarde -> évaluation."""
    code_flow()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    evaluate_task(model, x_test, y_test)


@flow(name="api")
def api_flow():
    """Flow : démarrage de l'API FastAPI avec Uvicorn."""
    get_run_logger().info("Démarrage de l'API FastAPI sur le port 8000")

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        check=True,
    )


FLOWS = {
    "all": all_flow,
    "api": api_flow,
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
