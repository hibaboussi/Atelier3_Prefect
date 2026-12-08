from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle et le scaler une seule fois au démarrage."""
    app.state.model = joblib.load(BASE_DIR / "model.joblib")
    app.state.scaler = joblib.load(BASE_DIR / "scaler.joblib")
    yield


app = FastAPI(
    title="Bank Customer Churn Prediction API",
    description="API de prédiction du départ des clients bancaires",
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerData(BaseModel):
    CreditScore: int = Field(ge=300, le=900)
    Gender: int = Field(ge=0, le=1)
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=0, le=10)
    Balance: float = Field(ge=0, le=250000)
    NumOfProducts: int = Field(ge=1, le=4)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0, le=200000)


@app.get("/")
def home():
    return {"message": "Bienvenue dans l'API de prédiction du churn"}


@app.post("/predict")
def predict_customer(customer: CustomerData):
    try:
        features = [
            [
                customer.CreditScore,
                customer.Gender,
                customer.Age,
                customer.Tenure,
                customer.Balance,
                customer.NumOfProducts,
                customer.HasCrCard,
                customer.IsActiveMember,
                customer.EstimatedSalary,
            ]
        ]

        model = app.state.model
        scaler = app.state.scaler

        result = model.predict(scaler.transform(features))
        prediction = int(result[0])

        if prediction == 1:
            message = "Le client risque de quitter la banque"
        else:
            message = "Le client devrait rester dans la banque"

        return {"prediction": prediction, "message": message}

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction : {str(error)}",
        ) from error
