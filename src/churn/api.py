"""FastAPI application exposing the churn model."""
from fastapi import FastAPI, HTTPException

from churn.predict import load_artifact, predict_one
from churn.schemas import CustomerIn, PredictionOut
from fastapi.responses import RedirectResponse


app = FastAPI(title="Churn Prediction API", version="0.1.0")


@app.get("/health")
def health() -> dict:
    """Liveness check: is the process up and the model loadable?"""
    try:
        load_artifact()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model artifact not found")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOut)
def predict(customer: CustomerIn) -> PredictionOut:
    return PredictionOut(**predict_one(customer.model_dump()))

@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")