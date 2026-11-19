"""REST API над моделью из MLflow Model Registry.

Запуск:
    python -m src.api                 # http://127.0.0.1:8000/docs
    python -m src.api --port 8080

Эндпоинты:
    GET  /health   — проверка живости
    GET  /labels   — список классов
    POST /predict  — классификация одного или нескольких текстов

Модель берётся из реестра по алиасу `staging`. Переопределить:
    $env:MODEL_URI = "models:/news-topic-classifier/2"
"""
from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager

import mlflow.pyfunc
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import REGISTERED_MODEL_NAME, TRACKING_URI

MODEL_URI = os.getenv("MODEL_URI") or f"models:/{REGISTERED_MODEL_NAME}@staging"

_model = None


def get_model():
    global _model
    if _model is None:
        mlflow.set_tracking_uri(TRACKING_URI)
        _model = mlflow.pyfunc.load_model(MODEL_URI)
    return _model


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Грузим модель на старте, чтобы первый запрос не ждал импорт torch.
    get_model()
    yield


app = FastAPI(
    title="News Topic Classifier API",
    description="Своя нейросеть (TF-IDF + MLP) из MLflow Model Registry.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str | list[str] = Field(..., description="Текст новости или список текстов")


class Prediction(BaseModel):
    label: str
    confidence: float
    top3: list[dict]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_uri": MODEL_URI}


@app.get("/labels")
def labels() -> dict:
    inner = get_model().unwrap_python_model()
    return {"labels": inner.labels}


@app.post("/predict", response_model=list[Prediction])
def predict(request: PredictRequest) -> list[Prediction]:
    texts = [request.text] if isinstance(request.text, str) else list(request.text)
    texts = [t.strip() for t in texts if str(t).strip()]
    if not texts:
        raise HTTPException(status_code=422, detail="Пустой текст")

    model = get_model()
    inner = model.unwrap_python_model()
    probs = inner.predict_proba(texts)

    result: list[Prediction] = []
    for row in probs:
        order = row.argsort()[::-1][:3]
        result.append(
            Prediction(
                label=inner.labels[int(order[0])],
                confidence=round(float(row[order[0]]), 4),
                top3=[
                    {"label": inner.labels[int(i)], "confidence": round(float(row[i]), 4)}
                    for i in order
                ],
            )
        )
    return result


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
