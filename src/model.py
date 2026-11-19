"""Архитектура своей нейросети и обёртка для MLflow Model Registry."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:  # чтобы модуль импортировался и без mlflow (тесты агентов)
    from mlflow.pyfunc import PythonModel as _PythonModel
except Exception:  # noqa: BLE001
    class _PythonModel:  # pragma: no cover
        pass


class TopicMLP(nn.Module):
    """Двухслойный MLP-классификатор тем новостей.

    На выходе — логиты (без softmax): CrossEntropyLoss в PyTorch
    сам внутри применяет log_softmax + NLL, поэтому softmax здесь
    делать нельзя.
    """

    def __init__(self, in_features: int, hidden: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # logits
        return self.net(x)


class NewsTopicModel(_PythonModel):
    """Обёртка «векторизатор + нейросеть» для логирования в MLflow pyfunc.

    Наследование от mlflow.pyfunc.PythonModel подключается в train.py,
    чтобы модуль можно было импортировать и без установленного mlflow
    (например, в лёгких тестах агентов).
    """

    def __init__(self, vectorizer, state_dict: dict, labels: list[str], hidden: int, dropout: float):
        self.vectorizer = vectorizer
        self.state_dict = state_dict
        self.labels = list(labels)
        self.hidden = hidden
        self.dropout = dropout
        self._model: TopicMLP | None = None

    def _build(self) -> TopicMLP:
        if self._model is None:
            in_features = self.state_dict["net.0.weight"].shape[1]
            model = TopicMLP(in_features, self.hidden, len(self.labels), self.dropout)
            model.load_state_dict(self.state_dict)
            model.eval()
            self._model = model
        return self._model

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        model = self._build()
        X = self.vectorizer.transform(texts).toarray().astype("float32")
        with torch.no_grad():
            logits = model(torch.from_numpy(X))
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, context: object, model_input: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:  # noqa: ARG002
        if isinstance(model_input, pd.DataFrame):
            texts = model_input["text"].astype(str).tolist()
        elif isinstance(model_input, dict):
            texts = [str(t) for t in model_input["text"]]
        else:
            texts = [str(t) for t in model_input]
        probs = self.predict_proba(texts)
        idx = probs.argmax(axis=1)
        return pd.DataFrame(
            {
                "label": [self.labels[i] for i in idx],
                "confidence": probs.max(axis=1).round(4),
            }
        )