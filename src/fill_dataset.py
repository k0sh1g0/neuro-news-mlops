"""Заполнить evaluation-датасет 'news' в MLflow нашими записями.

Датасет создан вручную в UI (Datasets -> Create dataset) и был пустым.
Скрипт идемпотентен: если записи уже есть, ничего не делает.

    python -m src.fill_dataset
"""
from __future__ import annotations

import mlflow
import mlflow.genai.datasets as mlflow_datasets
import pandas as pd

from .config import DATASET_PATH, TRACKING_URI

DATASET_NAME = "news"


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    df = pd.read_csv(DATASET_PATH)

    found = mlflow_datasets.search_datasets(filter_string=f"name = '{DATASET_NAME}'")
    if not found:
        raise SystemExit(
            f"Датасет '{DATASET_NAME}' не найден. Создайте его в UI: Datasets -> Create dataset."
        )
    dataset = found[0]

    existing = dataset.to_df() if dataset.has_records else pd.DataFrame()
    if len(existing):
        print(f"В датасете '{DATASET_NAME}' уже {len(existing)} записей — ничего не меняю.")
        return

    records = [
        {"inputs": {"text": text}, "expectations": {"label": label}}
        for text, label in zip(df["text"], df["label"])
    ]
    dataset = dataset.merge_records(records)
    out = dataset.to_df()
    print(f"В датасет '{DATASET_NAME}' добавлено {len(out)} записей.")
    print(out.head(3).to_string())


if __name__ == "__main__":
    main()
