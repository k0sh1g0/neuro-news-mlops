"""Добавить датасет в уже существующие запуски MLflow (без переобучения).

Нужно, если запуски были созданы до появления логирования датасета.
Результат: у каждого запуска появляется запись в Datasets и CSV в артефактах.

    python -m src.log_dataset
"""
from __future__ import annotations

import mlflow
import mlflow.data
from mlflow.tracking import MlflowClient

from .config import DATA_DIR, EXPERIMENT_NAME, TRACKING_URI
from .data import load_dataset, split_dataset


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise SystemExit(f"Эксперимент '{EXPERIMENT_NAME}' не найден. Сначала запустите обучение.")

    runs = client.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"])
    if not runs:
        raise SystemExit("В эксперименте нет запусков.")

    df = load_dataset()
    df_train, _, _ = split_dataset(df)
    dataset = mlflow.data.from_pandas(df_train, name="lenta-news-v1", targets="label")
    csv_path = DATA_DIR / "news.csv"

    for run in runs:
        with mlflow.start_run(run_id=run.info.run_id):
            mlflow.log_input(dataset, context="training")
            if csv_path.exists():
                mlflow.log_artifact(str(csv_path), artifact_path="dataset")
        print(f"датасет добавлен в запуск {run.info.run_id[:8]} ({run.data.tags.get('mlflow.runName', '')})")

    print(f"\nГотово: {len(runs)} запусков обновлено. Обновите страницу MLflow UI (F5).")


if __name__ == "__main__":
    main()
