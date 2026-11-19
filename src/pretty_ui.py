"""Привести MLflow UI в читаемый вид: понятные имена запусков, теги, описание эксперимента."""
from __future__ import annotations

import mlflow
from mlflow.tracking import MlflowClient

from .config import EXPERIMENT_NAME, TRACKING_URI

DESCRIPTION = """Классификация тем новостей Lenta.ru (6 классов).

Датасет: 1196 заголовков + лидер-абзацев, собран из RSS (src/collect_data.py), версионируется DVC.
Модель: TF-IDF (word 1-2gram, 30k признаков) + MLP (2 линейных слоя, логиты без softmax).
5 запусков с разными гиперпараметрами; лучший по val_f1_macro зарегистрирован в реестре
как news-topic-classifier, версия 1 в стадии Staging (алиас staging).

Как смотреть:
  1. Training runs -> колонка test_f1_macro (сортировка) -> верхний запуск = победитель.
  2. Внутри запуска: Parameters (гиперпараметры), Metrics (кривые), Artifacts (графики, отчёт, config.json, dataset/news.csv).
  3. Models (слева вверху) -> news-topic-classifier -> Version 1 -> Stage = Staging.
"""


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT_NAME)
    client.set_experiment_tag(exp.experiment_id, "mlflow.note.content", DESCRIPTION)

    runs = client.search_runs(
        [exp.experiment_id], order_by=["metrics.val_f1_macro DESC"], max_results=100
    )
    for i, r in enumerate(runs, start=1):
        p = r.data.params
        val = r.data.metrics.get("val_f1_macro", 0.0)
        mark = "ЛУЧШИЙ " if i == 1 else ""
        name = (
            f"{i:02d} | {mark}val={val:.4f} | lr={p.get('lr')} | "
            f"h={p.get('hidden')} | drop={p.get('dropout')}"
        )
        client.set_tag(r.info.run_id, "mlflow.runName", name)
        client.set_tag(r.info.run_id, "rank", str(i))
        client.set_tag(r.info.run_id, "dataset", "lenta-news-v1")
        client.set_tag(r.info.run_id, "model_type", "TF-IDF + MLP")
        client.set_tag(r.info.run_id, "task", "topic-classification")
        client.set_tag(r.info.run_id, "author", "student")
        if i == 1:
            client.set_tag(r.info.run_id, "best_model", "true")
        print(f"{r.info.run_id[:8]}  {name}")

    print("Готово. Обновите страницу MLflow (F5).")


if __name__ == "__main__":
    main()
