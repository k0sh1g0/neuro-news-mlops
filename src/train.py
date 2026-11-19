"""Обучение своей нейросети c логированием экспериментов в MLflow.

Задание №1:
  * 3-5 запусков с разными гиперпараметрами;
  * параметры, метрики по эпохам, артефакты (ROC, матрица ошибок, конфиг);
  * тег к запуску;
  * лучшая модель регистрируется в Model Registry и переводится в Staging.

Запуск:
    python -m src.train
Затем:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

import joblib
import matplotlib
import mlflow
import mlflow.data
import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import (  # noqa: E402
    DATA_DIR,
    EXPERIMENT_NAME,
    MODELS_DIR,
    RANDOM_SEED,
    REGISTERED_MODEL_NAME,
    REPORTS_DIR,
    TRACKING_URI,
)
from .data import load_dataset, split_dataset  # noqa: E402
from .model import NewsTopicModel, TopicMLP  # noqa: E402

# Пять конфигураций для подбора гиперпараметров.
CONFIGS: list[dict] = [
    {"lr": 1e-3, "hidden": 256, "dropout": 0.3, "epochs": 30, "batch_size": 32, "weight_decay": 1e-4},
    {"lr": 3e-4, "hidden": 256, "dropout": 0.3, "epochs": 40, "batch_size": 32, "weight_decay": 1e-4},
    {"lr": 3e-3, "hidden": 128, "dropout": 0.2, "epochs": 30, "batch_size": 64, "weight_decay": 1e-4},
    {"lr": 1e-3, "hidden": 512, "dropout": 0.5, "epochs": 35, "batch_size": 32, "weight_decay": 1e-3},
    {"lr": 1e-3, "hidden": 64, "dropout": 0.1, "epochs": 30, "batch_size": 16, "weight_decay": 0.0},
]

VECTORIZER_PARAMS = dict(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=2,
    max_features=30_000,
    sublinear_tf=True,
)


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_dense(matrix) -> np.ndarray:
    return np.asarray(matrix.todense(), dtype="float32")


def evaluate(model: TopicMLP, X: np.ndarray, y: np.ndarray) -> dict:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X))
        probs = torch.softmax(logits, dim=1).numpy()
        loss = nn.CrossEntropyLoss()(logits, torch.from_numpy(y)).item()
    preds = probs.argmax(axis=1)
    return {
        "loss": loss,
        "acc": accuracy_score(y, preds),
        "f1_macro": f1_score(y, preds, average="macro"),
        "roc_auc_ovr": roc_auc_score(
            label_binarize(y, classes=list(range(probs.shape[1]))),
            probs,
            average="macro",
            multi_class="ovr",
        ),
        "preds": preds,
        "probs": probs,
    }


def train_one(cfg: dict, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray):
    model = TopicMLP(Xtr.shape[1], cfg["hidden"], int(ytr.max()) + 1, cfg["dropout"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    loss_fn = nn.CrossEntropyLoss()

    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best = {"val_f1": -1.0, "state": None, "epoch": 0}
    patience, bad_epochs = 8, 0

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        total_loss = 0.0
        for start in range(0, len(perm), cfg["batch_size"]):
            idx = perm[start : start + cfg["batch_size"]]
            logits = model(Xtr_t[idx])
            loss = loss_fn(logits, ytr_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        train_loss = total_loss / len(Xtr_t)
        val = evaluate(model, Xva, yva)
        mlflow.log_metrics(
            {
                "train_loss": train_loss,
                "val_loss": val["loss"],
                "val_acc": val["acc"],
                "val_f1_macro": val["f1_macro"],
            },
            step=epoch,
        )

        if val["f1_macro"] > best["val_f1"]:
            best = {
                "val_f1": val["f1_macro"],
                "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "epoch": epoch,
            }
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  early stop на эпохе {epoch}")
                break

    model.load_state_dict(best["state"])
    return model, best["epoch"]


def plot_roc(y: np.ndarray, probs: np.ndarray, labels: list[str], path: Path) -> float:
    y_bin = label_binarize(y, classes=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(7, 6))
    aucs = []
    for i, label in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        auc_value = roc_auc_score(y_bin[:, i], probs[:, i])
        aucs.append(auc_value)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc_value:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC-кривые (macro AUC={np.mean(aucs):.3f})")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return float(np.mean(aucs))


def plot_confusion(y: np.ndarray, preds: np.ndarray, labels: list[str], path: Path) -> None:
    cm = confusion_matrix(y, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истина")
    ax.set_title("Матрица ошибок (test)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def set_stage(client: MlflowClient, version: str, stage: str = "Staging") -> None:
    """Перевести версию модели в стадию. В MLflow 3 стадии объявлены устаревшими,
    поэтому дополнительно проставляем алиас и тег."""
    try:
        client.transition_model_version_stage(
            name=REGISTERED_MODEL_NAME, version=version, stage=stage, archive_existing_versions=True
        )
        print(f"Версия {version} переведена в стадию {stage}")
    except Exception as exc:  # noqa: BLE001
        print(f"transition_model_version_stage недоступен ({exc}); ставлю алиас/тег")
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, stage.lower(), version)
    client.set_model_version_tag(REGISTERED_MODEL_NAME, version, "stage", stage)


def main() -> None:
    set_seed()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_dataset()
    df_train, df_val, df_test = split_dataset(df)
    labels = sorted(df["label"].unique().tolist())
    print(f"Датасет: {len(df)} примеров | train={len(df_train)} "
          f"val={len(df_val)} test={len(df_test)}")
    print(f"Классы: {labels}")

    vectorizer = TfidfVectorizer(**VECTORIZER_PARAMS)
    Xtr = to_dense(vectorizer.fit_transform(df_train["text"]))
    Xva = to_dense(vectorizer.transform(df_val["text"]))
    Xte = to_dense(vectorizer.transform(df_test["text"]))

    y_all = {name: np.array([labels.index(v) for v in part["label"]]) for name, part in
             {"train": df_train, "val": df_val, "test": df_test}.items()}
    X_all = {"train": Xtr, "val": Xva, "test": Xte}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    best = {"val_f1": -1.0, "run_id": None, "cfg": None, "state": None, "epoch": 0}

    for run_index, cfg in enumerate(CONFIGS, start=1):
        print(f"\n=== Запуск {run_index}/{len(CONFIGS)}: {cfg} ===")
        with mlflow.start_run(run_name=f"mlp-{run_index}-lr{cfg['lr']}-h{cfg['hidden']}") as run:
            mlflow.log_params({**cfg, "model": "TopicMLP", **VECTORIZER_PARAMS})
            mlflow.log_param("num_features", Xtr.shape[1])
            mlflow.log_param("train_size", len(df_train))
            mlflow.set_tags(
                {
                    "dataset": "lenta-news-v1",
                    "author": "student",
                    "framework": "pytorch",
                    "run_index": run_index,
                }
            )
            # Датасет в MLflow (вкладка Datasets) + сам CSV в артефактах.
            mlflow.log_input(
                mlflow.data.from_pandas(df_train, name="lenta-news-v1", targets="label"),
                context="training",
            )
            mlflow.log_artifact(str(DATA_DIR / "news.csv"), artifact_path="dataset")

            model, best_epoch = train_one(cfg, Xtr, y_all["train"], Xva, y_all["val"])

            val = evaluate(model, Xva, y_all["val"])
            test = evaluate(model, Xte, y_all["test"])
            mlflow.log_metrics(
                {
                    "test_acc": test["acc"],
                    "test_f1_macro": test["f1_macro"],
                    "test_roc_auc_ovr": test["roc_auc_ovr"],
                    "best_epoch": best_epoch,
                }
            )

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                roc_path = tmp_path / "roc_curve.png"
                macro_auc = plot_roc(y_all["test"], test["probs"], labels, roc_path)
                mlflow.log_metric("test_roc_auc_macro_plot", macro_auc)
                mlflow.log_artifact(str(roc_path), artifact_path="plots")

                cm_path = tmp_path / "confusion_matrix.png"
                plot_confusion(y_all["test"], test["preds"], labels, cm_path)
                mlflow.log_artifact(str(cm_path), artifact_path="plots")

                config_path = tmp_path / "config.json"
                config_path.write_text(
                    json.dumps({"hyperparameters": cfg, "vectorizer": VECTORIZER_PARAMS,
                                "labels": labels}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                mlflow.log_artifact(str(config_path))
                mlflow.log_text(
                    classification_report(
                        y_all["test"], test["preds"], target_names=labels, digits=4
                    ),
                    "classification_report.txt",
                )

            wrapper = NewsTopicModel(vectorizer, model.state_dict(), labels,
                                     cfg["hidden"], cfg["dropout"])
            example = pd.DataFrame({"text": [df_test["text"].iloc[0]]})
            prediction = wrapper.predict(None, example)
            signature = infer_signature(example, prediction)
            mlflow.pyfunc.log_model(
                name="model",
                python_model=wrapper,
                signature=signature,
                input_example=example,
                pip_requirements=["torch", "scikit-learn", "pandas", "numpy"],
            )

            results.append(
                {
                    "run_id": run.info.run_id,
                    "hidden": cfg["hidden"],
                    "lr": cfg["lr"],
                    "dropout": cfg["dropout"],
                    "best_epoch": best_epoch,
                    "val_f1": val["f1_macro"],
                    "test_acc": test["acc"],
                    "test_f1": test["f1_macro"],
                    "test_auc": test["roc_auc_ovr"],
                }
            )
            print(
                f"  val_f1={val['f1_macro']:.4f} test_acc={test['acc']:.4f} "
                f"test_f1={test['f1_macro']:.4f} auc={test['roc_auc_ovr']:.4f}"
            )

            if val["f1_macro"] > best["val_f1"]:
                best = {
                    "val_f1": val["f1_macro"],
                    "run_id": run.info.run_id,
                    "cfg": cfg,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                    "epoch": best_epoch,
                }

    # --- сводка по запускам ---
    summary = pd.DataFrame(results).sort_values("val_f1", ascending=False)
    print("\n=== Сводка (отсортировано по val_f1) ===")
    print(summary.to_string(index=False))
    summary.to_csv(REPORTS_DIR / "runs_summary.csv", index=False)

    # --- лучшая модель: регистрация и Staging ---
    print(f"\nЛучший запуск: {best['run_id']} (val_f1={best['val_f1']:.4f})")
    model_uri = f"runs:/{best['run_id']}/model"
    registered = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    client = MlflowClient()
    set_stage(client, registered.version, "Staging")
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME, registered.version,
        "metrics", json.dumps({k: round(v, 4) for k, v in summary.iloc[0].items()
                               if isinstance(v, float)}),
    )

    # --- локальные артефакты для агента (чтобы не зависеть от MLflow-сервера) ---
    best_model = TopicMLP(Xtr.shape[1], best["cfg"]["hidden"], len(labels), best["cfg"]["dropout"])
    best_model.load_state_dict(best["state"])
    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.joblib")
    torch.save(best_model.state_dict(), MODELS_DIR / "model.pt")
    (MODELS_DIR / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    (MODELS_DIR / "config.json").write_text(
        json.dumps(
            {
                "hidden": best["cfg"]["hidden"],
                "dropout": best["cfg"]["dropout"],
                "num_features": int(Xtr.shape[1]),
                "run_id": best["run_id"],
                "val_f1": best["val_f1"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Артефакты сохранены в {MODELS_DIR}")


if __name__ == "__main__":
    main()
