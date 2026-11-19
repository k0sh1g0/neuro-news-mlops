"""Сравнение классических алгоритмов с нашей нейросетью (2 слоя).

Повторяет пункт из курса: обучить на бинарном/многоклассовом датасете,
построить ROC-кривые, сравнить с нейросетью.

Запуск:
    python -m src.baselines
"""
from __future__ import annotations

import json

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import label_binarize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import EXPERIMENT_NAME, MODELS_DIR, REPORTS_DIR, TRACKING_URI  # noqa: E402
from .data import load_dataset, split_dataset  # noqa: E402
from .model import TopicMLP  # noqa: E402
from .train import VECTORIZER_PARAMS, to_dense  # noqa: E402

CLASSIFIERS = {
    "LogisticRegression": lambda: LogisticRegression(max_iter=1000, C=5.0),
    "LinearSVC": lambda: LinearSVC(C=1.0),
    "DecisionTree": lambda: DecisionTreeClassifier(max_depth=40, random_state=42),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    "ComplementNB": lambda: ComplementNB(),
}


def scores(clf, X) -> np.ndarray:
    """Вероятности или нормированные decision_function — для ROC."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    decision = clf.decision_function(X)
    if decision.ndim == 1:
        decision = np.vstack([-decision, decision]).T
    decision = decision - decision.min(axis=1, keepdims=True)
    return decision / (decision.max(axis=1, keepdims=True) + 1e-9)


def load_neural_network() -> TopicMLP:
    cfg = json.loads((MODELS_DIR / "config.json").read_text(encoding="utf-8"))
    model = TopicMLP(cfg["num_features"], cfg["hidden"], len(cfg_labels()), cfg["dropout"])
    model.load_state_dict(torch.load(MODELS_DIR / "model.pt", map_location="cpu"))
    model.eval()
    return model


def cfg_labels() -> list[str]:
    return json.loads((MODELS_DIR / "labels.json").read_text(encoding="utf-8"))


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_dataset()
    train, val, test = split_dataset(df)
    labels = sorted(df["label"].unique().tolist())
    ytr = np.array([labels.index(v) for v in train["label"]])
    yva = np.array([labels.index(v) for v in val["label"]])
    yte = np.array([labels.index(v) for v in test["label"]])

    vectorizer = TfidfVectorizer(**VECTORIZER_PARAMS)
    Xtr = vectorizer.fit_transform(train["text"])
    Xva = vectorizer.transform(val["text"])
    Xte = vectorizer.transform(test["text"])

    y_bin = label_binarize(yte, classes=list(range(len(labels))))
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    rows = []

    nn = load_neural_network()
    with torch.no_grad():
        nn_logits = nn(torch.from_numpy(to_dense(Xte)))
        nn_probs = torch.softmax(nn_logits, dim=1).numpy()
    nn_preds = nn_probs.argmax(axis=1)
    rows.append(
        {
            "model": "MLP (наша нейросеть, 2 слоя)",
            "accuracy": accuracy_score(yte, nn_preds),
            "f1_macro": f1_score(yte, nn_preds, average="macro"),
            "roc_auc_ovr": roc_auc_score(y_bin, nn_probs, average="macro", multi_class="ovr"),
        }
    )
    # Кривая для нейросети: усредняем по классам.
    aucs = [roc_auc_score(y_bin[:, i], nn_probs[:, i]) for i in range(len(labels))]
    curves["MLP (наша нейросеть)"] = (*(_macro_curve(y_bin, nn_probs, len(labels))), float(np.mean(aucs)))

    for name, factory in CLASSIFIERS.items():
        clf = factory()
        clf.fit(Xtr, ytr)
        preds = clf.predict(Xte)
        probs = scores(clf, Xte)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(yte, preds),
                "f1_macro": f1_score(yte, preds, average="macro"),
                "roc_auc_ovr": roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"),
            }
        )
        aucs = [roc_auc_score(y_bin[:, i], probs[:, i]) for i in range(len(labels))]
        curves[name] = (*(_macro_curve(y_bin, probs, len(labels))), float(np.mean(aucs)))

    report = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    print(report.to_string(index=False))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORTS_DIR / "baselines_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 7))
    for name, (fpr, tpr, auc_value) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (macro AUC={auc_value:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Сравнение классических моделей и нейросети (ROC, OvR macro)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    plot_path = REPORTS_DIR / "baselines_roc.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    with mlflow.start_run(run_name="baselines-vs-mlp"):
        mlflow.set_tags({"kind": "comparison", "dataset": "lenta-news-v1"})
        for _, row in report.iterrows():
            key = row["model"].split(" (")[0].replace(" ", "_")
            mlflow.log_metric(f"{key}_test_acc", float(row["accuracy"]))
            mlflow.log_metric(f"{key}_test_f1", float(row["f1_macro"]))
        mlflow.log_artifact(str(plot_path))
        mlflow.log_artifact(str(REPORTS_DIR / "baselines_comparison.csv"))
    print(f"График сохранён: {plot_path}")


def _macro_curve(y_bin: np.ndarray, probs: np.ndarray, n_classes: int):
    """Усреднённая (macro) ROC-кривая по всем классам."""
    grid = np.linspace(0, 1, 200)
    tprs = []
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        tprs.append(np.interp(grid, fpr, tpr))
    return grid, np.mean(tprs, axis=0)


if __name__ == "__main__":
    main()