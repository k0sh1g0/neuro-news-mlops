"""Оценка retrieval: какой retriever точнее на свежих новостях из news.db.

Скрипт берёт реальные новости из базы и задаёт запросы, сформулированные так,
как их задаёт пользователь (вопросы, а не точные слова из текста). Для каждого
запроса считается:
  * hit@k — попал ли в топ-k хотя бы один документ нужной рубрики (или с
    ключевым словом в тексте),
  * среднее сходство найденных документов.

Запуск (из корня):
    python scripts/eval_retrieval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.embeddings import HashingEmbedder  # noqa: E402
from src.news_store import connect, query, search_scored  # noqa: E402
from src.rag import _keywords_in_text  # noqa: E402

# Запрос → (рубрика-цель, ключевые слова, которыми должен быть размечен релевантный документ)
QUERIES = [
    ("что там по спорту", "sport", []),
    ("что в политике", "politics", []),
    ("что нового в науке", "science", []),
    ("что в экономике", "economics", []),
    ("новости культуры", "culture", []),
    ("Трамп", None, ["трамп"]),
    ("хоккей", None, ["хокке"]),
    ("выборы", None, ["выбор"]),
    ("Манчестер Юнайтед", None, ["манчестер"]),
    ("Нобелевская премия", None, ["нобелев"]),
    ("курс доллара", None, ["доллар"]),
]


def evaluate(k: int = 6) -> dict:
    conn = connect()
    emb = HashingEmbedder()
    docs = query(conn, keep_days=3, limit=300)
    corpus = [f"{d['title']} {d['text']}" for d in docs]
    matrix = emb.embed(corpus)

    results = {"tfidf": {"hits": 0, "total": 0, "scores": []},
               "embedding": {"hits": 0, "total": 0, "scores": []}}
    for text, rubric, kws in QUERIES:
        # --- TF-IDF (как в news_store.search_scored)
        tf = search_scored(conn, text, rubric=rubric, keep_days=3, limit=k, min_score=0.05)
        tf_ok = [d for d in tf if (rubric and d["rubric"] == rubric) or (kws and _keywords_in_text(kws, d))]
        results["tfidf"]["hits"] += bool(tf_ok)
        results["tfidf"]["total"] += 1
        results["tfidf"]["scores"].append(sum(d.get("score", 0) for d in tf_ok) / len(tf_ok) if tf_ok else 0)

        # --- эмбеддинги: косинус по всем документам (или внутри рубрики)
        pool = [i for i, d in enumerate(docs) if (not rubric or d["rubric"] == rubric)]
        if not pool:
            results["embedding"]["total"] += 1
            results["embedding"]["scores"].append(0)
            continue
        import numpy as np

        qv = emb.embed([text])[0]
        sc = emb.similarity(qv, matrix[pool])
        order = np.argsort(sc)[::-1][:k]
        emb_hits = [docs[pool[i]] for i in order]
        emb_ok = [d for d in emb_hits
                  if (rubric and d["rubric"] == rubric)
                  or (kws and _keywords_in_text(kws, d))
                  or float(sc[order[0]]) >= 0.3]
        results["embedding"]["hits"] += bool(emb_ok)
        results["embedding"]["total"] += 1
        results["embedding"]["scores"].append(float(sc[order[0]]))
    conn.close()
    return results


def main() -> None:
    res = evaluate()
    print("Retrieval на свежих новостях (top-6):\n")
    print(f"{'retriever':12s} {'hit@6':>8s} {'mean score':>12s}")
    for name in ("tfidf", "embedding"):
        r = res[name]
        mean = sum(r["scores"]) / max(len(r["scores"]), 1)
        print(f"{name:12s} {r['hits']}/{r['total']:<6d} {mean:12.3f}")


if __name__ == "__main__":
    main()
