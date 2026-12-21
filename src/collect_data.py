"""Сбор кастомного датасета новостей Lenta.ru.

Скрипт скачивает RSS-ленты шести рубрик и приводит первую пару абзацев
каждой статьи. Метка класса — название рубрики (разметка не требуется).

Запуск:
    python -m src.collect_data
"""
from __future__ import annotations

import concurrent.futures as futures
import html
import re
import sys
import time
import urllib.request
from typing import Iterable

import pandas as pd

from .config import (
    MAX_ITEMS_PER_RUBRIC,
    MIN_TEXT_LEN,
    RAW_DATASET_PATH,
    RAW_DIR,
    RUBRICS,
    DATASET_PATH,
)

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NeuroCourseBot/1.0"
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def fetch(url: str, timeout: int = 25, retries: int = 3) -> str:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", "ignore")
        except Exception as exc:  # noqa: BLE001 - нужен именно «попробовать ещё»
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Не удалось скачать {url}: {last_error}")


def clean_text(raw: str) -> str:
    text = raw or ""
    text = text.replace("<![CDATA[", " ").replace("]]>", " ")
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = TAG_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def parse_rss_items(xml: str) -> list[dict[str, str]]:
    """Разобрать RSS без внешних зависимостей.

    Достаёт title/link/pubDate/category/description. Содержимое полей может быть
    в CDATA или закодировано HTML-сущностями — всё приводится к чистому тексту.
    """
    items: list[dict[str, str]] = []
    for block in re.findall(r"<item>(.*?)</item>", xml, flags=re.DOTALL):
        title = re.search(r"<title>(.*?)</title>", block, flags=re.DOTALL)
        link = re.search(r"<link>(.*?)</link>", block, flags=re.DOTALL)
        date = re.search(r"<pubDate>(.*?)</pubDate>", block, flags=re.DOTALL)
        if not title or not link:
            continue
        category = re.search(r"<category>(.*?)</category>", block, flags=re.DOTALL)
        desc = re.search(r"<description>(.*?)</description>", block, flags=re.DOTALL)
        entry = {
            "title": clean_text(title.group(1)),
            "link": clean_text(link.group(1)),
            "published": clean_text(date.group(1)) if date else "",
            "category": clean_text(category.group(1)) if category else "",
            "description": clean_text(desc.group(1)) if desc else "",
        }
        items.append(entry)
    return items


LEAD_P_RE = re.compile(
    r'<p[^>]*class="[^"]*topic-body__content-text[^"]*"[^>]*>(.*?)</p>',
    flags=re.DOTALL,
)


def extract_lead(article_html: str, max_paragraphs: int = 2, max_chars: int = 600) -> str:
    paragraphs = [clean_text(p) for p in LEAD_P_RE.findall(article_html)]
    paragraphs = [p for p in paragraphs if len(p) > 30]
    lead = " ".join(paragraphs[:max_paragraphs])
    return lead[:max_chars]


def collect_rubric(label: str, url: str) -> list[dict[str, str]]:
    xml = fetch(url)
    items = parse_rss_items(xml)[:MAX_ITEMS_PER_RUBRIC]

    def enrich(item: dict[str, str]) -> dict[str, str] | None:
        try:
            article = fetch(item["link"], timeout=20, retries=2)
            lead = extract_lead(article)
        except Exception:  # noqa: BLE001 - статья могла удалиться
            lead = ""
        text = clean_text(f"{item['title']}. {lead}" if lead else item["title"])
        if len(text) < MIN_TEXT_LEN:
            return None
        return {
            "text": text,
            "title": item["title"],
            "label": label,
            "link": item["link"],
            "published": item["published"],
            "source": "lenta.ru",
        }

    with futures.ThreadPoolExecutor(max_workers=8) as pool:
        rows = [r for r in pool.map(enrich, items) if r]
    print(f"[{label}] RSS: {len(items)}, после очистки: {len(rows)}", file=sys.stderr)
    return rows


def collect_all(rubrics: dict[str, str] = RUBRICS) -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for label, url in rubrics.items():
        rows.extend(collect_rubric(label, url))

    df = pd.DataFrame(rows)
    # Убираем дубли: одна статья могла попасть в несколько рубрик.
    df = df.drop_duplicates(subset=["link"]).reset_index(drop=True)
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
    df.insert(0, "id", range(1, len(df) + 1))
    return df


def main() -> None:
    df = collect_all()
    df.to_csv(RAW_DATASET_PATH, index=False, encoding="utf-8")
    df[["id", "text", "label"]].to_csv(DATASET_PATH, index=False, encoding="utf-8")
    counts = df["label"].value_counts().to_dict()
    print(f"Готово: {len(df)} примеров -> {DATASET_PATH}")
    print(f"Распределение классов: {counts}")


if __name__ == "__main__":
    main()
