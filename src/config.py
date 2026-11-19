"""Единая конфигурация проекта «своя ИИ на кастомном датасете»."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

DATASET_PATH = DATA_DIR / "news.csv"
RAW_DATASET_PATH = RAW_DIR / "news_raw.csv"

MLFLOW_DB = ROOT / "mlflow.db"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "news-topic-classifier"
REGISTERED_MODEL_NAME = "news-topic-classifier"

# Рубрики Lenta.ru, из которых собирается кастомный датасет.
# Метка = рубрика сайта, размечать вручную не нужно.
RUBRICS: dict[str, str] = {
    "sport": "https://lenta.ru/rss/news/sport",
    "science": "https://lenta.ru/rss/news/science",
    "culture": "https://lenta.ru/rss/news/culture",
    "economics": "https://lenta.ru/rss/news/economics",
    "media": "https://lenta.ru/rss/news/media",
    "travel": "https://lenta.ru/rss/news/travel",
}

RUBRIC_TITLES = {
    "sport": "Спорт",
    "science": "Наука и техника",
    "culture": "Культура",
    "economics": "Экономика",
    "media": "Интернет и СМИ",
    "travel": "Путешествия",
}

MAX_ITEMS_PER_RUBRIC = 200
MIN_TEXT_LEN = 40

RANDOM_SEED = 42
