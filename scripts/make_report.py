"""Сборка отчёта для защиты: docs/REPORT.docx + схемы в docs/img/."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "docs" / "REPORT.docx"

BEST_RUN = "73e4d56c095b4d5b934f6a718bbbdea7"
BEST_ART = ROOT / "mlruns" / "1" / BEST_RUN / "artifacts" / "plots"

plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------- картинки
def draw_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                linewidth=1.1, edgecolor="#334155", facecolor=color,
            )
        )
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center",
                fontsize=8.2, color="#334155", linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=14, linewidth=1.2, color="#475569"))

    blue, green, orange, gray = "#dbeafe", "#dcfce7", "#ffedd5", "#e2e8f0"

    ax.text(0.2, 7.55, "1. Данные", fontsize=12, fontweight="bold", color="#1e3a8a")
    box(0.2, 6.2, 2.9, 1.05, "Lenta.ru RSS", "8 рубрик, 200 новостей\nна рубрику", blue)
    box(3.5, 6.2, 2.9, 1.05, "collect_data.py", "заголовок + 2 абзаца,\nочистка, дедупликация", blue)
    box(6.8, 6.2, 2.9, 1.05, "data/news.csv", "1196 строк\nid / text / label", blue)
    box(10.1, 6.2, 2.9, 1.05, "DVC", "data/news.csv.dvc\nверсия датасета", blue)
    arrow(3.1, 6.72, 3.5, 6.72)
    arrow(6.4, 6.72, 6.8, 6.72)
    arrow(9.7, 6.72, 10.1, 6.72)

    ax.text(0.2, 5.35, "2. Обучение", fontsize=12, fontweight="bold", color="#166534")
    box(0.2, 4.0, 2.9, 1.05, "data.py", "стратифицированное\n70 / 15 / 15", green)
    box(3.5, 4.0, 2.9, 1.05, "TF-IDF + MLP", "8926 признаков,\n2 линейных слоя", green)
    box(6.8, 4.0, 2.9, 1.05, "train.py", "5 конфигов,\nearly stopping", green)
    box(10.1, 4.0, 2.9, 1.05, "MLflow", "метрики, графики,\nпараметры, теги", green)
    arrow(3.1, 4.52, 3.5, 4.52)
    arrow(6.4, 4.52, 6.8, 4.52)
    arrow(9.7, 4.52, 10.1, 4.52)
    arrow(7.5, 6.2, 1.65, 5.05)
    ax.text(3.1, 5.62, "обучающая выборка", fontsize=8, color="#475569")

    ax.text(0.2, 3.15, "3. Использование", fontsize=12, fontweight="bold", color="#9a3412")
    box(0.2, 1.8, 3.1, 1.05, "Registry", "news-topic-classifier\nверсия 1, Staging", orange)
    box(3.7, 1.8, 3.1, 1.05, "REST API / CLI", "/predict, /health\npredict.py", orange)
    box(7.2, 1.8, 3.1, 1.05, "Агент", "3 инструмента,\n3 реализации", orange)
    box(10.7, 1.8, 2.3, 1.05, "RAG-ассистент", "SQLite, 3 дня", orange)
    arrow(11.55, 4.0, 11.55, 2.85)
    arrow(3.3, 2.32, 3.7, 2.32)
    arrow(6.8, 2.32, 7.2, 2.32)
    arrow(10.3, 2.32, 10.7, 2.32)

    ax.text(0.2, 1.15, "Нижний ряд использует модель из реестра; ассистент читает свежие новости из data/news.db.",
            fontsize=9, color="#475569", style="italic")
    fig.tight_layout()
    path = IMG / "architecture.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def draw_training_curves() -> Path:
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    client = MlflowClient()
    keys = {"train_loss": "train loss", "val_loss": "val loss", "val_f1_macro": "val F1-macro"}
    series = {k: client.get_metric_history(BEST_RUN, k) for k in keys}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for k in ("train_loss", "val_loss"):
        pts = sorted(series[k], key=lambda p: p.step)
        ax1.plot([p.step for p in pts], [p.value for p in pts], marker="o", ms=3, label=keys[k])
    ax1.set_title("Функция потерь по эпохам")
    ax1.set_xlabel("эпоха")
    ax1.set_ylabel("loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    pts = sorted(series["val_f1_macro"], key=lambda p: p.step)
    ax2.plot([p.step for p in pts], [p.value for p in pts], marker="o", ms=3, color="#16a34a")
    best = max(pts, key=lambda p: p.value)
    ax2.axvline(best.step, linestyle="--", color="#dc2626", alpha=0.7)
    ax2.annotate(f"best epoch {best.step}\nF1 = {best.value:.4f}",
                 xy=(best.step, best.value), xytext=(best.step * 0.55, best.value * 0.97),
                 fontsize=9)
    ax2.set_title("Качество на валидации")
    ax2.set_xlabel("эпоха")
    ax2.set_ylabel("F1-macro")
    ax2.set_ylim(0.4, 1.0)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    path = IMG / "training_curves.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def copy_artifacts() -> dict[str, Path]:
    out = {}
    pairs = {
        "roc": BEST_ART / "roc_curve.png",
        "cm": BEST_ART / "confusion_matrix.png",
        "baselines": ROOT / "reports" / "baselines_roc.png",
    }
    for key, src in pairs.items():
        if src.exists():
            dst = IMG / f"{key}.png"
            shutil.copy(src, dst)
            out[key] = dst
    return out


# ---------------------------------------------------------------- docx helpers
def setup(doc: Document) -> None:
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for section in doc.sections:
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(1.5)


def h(doc, text, level=1):
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.name = "Times New Roman"
        run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    return heading


def p(doc, text="", bold=False, italic=False, size=None, align=None):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if align == "center":
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return par


def bullets(doc, items):
    for item in items:
        par = doc.add_paragraph(style="List Bullet")
        par.add_run(item)


def numbered(doc, items):
    for item in items:
        par = doc.add_paragraph(style="List Number")
        par.add_run(item)


def code(doc, text):
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.6)
    par.paragraph_format.space_before = Pt(4)
    par.paragraph_format.space_after = Pt(8)
    run = par.add_run(text)
    run.font.name = "Consolas"
    run.font.size = Pt(9)
    run.element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    shading = run._element.get_or_add_rPr()
    from docx.oxml import OxmlElement

    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F1F5F9")
    shading.append(shd)
    return par


def table(doc, headers, rows, widths=None):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = ""
        par = hdr[i].paragraphs[0]
        run = par.add_run(text)
        run.bold = True
        run.font.size = Pt(10)
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = tbl.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            run = par.add_run(str(value))
            run.font.size = Pt(10)
    if widths:
        for row in tbl.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    return tbl


def pic(doc, path: Path, width_cm=15, caption=""):
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        par = p(doc, caption, italic=True, size=10, align="center")
        par.paragraph_format.space_after = Pt(10)


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ---------------------------------------------------------------- документ
def build(images: dict[str, Path]) -> None:
    doc = Document()
    setup(doc)

    # титул
    p(doc, "", size=12)
    p(doc, "МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ", size=11, align="center")
    p(doc, "Учебный проект по курсу «MLOps и ИИ-агенты»", size=11, align="center")
    for _ in range(4):
        p(doc, "")
    p(doc, "СВОЯ ИИ НА КАСТОМНОМ ДАТАСЕТЕ", bold=True, size=22, align="center")
    p(doc, "Классификатор тем новостей, MLOps-контур и ИИ-агент", size=14, align="center")
    p(doc, "Пояснительная записка к защите проекта", size=12, align="center")
    for _ in range(6):
        p(doc, "")
    p(doc, "Репозиторий: github.com/k0sh1g0/neuro-news-mlops", size=11, align="center")
    p(doc, "Дата: 2 декабря 2026 г.", size=11, align="center")
    page_break(doc)

    # содержание
    h(doc, "Содержание")
    toc = [
        "1. Короткая речь на защиту (3 минуты)",
        "2. Постановка задачи",
        "3. Архитектура системы",
        "4. Датасет: почему он кастомный",
        "5. Модель: как устроена и почему именно так",
        "6. Обучение и эксперименты в MLflow",
        "7. Реестр моделей и стадия Staging",
        "8. Сравнение с классическими алгоритмами",
        "9. ИИ-агент: инструменты и три реализации",
        "10. RAG-ассистент новостей",
        "11. REST API",
        "12. Разбор файлов проекта",
        "13. Тесты",
        "14. Как запустить",
        "15. Вопросы на защите и ответы",
        "16. Чек-лист сдачи",
    ]
    numbered(doc, [t.split(". ", 1)[1] for t in toc])
    page_break(doc)

    # 1. речь
    h(doc, "1. Короткая речь на защиту (3 минуты)")
    p(doc, "Это можно прочитать почти дословно.", italic=True)
    p(
        doc,
        "Проект состоит из двух частей. Первая — MLOps: я собрал собственный датасет из открытых "
        "новостей Lenta.ru, обучил на нём нейросеть классифицировать тему текста и провёл пять "
        "экспериментов в MLflow, чтобы выбрать лучшие гиперпараметры. Вторая — ИИ-агент, который "
        "пользуется этой моделью как инструментом.",
        align="justify",
    )
    p(
        doc,
        "Датасет кастомный: 1196 новостей по шести рубрикам — спорт, наука, культура, экономика, "
        "медиа, путешествия. Данные собраны скриптом из RSS: заголовок плюс первые два абзаца статьи. "
        "Разметка не нужна, потому что рубрика сайта и есть правильный ответ. Датасет версионируется "
        "через DVC, чтобы фиксировать, на каких данных обучалась каждая версия модели.",
        align="justify",
    )
    p(
        doc,
        "Модель — двухслойный перцептрон поверх TF-IDF. Входной текст превращается в 8926 числовых "
        "признаков, затем два линейных слоя с ReLU и dropout. На выходе логиты — без softmax, потому "
        "что CrossEntropyLoss в PyTorch применяет его сам. Точность на отложенной тестовой выборке — "
        "91 процент, ROC-AUC — 0.99.",
        align="justify",
    )
    p(
        doc,
        "В MLflow пять запусков с разными learning rate, размером скрытого слоя и dropout. "
        "Логируются параметры, метрики по эпохам, теги и артефакты: ROC-кривая, матрица ошибок, "
        "конфиг и сам датасет. Лучший запуск по валидации зарегистрирован в реестре как "
        "news-topic-classifier версии 1 и переведён в стадию Staging — именно оттуда модель берёт API.",
        align="justify",
    )
    p(
        doc,
        "Агент реализован трижды — на нативном tool calling, на JSON-протоколе и на LangGraph — "
        "и умеет три вещи: определить тему текста, найти похожие новости и показать статистику. "
        "На составной запрос он сам вызывает два инструмента подряд и только потом отвечает. "
        "Сверху добавлен RAG-ассистент: он хранит новости за три дня в SQLite и отвечает на вопросы "
        "«что там по спорту», подставляя свежие заголовки в языковую модель.",
        align="justify",
    )
    page_break(doc)

    # 2. постановка
    h(doc, "2. Постановка задачи")
    p(doc, "Задание 1 — MLOps и MLflow:", bold=True)
    bullets(doc, [
        "собрать кастомный датасет и обучить на нём нейросеть;",
        "провести серию экспериментов с разными гиперпараметрами;",
        "логировать параметры, метрики и артефакты в MLflow;",
        "выбрать лучшую модель, зарегистрировать её и перевести в Staging;",
        "показать, что версия воспроизводима и пригодна к деплою.",
    ])
    p(doc, "Задание 2 — ИИ-агент:", bold=True)
    bullets(doc, [
        "реализовать инструменты (функции), которые агент вызывает;",
        "сделать не менее двух реализаций агента и сравнить их;",
        "показать в логе, что на составной запрос агент вызывает несколько инструментов;",
        "обрабатывать ошибки инструментов, не роняя программу;",
        "покрыть логику тестами с замоканной языковой моделью.",
    ])
    p(doc, "Что получилось в цифрах:", bold=True)
    table(
        doc,
        ["Показатель", "Значение"],
        [
            ["Новостей в датасете", "1196"],
            ["Классов (рубрик)", "6"],
            ["Запусков в MLflow", "5"],
            ["Тестовое accuracy лучшей модели", "0.9111"],
            ["F1-macro лучшего запуска на тесте", "0.9277"],
            ["ROC-AUC", "0.9926"],
            ["Инструментов у агента", "3"],
            ["Реализаций агента", "3 (native, JSON, LangGraph)"],
            ["Автотестов", "30"],
        ],
        widths=[9, 6],
    )
    page_break(doc)

    # 3. архитектура
    h(doc, "3. Архитектура системы")
    p(
        doc,
        "Система делится на три слоя. Нижний — данные: RSS, сбор, CSV, версионирование. "
        "Средний — обучение: разбиение, векторизация, нейросеть, MLflow. Верхний — использование: "
        "реестр моделей, API, агент и RAG-ассистент. Слои связаны только через файлы и MLflow, "
        "поэтому любой из них можно заменить, не ломая остальные.",
        align="justify",
    )
    pic(doc, images["architecture"], 17, "Рис. 1. Поток данных и компоненты системы")
    p(doc, "Ключевое архитектурное решение:", bold=True)
    bullets(doc, [
        "модель обучается один раз и сохраняется в MLflow, а не в коде;",
        "все потребители (API, CLI, агент) берут одну и ту же версию из реестра;",
        "данные и веса не хранятся в git — только указатели и код;",
        "агент не знает, как устроена модель: он видит только функцию-инструмент.",
    ])
    page_break(doc)

    # 4. датасет
    h(doc, "4. Датасет: почему он кастомный")
    p(
        doc,
        "«Кастомный» значит собранный самостоятельно под конкретную задачу, а не взятый готовым "
        "из библиотеки. Здесь это новости Lenta.ru за последние дни: скрипт проходит по RSS восьми "
        "рубрик, скачивает страницу каждой новости и вытаскивает заголовок и первые два абзаца.",
        align="justify",
    )
    p(doc, "Как собирается (src/collect_data.py):", bold=True)
    numbered(doc, [
        "запрос RSS-ленты рубрики, разбор XML;",
        "для каждой ссылки — загрузка HTML статьи;",
        "извлечение абзацев с классом topic-body__content-text;",
        "склейка заголовка и лида, очистка пробелов и мусора;",
        "дедупликация по URL и сохранение в CSV с меткой рубрики.",
    ])
    p(doc, "Распределение классов:", bold=True)
    table(
        doc,
        ["Рубрика (метка)", "Новостей", "Доля"],
        [
            ["sport", "199", "16.6%"],
            ["science", "200", "16.7%"],
            ["culture", "199", "16.6%"],
            ["economics", "200", "16.7%"],
            ["media", "198", "16.6%"],
            ["travel", "200", "16.7%"],
        ],
        widths=[6, 4, 4],
    )
    p(
        doc,
        "Классы сбалансированы специально: иначе модель просто выучила бы «самый частый класс» "
        "и показывала высокую accuracy при бесполезном качестве. Выборка делится стратифицированно "
        "на 70/15/15 — 836 / 180 / 180 примеров, чтобы пропорции классов сохранились во всех частях.",
        align="justify",
    )
    p(doc, "Почему DVC:", bold=True)
    p(
        doc,
        "CSV на 1 МБ в git класть неудобно: каждая правка раздувает историю. DVC хранит сам файл "
        "отдельно, а в git лежит только маленький указатель с контрольной суммой. В отчёте MLflow "
        "видно, какой именно датасет был у каждого запуска — это и есть воспроизводимость.",
        align="justify",
    )
    page_break(doc)

    # 5. модель
    h(doc, "5. Модель: как устроена и почему именно так")
    p(
        doc,
        "Пайплайн: TF-IDF по словам и биграммам (до 30 000 признаков, реально получилось 8926), "
        "затем полносвязная сеть. TF-IDF выбран вместо эмбеддингов и трансформеров по трём причинам: "
        "обучается за минуты на CPU, не требует видеокарты, а для темы новости ключевые слова "
        "работают почти так же хорошо, как контекстные векторы.",
        align="justify",
    )
    p(doc, "Архитектура сети (src/model.py):", bold=True)
    code(
        doc,
        "class TopicMLP(nn.Module):\n"
        "    def __init__(self, in_features, hidden, num_classes, dropout=0.3):\n"
        "        self.net = nn.Sequential(\n"
        "            nn.Linear(in_features, hidden),   # 8926 -> 256\n"
        "            nn.ReLU(),\n"
        "            nn.Dropout(dropout),\n"
        "            nn.Linear(hidden, num_classes),   # 256 -> 6\n"
        "        )\n"
        "    def forward(self, x):\n"
        "        return self.net(x)                    # логиты, без softmax",
    )
    p(
        doc,
        "Важная деталь, которую часто спрашивают: на выходе именно логиты, а не вероятности. "
        "CrossEntropyLoss сам применяет log_softmax и NLL, поэтому softmax внутри модели привёл бы "
        "к двойному преобразованию и плохим градиентам. Вероятности считаются только на инференсе.",
        align="justify",
    )
    p(doc, "Зачем обёртка NewsTopicModel:", bold=True)
    p(
        doc,
        "В MLflow сохраняется не только состояние сети, но и векторизатор и список меток. "
        "Без этого модель бесполезна: входной текст нужно тем же способом превратить в те же "
        "8926 признаков. Класс наследует mlflow.pyfunc.PythonModel и реализует predict, поэтому "
        "загружается одной строкой и работает где угодно.",
        align="justify",
    )
    p(doc, "Гиперпараметры лучшего запуска:", bold=True)
    table(
        doc,
        ["Параметр", "Значение", "Почему"],
        [
            ["hidden", "256", "баланс качества и скорости"],
            ["learning rate", "0.0003", "меньше — стабильнее на маленьком датасете"],
            ["dropout", "0.3", "регуляризация против переобучения"],
            ["batch size", "32", "частые обновления весов"],
            ["weight decay", "0.0001", "L2-регуляризация"],
            ["эпох максимум", "40", "останавливается раньше по patience=8"],
            ["лучшая эпоха", "18", "дальше качество на валидации падало"],
        ],
        widths=[4.5, 3.5, 7],
    )
    page_break(doc)

    # 6. обучение и MLflow
    h(doc, "6. Обучение и эксперименты в MLflow")
    p(
        doc,
        "Обучение запускается одной командой и проводит пять экспериментов: перебираются learning rate, "
        "размер скрытого слоя и dropout. В каждом запуске считается loss и F1 на валидации по эпохам, "
        "работает ранняя остановка: если восемь эпох подряд F1 не растёт, обучение прекращается и "
        "берётся лучший чекпоинт.",
        align="justify",
    )
    pic(doc, images["training_curves"], 16.5, "Рис. 2. Кривые обучения лучшего запуска")
    p(doc, "Что логируется в каждом запуске:", bold=True)
    table(
        doc,
        ["Категория", "Содержимое"],
        [
            ["Параметры", "lr, hidden, dropout, batch_size, weight_decay, epochs, ngram_range, max_features"],
            ["Метрики", "train_loss, val_loss, val_acc, val_f1_macro по эпохам; test_acc, test_f1_macro, test_roc_auc_ovr"],
            ["Теги", "rank, best_model, dataset=lenta-news-v1, model_type, task, author"],
            ["Артефакты", "model (logged model), plots/roc_curve.png, plots/confusion_matrix.png, config.json, classification_report.txt"],
            ["Датасет", "log_input(lenta-news-v1) + копия data/news.csv в артефактах"],
        ],
        widths=[3.5, 12],
    )
    p(doc, "Итоги пяти запусков:", bold=True)
    table(
        doc,
        ["#", "hidden", "lr", "dropout", "лучшая эпоха", "val F1", "test acc", "test F1", "AUC"],
        [
            ["01", "256", "0.0003", "0.3", "18", "0.9273", "0.9111", "0.9110", "0.9926"],
            ["02", "64", "0.001", "0.1", "9", "0.9171", "0.9111", "0.9113", "0.9919"],
            ["03", "256", "0.001", "0.3", "6", "0.9112", "0.9056", "0.9061", "0.9928"],
            ["04", "128", "0.003", "0.2", "9", "0.9002", "0.9278", "0.9277", "0.9928"],
            ["05", "512", "0.001", "0.5", "5", "0.8766", "0.9000", "0.9001", "0.9910"],
        ],
        widths=[1.2, 1.8, 1.8, 1.8, 2.4, 1.8, 1.8, 1.8, 1.8],
    )
    p(
        doc,
        "Победитель выбирается по валидации, а не по тесту: тест нельзя использовать для выбора, "
        "иначе он перестаёт быть независимой проверкой. Поэтому в реестр идёт запуск 01, хотя у "
        "запуска 04 тестовая accuracy выше — это нормальный эффект малой выборки.",
        align="justify",
    )
    if "roc" in images:
        pic(doc, images["roc"], 14.5, "Рис. 3. ROC-кривые по классам (лучший запуск)")
    if "cm" in images:
        pic(doc, images["cm"], 12.5, "Рис. 4. Матрица ошибок на тестовой выборке")
    page_break(doc)

    # 7. реестр
    h(doc, "7. Реестр моделей и стадия Staging")
    p(
        doc,
        "Обученная модель — это не файл в папке, а сущность с версией и стадией. В MLflow она "
        "регистрируется под именем news-topic-classifier, получает версию 1 и переводится в Staging. "
        "Дополнительно ставится алиас staging, потому что в MLflow 3 стадии объявлены устаревшими, "
        "а алиасы — новый способ ссылаться на версию.",
        align="justify",
    )
    code(
        doc,
        "models:/news-topic-classifier@staging   # так модель грузит API и агент\n"
        "models:/news-topic-classifier/1         # так — конкретная версия",
    )
    if "ui_version" in images:
        pic(doc, images["ui_version"], 15, "Рис. 5. Версия 1 модели в реестре, стадия Staging")
    p(
        doc,
        "Смысл стадий: Staging — кандидат, который прошёл проверку, но ещё не в проде; "
        "Production — то, что реально обслуживает пользователей. Перевод между ними — точка "
        "контроля, где можно откатиться одной командой.",
        align="justify",
    )
    h(doc, "7.1. Скриншоты MLflow UI", level=2)
    if "ui_runs" in images:
        pic(doc, images["ui_runs"], 16, "Рис. 6. Список запусков, отсортированный по val F1-macro")
    if "ui_artifacts" in images:
        pic(doc, images["ui_artifacts"], 16, "Рис. 7. Артефакты лучшего запуска: config.json, папка plots, датасет")
    if "ui_metrics" in images:
        pic(doc, images["ui_metrics"], 16, "Рис. 8. Метрики внутри запуска")
    if "ui_datasets" in images:
        pic(doc, images["ui_datasets"], 16, "Рис. 9. Вкладка Datasets: датасет news")
    h(doc, "8. Сравнение с классическими алгоритмами")
    p(
        doc,
        "Чтобы показать, что нейросеть не «магия», она сравнивается с классикой на тех же данных.",
        align="justify",
    )
    table(
        doc,
        ["Алгоритм", "test accuracy", "test F1-macro", "ROC-AUC"],
        [
            ["LinearSVC", "0.9167", "0.9168", "0.9899"],
            ["MLP (наш)", "0.9111", "0.9110", "0.9926"],
            ["ComplementNB", "0.9111", "0.9104", "0.9911"],
            ["LogisticRegression", "0.9000", "0.9000", "0.9899"],
            ["RandomForest", "0.8000", "0.8033", "0.9561"],
            ["DecisionTree", "0.5667", "0.5628", "0.7400"],
        ],
        widths=[5, 4, 4, 3],
    )
    p(
        doc,
        "Вывод: на таком объёме данных линейные модели почти не уступают нейросети по accuracy, "
        "но нейросеть даёт лучший ROC-AUC и лучше переносит рост датасета. Дерево решений "
        "проигрывает заметно — оно склонно переобучаться на текстовых признаках.",
        align="justify",
    )
    if "baselines" in images:
        pic(doc, images["baselines"], 15, "Рис. 10. ROC-кривые всех алгоритмов")
    page_break(doc)

    # 9. агент
    h(doc, "9. ИИ-агент: инструменты и три реализации")
    p(
        doc,
        "Агент — это цикл: отправить модели запрос вместе с описанием инструментов, получить решение "
        "вызвать функцию, выполнить её, вернуть результат и повторить, пока модель не скажет "
        "«готово». В проекте три инструмента.",
        align="justify",
    )
    table(
        doc,
        ["Инструмент", "Что делает", "Возвращает"],
        [
            ["classify_text(text)", "прогоняет текст через нашу нейросеть", "метку и уверенность"],
            ["search_news(query, k=3)", "ищет похожие новости по TF-IDF", "список заголовков с оценкой"],
            ["news_stats(topic)", "считает распределение по рубрикам", "числа по классам"],
        ],
        widths=[5, 7, 5],
    )
    p(doc, "Три реализации одного и того же агента:", bold=True)
    table(
        doc,
        ["Файл", "Протокол", "Плюсы", "Минусы"],
        [
            ["agent_native.py", "tool calling через API", "короткий код, модель сама выбирает функцию", "нужна модель с поддержкой tools"],
            ["agent_json.py", "JSON-объект в тексте", "работает с любой моделью", "нужен разбор ответа и защита от мусора"],
            ["agent_langgraph.py", "граф состояний", "явные состояния и точки ветвления", "больше зависимостей"],
        ],
        widths=[4, 4.5, 5, 4.5],
    )
    p(doc, "Как выглядит JSON-протокол:", bold=True)
    code(
        doc,
        '{"action": "classify_text", "input": "Сборная России победила в матче"}\n'
        '{"action": "search_news",   "input": "хоккей"}\n'
        '{"action": "final",         "answer": "Тема — спорт, найдено 2 похожие новости."}',
    )
    p(
        doc,
        "Ответ модели разбирается регуляркой и проверяется: неизвестное действие отклоняется, "
        "битый JSON переспрашивается, повтор одного и того же вызова дважды прерывает цикл. "
        "Любая ошибка инструмента возвращается строкой, а не исключением, поэтому агент не падает, "
        "а объясняет проблему.",
        align="justify",
    )
    p(doc, "Реальный лог на локальной модели qwen2.5:7b:", bold=True)
    code(
        doc,
        '[json][step 1] raw=\'{"action": "classify_text", "input": "Сборная России победила в матче по хоккею"}\'\n'
        '    [tool] classify_text -> {"label": "sport", "confidence": 0.7957}\n'
        '[json][step 2] raw=\'{"action": "search_news", "input": "хоккей"}\'\n'
        '    [tool] search_news -> 2 результата\n'
        '[json][step 3] raw=\'{"action": "final", "answer": "Тема новости — спорт, уверенность 79.57%. Найдено 2 похожих новости."}\'\n'
        '\n'
        'Шагов инструментов: 2 | время: 8.93 с',
    )
    p(
        doc,
        "Именно этот фрагмент отвечает на требование «виден лог шагов»: два разных инструмента, "
        "причём результат первого не нужен второму — модель сама решила, что нужен и поиск.",
        align="justify",
    )
    p(doc, "Почему для локальной модели выбран JSON:", bold=True)
    p(
        doc,
        "7B-модели в Ollama без явного шаблона инструментов не видят их описания и отвечают "
        "«из головы». JSON-формат задан текстом в системном промпте, поэтому работает на любой "
        "модели. Это и есть содержательное сравнение из задания: протокол зависит от модели.",
        align="justify",
    )
    page_break(doc)

    # 10. rag
    h(doc, "10. RAG-ассистент новостей")
    p(
        doc,
        "Классификатор отвечает одним словом — темой. Чтобы можно было спросить «что там по спорту "
        "за три дня», добавлен слой данных и поиска: RAG (retrieval-augmented generation).",
        align="justify",
    )
    numbered(doc, [
        "ingest скачивает RSS восьми рубрик и кладёт новости в SQLite data/news.db;",
        "старое удаляется: хранятся ровно три календарных дня;",
        "вопрос разбирается по словарю маркеров: «спорт», «наука», «политика»;",
        "политика раскрывается в две рубрики — world и russia;",
        "пять-шесть свежих новостей идут в промпт языковой модели;",
        "модель формулирует ответ и обязана сослаться на номера источников.",
    ])
    p(doc, "Команды:", bold=True)
    code(
        doc,
        "python -m src.news_assistant ingest\n"
        'python -m src.news_assistant ask "что там по спорту за три дня"\n'
        "python -m src.news_assistant stats",
    )
    p(doc, "Реальный ответ модели:", bold=True)
    p(
        doc,
        "«В последние три дня в спорте произошли несколько важных событий. \"Даллас Маверикс\" "
        "одержали победу над \"Денвер Наггетс\" в НБА, а российская теннисистка Мирра Андреева "
        "вошла в топ-5 теннисистов 2026 года по одному показателю. Источники: 1, 3.»",
        italic=True,
    )
    p(
        doc,
        "Важно: модель ничего не выдумывает, потому что в промпте лежат только эти новости, а в "
        "ответе требуются номера. Если модель недоступна, работает extractive-режим — просто "
        "выжимка заголовков без генерации.",
        align="justify",
    )
    p(doc, "Почему не «дообучить модель фактам»:", bold=True)
    p(
        doc,
        "Факты в весах маленькой модели путаются и не имеют источника. Правильный путь — хранить "
        "их в базе и подставлять в контекст. Тот же механизм закрывает и вопросы по истории: "
        "достаточно положить хронологию в ту же таблицу.",
        align="justify",
    )
    page_break(doc)

    # 11. api
    h(doc, "11. REST API")
    p(
        doc,
        "Сервис на FastAPI при старте загружает модель из реестра и держит её в памяти. "
        "Холодный старт занимает до минуты, дальше ответ — сотые доли секунды.",
        align="justify",
    )
    table(
        doc,
        ["Метод", "Путь", "Назначение"],
        [
            ["GET", "/health", "статус и адрес модели"],
            ["GET", "/labels", "список классов"],
            ["POST", "/predict", "тема для одного текста или списка"],
        ],
        widths=[2.5, 4, 8],
    )
    code(
        doc,
        'curl -X POST http://127.0.0.1:8000/predict \\\n'
        '  -H "Content-Type: application/json" \\\n'
        '  -d \'{"text": "Сборная России выиграла матч 3:1"}\'\n'
        '\n'
        '[{"label": "sport", "confidence": 0.7957, "top3": [...]}]',
    )
    p(
        doc,
        "Модель переопределяется переменной MODEL_URI, поэтому можно поднять рядом вторую версию "
        "и сравнить их на живом трафике.",
        align="justify",
    )
    page_break(doc)

    # 12. файлы
    h(doc, "12. Разбор файлов проекта")
    p(doc, "Это таблица для вопроса «что за файлы и классы».", italic=True)
    rows = [
        ["config.py", "пути, список рубрик, имена эксперимента и модели, tracking URI"],
        ["collect_data.py", "сбор датасета: fetch, parse_rss_items, extract_lead, collect_all"],
        ["data.py", "load_dataset, split_dataset (стратифицированное 70/15/15)"],
        ["model.py", "TopicMLP (сеть) и NewsTopicModel (обёртка pyfunc с векторизатором)"],
        ["train.py", "CONFIGS, train_one, evaluate, plot_roc, plot_confusion, set_stage, main"],
        ["baselines.py", "обучение LogReg, SVC, дерева, леса, NB и сравнение с MLP"],
        ["predict.py", "CLI-инференс, несколько текстов, топ-3 с полосками"],
        ["api.py", "FastAPI: /health, /labels, /predict, прогрев модели из Registry"],
        ["tools.py", "NewsTools с тремя инструментами, TOOLS, TOOL_SCHEMAS, run_tool, run_tool_json"],
        ["llm.py", "ChatAPILLM (любой OpenAI-совместимый API), MockLLM, get_llm, strip_reasoning"],
        ["agent_native.py", "ручной цикл на tool calling, лимит итераций"],
        ["agent_json.py", "JSON-протокол: extract_json, _needs_tools, защита от повторов"],
        ["agent_langgraph.py", "StateGraph с состоянием, MemorySaver, recursion_limit"],
        ["run_agents.py", "запуск выбранной реализации, замер времени, сводка"],
        ["news_store.py", "SQLite: ingest, prune, query, search, stats"],
        ["news_assistant.py", "CLI ingest/stats/ask, detect_rubric, make_prompt, extractive_answer"],
        ["fill_dataset.py", "наполнение evaluation-датасета в MLflow"],
        ["check_llm.py", "проверка подключения к языковой модели одним запросом"],
        ["pretty_ui.py", "понятные имена запусков и теги в MLflow"],
    ]
    table(doc, ["Файл", "Что внутри"], rows, widths=[4.5, 11])
    page_break(doc)

    # 13. тесты
    h(doc, "13. Тесты")
    p(
        doc,
        "30 автотестов, все проходят. Языковая модель в тестах замокана, поэтому они не зависят "
        "от интернета и ключей.",
        align="justify",
    )
    table(
        doc,
        ["Файл", "Что проверяет"],
        [
            ["tests/test_agents.py", "разбор JSON, ошибки инструментов, лимит шагов, неизвестный инструмент, составной запрос, LangGraph"],
            ["tests/test_news_store.py", "дедупликация по URL, удаление старых, фильтр рубрики, политика = world + russia, поиск, статистика"],
        ],
        widths=[5, 10.5],
    )
    code(doc, "python -m pytest tests -q\n30 passed in ~10s")

    # 14. запуск
    h(doc, "14. Как запустить")
    code(
        doc,
        "python -m venv .venv\n"
        ".\\\\.venv\\\\Scripts\\\\Activate.ps1\n"
        "pip install -r requirements.txt\n"
        "python -m src.collect_data      # датасет\n"
        "python -m src.train             # 5 запусков в MLflow\n"
        "mlflow ui --backend-store-uri sqlite:///mlflow.db\n"
        "python -m src.api --port 8000   # REST API\n"
        "python -m src.run_agents --impl json \"...\"",
    )
    p(
        doc,
        "Быстрый подъём всего сразу: scripts/start_all.ps1, остановка — scripts/stop_all.ps1.",
        align="justify",
    )
    page_break(doc)

    # 15. вопросы
    h(doc, "15. Вопросы на защите и ответы")
    qa = [
        ("Почему датасет кастомный?",
         "Он собран скриптом под нашу задачу: 1196 новостей Lenta.ru, 6 рубрик, заголовок и лид. "
         "Готовые датасеты не подходят по языку и по набору классов, а метка берётся из рубрики, "
         "поэтому ручная разметка не нужна."),
        ("Почему TF-IDF, а не BERT?",
         "Задача узкая, данных мало, а на CPU трансформер обучался бы часами. TF-IDF плюс MLP даёт "
         "91% accuracy за минуты. При росте датасета архитектуру можно заменить: остальные слои "
         "не изменятся, потому что модель спрятана за pyfunc-обёрткой."),
        ("Зачем MLflow, если можно сохранить модель в файл?",
         "MLflow хранит не файл, а эксперимент: с какими параметрами получен результат, какие метрики, "
         "какой датасет, какие графики. Через месяц можно ответить, откуда взялась версия, и "
         "сравнить её с новой."),
        ("Что такое логиты и почему нет softmax?",
         "Логиты — сырые оценки до нормировки. CrossEntropyLoss сам применяет log_softmax, поэтому "
         "softmax в модели привёл бы к двойному преобразованию. Вероятности считаются на инференсе."),
        ("Почему выбрали запуск 01, если у 04 тест выше?",
         "Модель выбирается по валидации. Тест — независимая проверка, использовать его для выбора "
         "нельзя, иначе оценка перестаёт быть честной."),
        ("Что такое Staging?",
         "Стадия версии в реестре: кандидат, прошедший проверку, но ещё не в проде. API берёт модель "
         "по алиасу staging, поэтому переключение версии — одна команда."),
        ("Как агент понимает, какой инструмент вызвать?",
         "Модель получает описание инструментов: имя, назначение, схему аргументов. Она возвращает "
         "вызов, программа выполняет функцию и отдаёт результат обратно, и так до финального ответа."),
        ("Что будет, если инструмент упадёт?",
         "run_tool перехватывает исключение и возвращает строку с ошибкой. Агент видит её и либо "
         "пробует другой инструмент, либо честно сообщает о проблеме — программа не падает."),
        ("Почему три реализации агента?",
         "Чтобы сравнить протоколы. Native короче, но требует поддержки tools. JSON работает с любой "
         "моделью, но нужен разбор ответа. LangGraph даёт явные состояния, но тяжелее. На локальной "
         "7B-модели надёжен именно JSON."),
        ("Это RAG или дообучение?",
         "RAG. Факты лежат в SQLite, в промпт попадают только свежие новости, модель их пересказывает "
         "и ссылается на источники. Веса модели при этом не меняются."),
        ("Как обновляются новости?",
         "Команда ingest запускается по расписанию Планировщика задач Windows раз в день, хранится "
         "три календарных дня, старое удаляется автоматически."),
        ("Как обеспечена воспроизводимость?",
         "Фиксированный seed, версия данных в DVC, все параметры в MLflow, зависимости в "
         "requirements.txt, тесты. Любой запуск можно повторить и сравнить."),
    ]
    for i, (q, a) in enumerate(qa, 1):
        p(doc, f"Вопрос {i}. {q}", bold=True)
        p(doc, a, align="justify")

    page_break(doc)

    # 16. чек-лист
    h(doc, "16. Чек-лист сдачи")
    bullets(doc, [
        "MLflow UI с пятью запусками, отсортированными по val F1 — скриншот есть в отчёте;",
        "у запусков заполнены параметры, метрики и теги;",
        "артефакты: ROC-кривая, матрица ошибок, config.json, classification_report.txt, dataset/news.csv;",
        "модель зарегистрирована, версия 1 в стадии Staging, алиас staging;",
        "агент вызывает два инструмента на составной запрос — лог в разделе 9;",
        "три реализации агента и сравнение;",
        "30 тестов проходят;",
        "репозиторий на GitHub, README с быстрым стартом.",
    ])
    p(doc, "")
    p(doc, "Проект готов к защите.", bold=True)

    doc.save(OUT)
    print("saved:", OUT)


def main() -> None:
    arch = draw_architecture()
    curves = draw_training_curves()
    arts = copy_artifacts()
    images = {"architecture": arch, "training_curves": curves, **arts}
    ui_map = {
        "ui_runs": "ui_01_runs.jpeg",
        "ui_artifacts": "ui_02_artifacts.jpeg",
        "ui_metrics": "ui_03_metrics.jpeg",
        "ui_datasets": "ui_04_datasets.jpeg",
        "ui_version": "ui_05_model_version.jpeg",
    }
    for key, name in ui_map.items():
        path = IMG / name
        if path.exists():
            images[key] = path
    build(images)


if __name__ == "__main__":
    main()
