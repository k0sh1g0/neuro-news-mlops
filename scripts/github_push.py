"""GitHub push без git.exe: весь проект через REST API (дерево/коммит/ref).

Запуск из корня проекта:
    $env:GITHUB_TOKEN = "..."     # fine-grained, Contents: Read and write
    .venv\\Scripts\\python.exe scripts\\github_push.py --dry-run
    .venv\\Scripts\\python.exe scripts\\github_push.py
"""
from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER, REPO = "k0sh1g0", "neuro-news-mlops"
BRANCH = "main"
API = "https://api.github.com"

TEXT_SUFFIXES = (".py", ".md", ".txt", ".csv", ".json", ".yml", ".yaml", ".toml", ".cfg",
                 ".ini", ".ps1", ".sh", ".dvc", ".example")
TEXT_NAMES = (".gitignore", ".dvcignore", ".env.example", "Modelfile", "LICENSE")
MODEL_FILES = {"vectorizer.joblib", "model.pt", "labels.json", "config.json", "embeddings.npz"}


def _token() -> str:
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if not token:
        raise SystemExit("Нет GITHUB_TOKEN. Задай: $env:GITHUB_TOKEN='...'")
    return token


def api(method: str, path: str, body: dict | None = None):
    req = urllib.request.Request(API + path, data=json.dumps(body).encode("utf-8") if body is not None else None,
                                 method=method)
    req.add_header("Authorization", f"Bearer {_token()}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    req.add_header("User-Agent", "neuro-news-mlops-push")
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            payload = resp.read()
            return json.loads(payload) if payload else None
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code} {method} {path}: {exc.read().decode('utf-8', 'replace')[:600]}")


def is_text(p: Path) -> bool:
    if p.name in TEXT_NAMES or p.name.startswith("Modelfile"):
        return True
    if p.suffix.lower() not in TEXT_SUFFIXES:
        return False
    try:
        p.read_bytes().decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def collect_files() -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for rel in ("README.md", "requirements.txt", ".env.example", ".gitignore", ".dvcignore",
                ".dvc/config", ".dvc/.gitignore", "data/news.csv.dvc", "data/.gitignore",
                "data/news.csv", "data/news.db", "data/raw/news_raw.csv"):
        p = ROOT / rel
        if p.is_file():
            out.append((rel, p))
    skip_parts = {"__pycache__", ".pytest_cache", ".venv", "mlruns", "mlartifacts"}
    for folder in ("src", "tests", "scripts", "docs", "ollama", "models", "reports"):
        base = ROOT / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if any(part in skip_parts for part in Path(rel).parts):
                continue
            if p.suffix in (".pyc", ".pyo", ".sqlite", ".sqlite3", ".tmp", ".bak"):
                continue
            if folder == "models" and p.name not in MODEL_FILES:
                continue
            out.append((rel, p))
    return out


def main() -> None:
    dry = "--dry-run" in sys.argv
    files = collect_files()
    total = sum(p.stat().st_size for _, p in files)
    print(f"files: {len(files)}, total {total / 1024 / 1024:.2f} MB")
    if dry:
        for rel, p in files:
            print(f"  {rel}  ({p.stat().st_size})")
        return

    ref = api("GET", f"/repos/{OWNER}/{REPO}/git/ref/heads/{BRANCH}")
    parent_sha = ref["object"]["sha"]
    base_tree = api("GET", f"/repos/{OWNER}/{REPO}/git/commits/{parent_sha}")["tree"]["sha"]
    print("parent:", parent_sha[:12], "base tree:", base_tree[:12])

    entries: list[dict] = []
    for rel, p in files:
        raw = p.read_bytes()
        if is_text(p):
            entries.append({"path": rel, "mode": "100644", "type": "blob", "content": raw.decode("utf-8")})
        else:
            b64 = base64.b64encode(raw).decode("ascii")
            blob = api("POST", f"/repos/{OWNER}/{REPO}/git/blobs", {"content": b64, "encoding": "base64"})
            entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": blob["sha"]})
            print(f"  blob {rel} ({len(raw) // 1024} KB) -> {blob['sha'][:10]}")

    tree = api("POST", f"/repos/{OWNER}/{REPO}/git/trees", {"base_tree": base_tree, "tree": entries})
    print("tree:", tree["sha"][:12])

    msg = os.getenv("COMMIT_MSG", "СовТех: полная версия проекта — данные, модель, MLflow, RAG, отчёт")
    commit = api("POST", f"/repos/{OWNER}/{REPO}/git/commits",
                 {"message": msg, "tree": tree["sha"], "parents": [parent_sha]})
    print("commit:", commit["sha"])
    updated = api("PATCH", f"/repos/{OWNER}/{REPO}/git/refs/heads/{BRANCH}",
                  {"sha": commit["sha"], "force": False})
    print("ref updated ->", updated["object"]["sha"])
    print("done:", f"https://github.com/{OWNER}/{REPO}/commit/{commit['sha']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
